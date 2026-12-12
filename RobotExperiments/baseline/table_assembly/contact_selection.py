"""Select whole observed hand contact sets against the actual mesh before inference."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from episode import CONTACT_WINDOW_S, _check_source, _contact_step
from grasp import MAX_OBSERVATION_GAP_M, load_mesh, validate_observation_gap


def _maximum_gaps(mesh, sets):
    """Query each distinct recorded position once and restore frame-wise maximum distances."""
    sizes = [len(records) for records in sets]
    points = np.asarray([c["position_part_m"] for records in sets for c in records], dtype=float)
    unique, index = np.unique(points, axis=0, return_inverse=True)
    values = []
    for i in range(0, len(unique), 64):
        _, dist, _ = mesh.nearest.on_surface(unique[i:i + 64])
        if not np.all(np.isfinite(dist)):
            raise ValueError("Nonfinite observed-contact to CAD distance")
        values.extend(dist)
    distances = np.asarray(values)[index]
    starts = np.cumsum([0, *sizes[:-1]])
    return np.maximum.reduceat(distances, starts)


def _episode_contacts(directory, provenance):
    folder = Path(directory).resolve()
    if not (folder / provenance["record"]).is_file():
        folder = (folder / provenance["dataset_folder"]).resolve(strict=True)
    record_path = folder / provenance["record"]
    contents = record_path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != provenance["files_sha256"][provenance["record"]]:
        raise ValueError("Episode summary and source recording do not match")
    record = json.loads(contents)
    path = (folder / record["contacts"]).resolve(strict=True)
    if not path.is_relative_to(folder):
        raise ValueError("Contact log must belong to the selected recording")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != provenance["files_sha256"][path.relative_to(folder).as_posix()]:
            raise ValueError("Contact log changed since reading the episode")
    return path, record


def _earlier_steps(episode, directory, pending):
    path, record = _episode_contacts(directory, episode["provenance"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        _check_source(header, record)
        idx = {k: header["fields"].index(k) for k in ("a", "b", "plx", "ply", "plz", "fn")}
        for line in stream:
            row = json.loads(line)
            if not row.get("c"):
                continue
            for obs, first, _, candidates in pending:
                row_st, row_t = row["st"], row["t"]
                if row_t > first["t_s"] or not first["st_s"] - CONTACT_WINDOW_S <= row_st < obs["contact_st_s"]:
                    continue
                records = _contact_step(row, idx, obs["part"], obs["hand"], obs["component_scale"], path.name)
                if records:
                    candidates.append((row_st, records))


def apply_mesh_contact_selection(episode, directory, meshes, *, max_observation_gap_m=MAX_OBSERVATION_GAP_M):
    """Update eligible observations in place before inference. Leave every unmatched original intact."""
    validate_observation_gap(max_observation_gap_m)
    segments = episode["insertions"]
    pending = []
    details = []
    for seg in segments:
        for part, obs in seg["observations"].items():
            original_gap = None
            if obs["status"] == "ok":
                mesh = load_mesh(meshes[part], obs["component_scale"])
                original_gap = float(_maximum_gaps(mesh, [obs["contacts"]])[0])
            entry = {"insertion_number": seg["number"], "part": part, "hand": obs["hand"],
                     "original_contact_st_s": obs["contact_st_s"], "original_age_s": obs["age_s"],
                     "original_max_gap_m": original_gap, "selected_contact_st_s": obs["contact_st_s"],
                     "selected_age_s": obs["age_s"], "selected_max_gap_m": original_gap}
            if original_gap is None:
                entry["status"] = "insufficient_contacts"
            elif original_gap <= max_observation_gap_m:
                entry["status"] = "original_mesh_valid"
            else:
                entry["status"] = "no_mesh_valid_frame"
                entry["reason"] = "No simultaneous complete observation in the causal window meets the mesh tolerance."
                pending.append((obs, seg["frames"][0], mesh, []))
            obs["mesh_contact_selection"] = entry
            details.append(entry)
    if pending:
        _earlier_steps(episode, directory, pending)
    for obs, first, mesh, candidates in pending:
        entry = obs["mesh_contact_selection"]
        entry["earlier_eligible_frames_checked"] = len(candidates)
        if not candidates:
            continue
        candidates.sort(key=lambda r: r[0], reverse=True)
        gaps = _maximum_gaps(mesh, [records for _, records in candidates])
        accepted = np.flatnonzero(gaps <= max_observation_gap_m)
        if len(accepted):
            i = int(accepted[0])
            st, records = candidates[i]
            age = first["st_s"] - st
            obs.update(contacts=records, contact_st_s=st, age_s=age)
            entry.update(status="earlier_mesh_valid", selected_contact_st_s=st, selected_age_s=age,
                         selected_max_gap_m=float(gaps[i]), reason=None)
    valid = {"original_mesh_valid", "earlier_mesh_valid"}
    valid_total = sum(e["status"] in valid for e in details)
    return {"policy": "latest-mesh-valid", "causal_window_s": CONTACT_WINDOW_S,
            "all_positive_contacts_max_gap_m": max_observation_gap_m,
            "observations_total": len(details), "observations_mesh_valid": valid_total,
            "observations_changed": sum(e["status"] == "earlier_mesh_valid" for e in details),
            "observations_unavailable": len(details) - valid_total,
            "insertions_total": len(segments),
            "insertions_mesh_valid": sum(all(o["mesh_contact_selection"]["status"] in valid
                                             for o in seg["observations"].values()) for seg in segments),
            "observations": details}
