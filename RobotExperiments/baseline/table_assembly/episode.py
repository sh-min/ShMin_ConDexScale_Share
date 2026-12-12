"""Read tabletop insertion demonstrations in the demo_share VR log format."""

import gzip
import hashlib
import json
import math
import re
from pathlib import Path


CONTACT_WINDOW_S = 0.25
SEGMENT = re.compile(r"(thumb|index|middle|ring|pinky)_0[123]")


def _record(directory, case_id, source_id):
    known = {"S1-A": {"S1-A", "S1-A-2"}, "S1-B": {"S1-B", "S1-B-2"},
             "S1-C": {"S1-C", "S1-C-2"},
             "S2-A": {"S2-A", "S2-A-2"}}
    if case_id not in known:
        raise ValueError(f"Unknown desk assembly case {case_id!r}")
    reserved = known["S1-A"] | known["S1-B"] | known["S1-C"] | {"S2"}
    if source_id and (source_id in reserved if case_id == "S2-A" else source_id not in known[case_id]):
        raise ValueError(f"Source {source_id!r} cannot be used as desk case {case_id}")
    if not directory.is_dir():
        raise FileNotFoundError(f"Provide a VR episode directory or its dataset root: {directory}")
    allowed = {source_id} if source_id else known[case_id]
    found, seen = [], set()
    for directory_files in (sorted(directory.glob("*.json")), sorted(directory.glob("*/*.json"))):
        for path in directory_files:
            doc = json.loads(path.read_bytes())
            if not isinstance(doc, dict) or not all(k in doc for k in ("frames", "contacts", "scenario", "parts", "events")):
                continue
            sid = doc["scenario"]["id"]
            seen.add(sid)
            if sid in allowed:
                found.append((path, doc))
        if found:
            break
    if len(found) != 1:
        raise ValueError(f"{case_id}: expected one recorded episode with scenario {sorted(allowed)}; "
                         f"matched {len(found)}. Available scenario IDs: {sorted(seen)}.")
    return found[0]


def _rh_pose(pose, scale=1.0):
    """UE cm, left-handed xyzw -> right-handed physical metres, normalized xyzw."""
    x, y, z, qx, qy, qz, qw = pose
    if not all(math.isfinite(v) for v in pose):
        raise ValueError("Nonfinite UE pose")
    norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if norm < 1e-10:
        raise ValueError("Invalid zero quaternion")
    return [x*scale*.01, -y*scale*.01, z*scale*.01, -qx/norm, qy/norm, -qz/norm, qw/norm]


def _check_source(header, record):
    for key in ("started", "assembly"):
        if not record.get(key) or header.get(key) != record[key]:
            raise ValueError(f"VR files disagree on recording {key!r}")


def _parts(header):
    parts = {}
    for row in header["parts"]:
        part = row["id"]
        scale = float(row["scale"])
        if part in parts or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid or duplicate rigid part {part!r}")
        parts[part] = {
            "mesh_name": row["mesh"].rsplit("/", 1)[-1].split(".")[0],
            "mesh_source": row["source"], "scale": scale, "glue_to": row.get("glue_to"),
            "anchors": {s["name"]: _rh_pose([*s["loc_ue_cm"], *s["quat_ue"]], scale)
                        for s in row.get("sockets", [])},
        }
    if "top" not in parts or not any("PEG" in p["anchors"] for p in parts.values()) or not any(
        "HOLE" in p["anchors"] and p["glue_to"] == "top" for p in parts.values()
    ):
        raise ValueError("Expected a tabletop, leg PEG and tabletop-mounted HOLE in the frame header")
    return parts


def _insertions(paths, record, parts):
    insertions = []
    seen = set()
    pair_settings = {frozenset((row["a"], row["b"])): row for row in record["pairs"]}
    for path in paths:
        data = json.loads(path.read_bytes())
        if data.get("type") != "dt_keyframes":
            raise ValueError(f"Unsupported keyframe format: {path.name}")
        meta = data["meta"]
        _check_source(meta["source"], record)
        if meta["scenario"]["id"] != record["scenario"]["id"]:
            raise ValueError(f"Keyframes belong to another scenario: {path.name}")
        holder, mover = meta["roles"]["hand_base"], meta["roles"]["hand_part"]
        if {holder, mover} != {"left", "right"}:
            raise ValueError(f"Ambiguous tabletop and leg hand roles in {path}")
        phases = [p for p in data["keyframes"] if p["type"] == "phase"]
        for i, start in enumerate(phases):
            if start["phase"] != "approach_socket":
                continue
            leg = start["leg"]
            socket = start.get("socket") or start.get("detail", {}).get("near", {}).get("socket")
            if "PEG" not in parts.get(leg, {}).get("anchors", {}) or "HOLE" not in parts.get(socket, {}).get("anchors", {}):
                raise ValueError(f"Approach to an unidentified PEG or HOLE at t={start['t']}")
            if parts[socket]["glue_to"] != "top":
                raise ValueError(f"The selected socket {socket} is not attached to the tabletop")
            if (leg, start["st"]) in seen:
                raise ValueError(f"Duplicate approach for {leg} in overlapping keyframe files")
            seen.add((leg, start["st"]))
            tail = []
            for p in phases[i + 1:]:
                if p["phase"] in ("approach_socket", "grasp_leg"):
                    break
                if p.get("leg") == leg and p["attempt"] == start["attempt"]:
                    tail.append(p)
            release = next((p for p in tail if p["phase"] == "open_leg_gripper"), None)
            geometric = next((p for p in tail if p["phase"] == "insert_leg_s2" and p.get("socket") == socket), None)
            # A clip of a failed attempt can end before a release or a seating event.
            last = release or (tail[-1] if tail else start)
            expected = [f"{leg}/PEG", f"{socket}/HOLE"]
            settings = pair_settings[frozenset(expected)]
            seats = [e for e in record["events"] if e["type"] == "seat"
                     and sorted(e["pair"]) == sorted(expected) and start["t"] <= e["t"] <= last["t"]]
            seat = seats[0] if seats else None
            insertions.append({
                "top_part": "top", "leg": leg, "socket": socket, "holder_hand": holder, "manipulator_hand": mover,
                "approach_t_s": start["t"], "seat_t_s": seat["t"] if seat else None,
                "release_t_s": release["t"] if release else None,
                "roll_lock": settings["roll_lock"],
                "frame_start": int(start["poses"]["frame_i"]), "frame_end": int(last["poses"]["frame_i"]),
                "reference": {"geometry_seated_t_s": geometric["t"] if geometric else None,
                              "seat_event_welded": seat.get("welded") if seat else None,
                              "seat_error_from_vr": seat.get("socket_err") if seat else None,
                              "clip_end_phase": last["phase"]},
                "frames": [], "observations": {},
            })
    if not insertions:
        raise ValueError("No approach_socket keyframe found for a tabletop insertion")
    insertions.sort(key=lambda item: item["frame_start"])
    for n, item in enumerate(insertions, start=1):
        item["number"] = n
        if item["frame_end"] < item["frame_start"]:
            raise ValueError("Keyframe end precedes approach")
    return insertions


def _load_tracks(stream, header, insertions):
    pair_index = {label: i for i, label in enumerate(header["pairs"])}
    targets = []
    for item in insertions:
        pair = f"{item['leg']}/PEG <-> {item['socket']}/HOLE"
        if pair not in pair_index:
            raise ValueError(f"Missing recorded PEG/HOLE pair: {pair}")
        targets.append((item, pair_index[pair]))
    for i, line in enumerate(stream):
        active = [(item, index) for item, index in targets if item["frame_start"] <= i <= item["frame_end"]]
        if not active:
            continue
        row = json.loads(line)
        for item, index in active:
            t, st = row["t"], row["st"]
            err = row["pair_err"][index]
            if i == item["frame_start"]:
                item["initial_poses"] = {p: _rh_pose(pose) for p, pose in row["parts"].items()}
                item["initial_seated_pairs"] = [header["pairs"][idx] for idx in row["snapped"]]
            poses = {p: _rh_pose(row["parts"][p]) for p in ("top", item["leg"], item["socket"])}
            frames = item["frames"]
            if frames and (st < frames[-1]["st_s"] or t < frames[-1]["t_s"]):
                raise ValueError("Nonmonotonic VR frame clock in an insertion")
            # Rendering can export several frames for the same physics instant.
            if not frames or st > frames[-1]["st_s"]:
                frames.append({"frame_i": i, "t_s": t, "st_s": st, "poses": poses,
                               "pair_error": {"distance_m": err[0]*.01, "axis_deg": err[1], "roll_deg": err[2]}})
    for item in insertions:
        frames = item["frames"]
        if not frames or abs(frames[0]["t_s"] - item["approach_t_s"]) > 0.002:
            raise ValueError(f"Frame index or clock does not match {item['leg']} approach")
        if item["release_t_s"] is not None and abs(frames[-1]["t_s"] - item["release_t_s"]) > 0.05:
            raise ValueError(f"Frame index or clock does not match {item['leg']} release")


def _contact_step(row, idx, part, hand, scale, source_name):
    """All positively loaded contact records for an anatomically eligible hand and part in one step."""
    prefix = f"hand:{hand}:"
    records, units = [], set()
    for c in row["c"]:
        fn = c[idx["fn"]]
        if c[idx["a"]] != part or not c[idx["b"]].startswith(prefix) or not fn > 0:
            continue
        segment = c[idx["b"]][len(prefix):]
        if segment.startswith("palm_"):
            segment = "palm"
        if segment != "palm" and not SEGMENT.fullmatch(segment):
            raise ValueError(f"Unsupported finger capsule {segment!r} in {source_name}")
        # pl already uses the right-handed unscaled mesh coordinate frame.
        pos = [c[idx[k]]*.01*scale for k in ("plx", "ply", "plz")]
        if not all(math.isfinite(v) for v in [fn, *pos]):
            raise ValueError("Nonfinite VR contact")
        records.append({"segment": segment, "fn_N": fn, "position_part_m": pos})
        units.add(segment.split("_", 1)[0])
    return records if "thumb" in units and len(units) >= 3 else []


def _load_observations(path, record, parts, insertions):
    windows = []
    for item in insertions:
        first = item["frames"][0]
        roles = [(item["top_part"], item["holder_hand"]), (item["leg"], item["manipulator_hand"])]
        windows.append((first["t_s"], first["st_s"], item, roles))
        for part, hand in roles:
            item["observations"][part] = {
                "part": part, "hand": hand, "component_scale": parts[part]["scale"],
                "status": "insufficient_contacts", "reason": "No single step with thumb and two other hand units.",
                "contacts": [], "contact_st_s": None, "age_s": None,
            }
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        _check_source(header, record)
        friction = (header.get("mu") or {}).get("part")
        if friction is not None and (not math.isfinite(friction) or friction < 0):
            raise ValueError(f"Invalid part sliding friction in {path.name}")
        for row in header["parts"]:
            p = parts[row["id"]]
            kg = float(row["kg"])
            if not math.isclose(p["scale"], row["scale"], rel_tol=1e-5) or not math.isfinite(kg) or kg < 0:
                raise ValueError(f"Inconsistent part scale or mass in contact header: {row['id']}")
            p["mass_kg"] = kg
        idx = {k: header["fields"].index(k) for k in ("a", "b", "plx", "ply", "plz", "fn")}
        for line in stream:
            row = json.loads(line)
            if not row.get("c"):
                continue
            for t, st, item, roles in windows:
                if row["t"] > t or not st-CONTACT_WINDOW_S <= row["st"] <= st:
                    continue
                for part, hand in roles:
                    records = _contact_step(row, idx, part, hand, parts[part]["scale"], path.name)
                    if records:
                        observation = item["observations"][part]
                        if observation["contact_st_s"] is None or row["st"] >= observation["contact_st_s"]:
                            observation.update(status="ok", reason=None, contacts=records, contact_st_s=row["st"],
                                               age_s=st-row["st"])
    return friction


def prepare_episode(case_id, data_dir, *, source_scenario_id=None):
    """Read one named VR recording. Source inputs and reference labels stay separate."""
    name = source_scenario_id.strip().upper() if source_scenario_id else None
    record_file, record = _record(Path(data_dir), case_id, name)
    folder = record_file.parent
    def sibling(name):
        file = (folder / name).resolve(strict=True)
        if not file.is_relative_to(folder.resolve()):
            raise ValueError(f"Log {name} is outside the selected recording directory")
        return file
    frames_path, contacts_path = sibling(record["frames"]), sibling(record["contacts"])
    keyframes = sorted((folder/"keyframes").rglob("*.keyframes.json"))
    with gzip.open(frames_path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        _check_source(header, record)
        if header["scenario"]["id"] != record["scenario"]["id"]:
            raise ValueError("Frames and recording metadata declare different scenario IDs")
        parts = _parts(header)
        insertions = _insertions(keyframes, record, parts)
        _load_tracks(stream, header, insertions)
    friction = _load_observations(contacts_path, record, parts, insertions)
    hashes = {}
    for path in (record_file, frames_path, contacts_path, *keyframes):
        with path.open("rb") as stream:
            hashes[path.resolve().relative_to(folder.resolve()).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    seat = header["seat"]
    return {
        "case_id": case_id, "task": "table_assembly", "source_scenario_id": record["scenario"]["id"],
        "provenance": {"dataset_folder": folder.name, "record": record_file.name, "started": record["started"],
                       "assembly": record["assembly"], "files_sha256": hashes, "contact_window_s": CONTACT_WINDOW_S,
                       "poses": "Recorded VR right-handed xyz metres and xyzw; each physics timestamp appears once.",
                       "pair_errors": "Recorded VR measurements, independent of robot predictions."},
        "seat_criteria": {"distance_m": seat["dist_cm"]*.01, "axis_deg": seat["axis_deg"],
                          "roll_deg": seat["roll_deg"], "hold_s": seat["hold_s"]},
        "weld_on_seat": bool(header["scenario"].get("weld_on_seat", False)),
        "part_sliding_friction": friction,
        "parts": parts, "insertions": insertions,
        "legs_without_approach": sorted({p for p, row in parts.items() if "PEG" in row["anchors"]}
                                       - {i["leg"] for i in insertions}),
    }
