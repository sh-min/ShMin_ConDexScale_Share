"""Export full learned contact triples and mechanical inputs for the common planner.

This process owns the PyTorch/trimesh environment. No planner outcome enters
the predictor. The independently moving leg is canonicalized to "leg".
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_selection import apply_mesh_contact_selection
from episode import prepare_episode
from geometry import _attached, _check_bore, _collision, _frames_to_seat, _pose, required_meshes
from grasp import _contact_records, _surface, load_mesh, load_models, sha
from features import build_observed_inputs
from predict import predict


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, default=lambda a: a.tolist()))
    tmp.replace(path)


def geometry(meta, folder, output):
    name = meta["mesh_name"]
    path = folder / "meshes" / f"{name}.obj"
    mesh, pieces, method = _collision(path, meta["scale"], folder / "collision")
    if "HOLE" in meta["anchors"]:
        _check_bore(mesh, pieces, _pose(meta["anchors"]["HOLE"]))
    chunks = []
    for kind, *shape in pieces:
        if kind == "mesh":
            chunks.append(dict(vertices=shape[0].vertices, faces=shape[0].faces))
        else:
            chunks.append(dict(center=shape[0], half=shape[1]))
    cad = output / f"{name}.npz"
    np.savez(cad, vertices=mesh.vertices, faces=mesh.faces)
    display = mesh.simplify_quadric_decimation(face_count=6000) if len(mesh.faces) > 12000 else mesh
    return dict(
        mesh=str(path),
        mesh_sha256=sha(path),
        component_scale=meta["scale"],
        full_cad=str(cad),
        vertices_m=display.vertices,
        faces=display.faces,
        display_decimated=display is not mesh,
        collision_method=method,
        pieces=chunks,
        center_m=mesh.center_mass,
        inertia_per_kg=mesh.moment_inertia / mesh.volume,
    )


def frames_for_segment(seg, criteria):
    # Keep the actual two free poses up to the first recorded seat. Do not
    # copy post-seat welded states. The final dwell tests physical retention.
    seq = _frames_to_seat(seg)
    timeline = np.asarray([f["st_s"] for f in seq])
    if len(seq) < 2 or np.any(np.diff(timeline) <= 0):
        raise ValueError("Missing positive-duration recorded insertion")
    indices = sorted({int(abs(timeline - t).argmin()) for t in np.linspace(timeline[0], timeline[-1], 5)})
    frames = []
    for k, index in enumerate(indices):
        f = seq[index]
        poses = {
            link: _pose(f["poses"][name]) for link, name in [("top", seg["top_part"]), ("leg", seg["leg"])]
        }
        frames.append(
            dict(
                name="approach" if k == 0 else f"insertion_{k}",
                st=f["st_s"],
                frame_i=f["frame_i"],
                world_from_link=poses,
                units=[],
            )
        )
    frames[-1]["name"] = "seat_target" if seg["seat_t_s"] is not None else "last_observed"
    frames.append(dict(frames[-1], name="hold_final", st=timeline[-1] + criteria["hold_s"] + 0.10))
    return frames


def inputs(case_id, folder, root, mask):
    ep = prepare_episode(case_id, folder)
    meshes = required_meshes(ep, folder / "meshes")
    selection = apply_mesh_contact_selection(ep, folder, meshes)
    save(root / "contact_selection.json", selection)
    models = load_models()
    assets, samples = {}, {}
    cases = []
    for seg in ep["insertions"]:
        out = root / f"insertion-{seg['number']:02}"
        out.mkdir()
        row = dict(
            folder=out.name,
            number=seg["number"],
            leg=seg["leg"],
            socket=seg["socket"],
            source=ep["source_scenario_id"],
            rejected={},
        )
        cases.append(row)
        roles = [("top", seg["top_part"]), ("leg", seg["leg"])]
        observations = seg["observations"]
        for link, part in roles:
            audit = observations[part]["mesh_contact_selection"]
            if audit["status"] not in ("original_mesh_valid", "earlier_mesh_valid"):
                row["rejected"][part] = audit
        if row["rejected"]:
            save(out / "observation_rejection.json", row)
            continue
        frames = frames_for_segment(seg, ep["seat_criteria"])
        attachments = _attached(seg, ep)
        links, components = {}, {}
        top_pose = _pose(seg["initial_poses"][seg["top_part"]])
        for part in [*attachments, seg["leg"]]:
            meta = ep["parts"][part]
            key = (meta["mesh_name"], meta["scale"])
            if key not in assets:
                assets[key] = geometry(meta, folder, root)
            link = "leg" if part == seg["leg"] else "top"
            rel = (
                np.eye(4)
                if part in (seg["leg"], seg["top_part"])
                else np.linalg.solve(top_pose, _pose(seg["initial_poses"][part]))
            )
            asset = assets[key]
            components[part] = dict(
                link=link,
                transform=rel,
                mass_kg=meta["mass_kg"],
                **{
                    k: asset[k]
                    for k in ("center_m", "inertia_per_kg", "pieces", "collision_method", "mesh_sha256")
                },
            )
            if part in (seg["leg"], seg["top_part"]):
                links[link] = {k: v for k, v in asset.items() if k != "pieces"}
        report = dict(
            **models.metadata,
            training_performed=False,
            network_inference_executed=True,
            dataset=ep["source_scenario_id"],
            source=ep["provenance"],
            parts={},
            decode_policy="top_third_slot_bottom" if mask else "observed_group_masks",
        )
        for link, part in roles:
            obs = observations[part]
            geo = links[link]
            key = (geo["mesh"], geo["component_scale"])
            if key not in samples:
                samples[key] = _surface(load_mesh(*key))
            pts, normals, center, radius = samples[key]
            geo.update(points_m=pts, normals=-normals)
            source = dict(
                contacts=_contact_records(obs["contacts"]),
                mesh_sha256=geo["mesh_sha256"],
                original_part=part,
                contact_step_st_s=obs["contact_st_s"],
                age_s=obs["age_s"],
                selection=obs["mesh_contact_selection"],
                component_scale=geo["component_scale"],
            )

            def build(part_id, **options):
                return build_observed_inputs(
                    part_id,
                    obs["hand"],
                    source,
                    seg["initial_poses"][part],
                    pts,
                    normals,
                    center,
                    radius,
                    **options,
                )

            with torch.inference_mode():
                prediction = predict(
                    link,
                    models.net1,
                    models.net2,
                    models.vocab,
                    input_builder=build,
                    bottom_decode=mask and link == "top",
                )
            report["parts"][link] = prediction
        save(out / "network_predictions.json", report)
        save(
            out / "scene.json",
            dict(
                task="assembly",
                episode=ep["source_scenario_id"],
                links=links,
                components=components,
                keyframes=frames,
                source_to_target_scale=1.0,
                registration_reference=dict(
                    phase="approach", world_from_base=frames[0]["world_from_link"]["top"]
                ),
                gravity_world_m_s2=[0, 0, -9.81],
                friction=ep["part_sliding_friction"],
                assembly=dict(
                    leg=seg["leg"],
                    socket=seg["socket"],
                    insertion=seg["number"],
                    peg=_pose(ep["parts"][seg["leg"]]["anchors"]["PEG"]),
                    hole=_pose(ep["parts"][seg["socket"]]["anchors"]["HOLE"]),
                    roll_lock=seg["roll_lock"],
                    criteria=ep["seat_criteria"],
                    recorded_seat=seg["seat_t_s"] is not None,
                ),
            ),
        )
    save(root / "segments.json", cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["S1-A", "S1-B", "S1-C"])
    p.add_argument("episode", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--support-mask", action="store_true")
    a = p.parse_args()
    inputs(a.case, a.episode, a.output, a.support_mask)
