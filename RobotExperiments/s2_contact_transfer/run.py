"""Recorded S2 observations, coupled contact hypotheses and their physical checks."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from scene import load_scene
from transfer import target_scene, transfer_proposal


HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("S2_WORKSPACE", HERE.parents[2] / "Shmin_ConDexScale"))
EPISODE = WORKSPACE / "data/demo_share_261127/4_S2"
OPENING = ("open_start", "opening", "opening_late", "open_done", "hold_final")
REVISION = "9f42d939c031835cecb5735c0a935d27bb62f29f"
# Reference paper_free.PaperFreeProblem and native Panda tip/pad geometry.
TOOLS = {"P": dict(type="point", friction=0.8, force_limit_n=40.0),
         "G": dict(type="gripper", friction=0.8, force_limit_n=18.0, aperture_m=0.07996)}


def profiles(counts):
    for count in counts:
        for kinds in itertools.product(TOOLS, repeat=count):
            if kinds.count("P") <= 1 and kinds.count("G") <= 2:
                yield [TOOLS[kind].copy() for kind in kinds]


def observed_groups(frame):
    grouped = defaultdict(list)
    for i, unit in enumerate(frame["units"]):
        grouped[unit["hand"], unit["link"]].append(i)
    return list(grouped.values())


def observed_proposals(scene, frame):
    """Reference-style given groups. Retain a measured contact surface on each link."""
    groups = observed_groups(frame)
    if not 1 <= len(groups) <= 3:
        return []
    sites = []
    for group in groups:
        units = [frame["units"][i] for i in group]
        link = units[0]["link"]
        surface = scene["links"][link]
        contacts = np.concatenate([u["points_m"] for u in units])
        normals = np.concatenate([u["normals"] for u in units])
        # Start at the measured contact closest to the group centroid, which can
        # itself lie in empty space or inside the solid for a wraparound grasp.
        representative = int(np.argmin(np.linalg.norm(contacts - contacts.mean(axis=0), axis=1)))
        distances = np.linalg.norm(np.asarray(surface["points_m"]) - contacts[representative], axis=1)
        compatible = np.asarray(surface["normals"]) @ normals[representative] > 0.5
        if not np.any(compatible):
            return []
        j = int(np.argmin(np.where(compatible, distances, np.inf)))
        sites.append(dict(link=link, point_index=j, position_local_m=surface["points_m"][j],
                          normal_local=surface["normals"][j], observed_gap_m=float(distances[j])))
    return [dict(frame=frame["name"], groups=groups, profile=specs,
                 anchors=[dict(site, kind="P" if spec["type"] == "point" else "G")
                          for site, spec in zip(sites, specs)]) for specs in profiles([len(groups)])]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda val: val.tolist() if isinstance(val, (np.ndarray, np.generic))
                  else _unsupported(val))
        stream.write("\n")
    temporary.replace(path)


def _unsupported(value):
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def summarize_frame(frame):
    return dict(phase=frame["name"], t=frame["t"], hinge_deg=float(np.degrees(frame["hinge_rad"])),
                contacts=[(u["hand"], u["anatomy"], u["link"]) for u in frame["units"]],
                contact_pose_residual_m=frame["max_contact_pose_residual_m"])


def run(args):
    from refine import RefinementSettings, _anchor_options, refine_proposal
    from robot import PandaWorkcell
    if args.checkpoint:
        from model import load_trained_model, predict_frame
        model = load_trained_model(args.checkpoint, device=args.device)
    condex = not args.checkpoint and not args.observed_groups
    two_grippers = getattr(args, "two_grippers", False)
    shared_contact_checkpoint = getattr(args, "net1_shared_contact", None)
    phases = args.phase or list(OPENING)
    source = load_scene(args.episode, phases)
    reference = Path(os.environ.get("S2_REFERENCE", WORKSPACE / "reference/scale-aware-contact-transfer"))
    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = HERE.parents[1] / "runs/s2_contact_transfer"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=parent, prefix="s2-"))
    print(f"Output: {output}", flush=True)
    if condex:
        from condex_proposals import LEARNING, load_condex, proposals_for_frame
        from robot_targets import select_targets
        prediction_file = output / "network_predictions.json"
        command = [os.environ.get("S2_TORCH_PYTHON", sys.executable), str(LEARNING / "predict.py"),
                   "--output", str(prediction_file)]
        if shared_contact_checkpoint:
            command.extend(["--net1-shared-contact", str(shared_contact_checkpoint)])
        subprocess.run(command, check=True)
        report = load_condex(prediction_file, args.episode, source, shared_contact=bool(shared_contact_checkpoint))
    scene = target_scene(source, args.target_scale, args.target_masses)
    settings = RefinementSettings(position_radius_m=0., options_per_anchor=1) if condex else RefinementSettings()
    workcell = PandaWorkcell(reference, scene, two_grippers=two_grippers)
    write_json(output / "scene.json", source)
    if scene is not source:
        write_json(output / "target_scene.json", scene)
    mode = "frozen_condex_net1_net2" if condex else "shared_prn_can" if args.checkpoint else "observed_hand_link_groups"
    checkpoint_hash = None
    if args.checkpoint:
        with args.checkpoint.open("rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(source=str(args.episode.resolve()), reference_commit=REVISION, workcell=workcell.metadata,
                   proposal_source=mode, checkpoint_sha256=checkpoint_hash,
                   surface_sampling_seed=17, scene_points=sum(len(g["points_m"]) for g in scene["links"].values()),
                   source_to_target_scale=args.target_scale,
                   target_masses_kg={k: v["mass_kg"] for k, v in scene["links"].items()},
                   status="running", motion_executed=False, keyframes=[], output=str(output))
    if condex:
        summary["networks"] = {key: report[key] for key in ("net1","net2")}
        summary["net1_variant"] = "shared-contact" if shared_contact_checkpoint else "original"
        summary["inference_phase"] = "open_start"
        summary["predictions_file"] = prediction_file.name
        summary["tool_configuration"] = "two_grippers" if two_grippers else "two_grippers_and_support_tip"
        # Jaw placement is link-local and invariant across held poses.
        pad_cache = {}
        def pad_ok(anchor):
            key = (anchor["link"], anchor["point_index"], anchor["opposite_point_index"])
            if key not in pad_cache:
                pad_cache[key] = bool(_anchor_options(scene["links"][anchor["link"]], anchor, TOOLS["G"], settings))
            return pad_cache[key]
    write_json(output / "summary.json", summary)
    records = []
    for source_frame, frame in zip(source["keyframes"], scene["keyframes"]):
        diagnostics = {}
        if condex:
            proposals = proposals_for_frame(report, source_frame, pad_ok=pad_ok, diagnostics=diagnostics,
                                            support_tip=not two_grippers)
        elif args.checkpoint:
            proposals = predict_frame(model, source, source_frame, list(profiles(range(1, 4))),
                                      partition_budget=128, keep_partitions=2, beam_width=2)
        else:
            proposals = observed_proposals(source, source_frame)
        candidates = []
        for source_proposal in proposals:
            prior = refine_proposal(source, source_frame, source_proposal, settings=settings)
            proposal = transfer_proposal(source_proposal, prior, scene)
            same_problem = scene is source and all(a["point_index"] == b["point_index"] for
                                                   a, b in zip(source_proposal["anchors"], proposal["anchors"]))
            physical = prior if same_problem else refine_proposal(scene, frame, proposal, settings=settings)
            robot = workcell.check(frame, proposal, physical, settings=settings) if physical["feasible"] else None
            candidates.append(dict(source_proposal=source_proposal, source_refinement=prior,
                                   source_geometry_fallback=not prior["feasible"], proposal=proposal,
                                   target_solve_reused_identical_problem=same_problem, refinement=physical, robot=robot))
        records.append(candidates)
        write_json(output / f'{frame["name"]}.json', candidates)
        counts = dict(frame=frame["name"], candidates=len(candidates),
                      contact_pass=sum(bool(c["refinement"]["feasible"]) for c in candidates),
                      robot_pass=sum(bool(c["robot"] and c["robot"]["feasible"]) for c in candidates))
        if diagnostics:
            counts["jaw_screen"] = diagnostics
            targets_path = output / f'{frame["name"]}_robot_targets.json'
            write_json(targets_path, select_targets(frame, candidates, workcell.registration))
            counts["robot_targets_file"] = targets_path.name
        summary["keyframes"].append(counts)
        write_json(output / "summary.json", summary)
        print(f"{frame['name']}: {len(candidates)} candidates, {counts['contact_pass']} contact passes, "
              f"{counts['robot_pass']} robot keyframe passes", flush=True)
    if args.replay:
        from sequence import replay_opening
        result = replay_opening(scene, records, workcell, output, reference)
        summary["replay"] = result
        summary["motion_executed"] = bool(result["motion_executed"])
    summary["status"] = "completed"
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("scene", help="Show the synchronized input and hinge angles")
    evaluate = sub.add_parser("s2", help="Score S2 recorded poses with observed or learned contact priors")
    for p in (inspect, evaluate):
        p.add_argument("--episode", type=Path, default=EPISODE)
        p.add_argument("--phase", nargs="+", help="Recorded phase name(s), in recording order")
    inspect.add_argument("--output", type=Path, help="Save the scene as a new JSON file")
    mode = evaluate.add_mutually_exclusive_group()
    mode.add_argument("--condex", action="store_true", help="Use pretrained Dexonomy Net1 and Net2 (default)")
    mode.add_argument("--observed-groups", action="store_true", help="Use recorded hand/link groups as supplied groups")
    mode.add_argument("--checkpoint", type=Path, help="Use trained shared PRN/CAN weights")
    mode.add_argument("--net1-shared-contact", type=Path, metavar="PT",
                      help="Use the trained contact-aware Net1 with the original ConDex Net2")
    evaluate.add_argument("--two-grippers", action="store_true",
                          help="Use one ConDex gripper on each link without a support tip")
    evaluate.add_argument("--target-scale", type=float, default=1., help="Target/source geometric length ratio")
    evaluate.add_argument("--target-masses", nargs=2, type=float, metavar=("BASE_KG", "LID_KG"))
    evaluate.add_argument("--device", default="cpu", help="PyTorch device for learned proposals")
    evaluate.add_argument("--output", type=Path, help="A new run directory")
    evaluate.add_argument("--replay", action="store_true", help="Check the complete held opening sequence in MuJoCo")
    args = parser.parse_args()
    if args.command == "scene":
        scene = load_scene(args.episode, args.phase)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                json.dump(scene, stream, allow_nan=False)
        for frame in scene["keyframes"]:
            print(json.dumps(summarize_frame(frame)))
    else:
        if args.two_grippers and (args.checkpoint or args.observed_groups):
            parser.error("--two-grippers uses the archived ConDex Net1/Net2 predictor")
        if not args.checkpoint and not args.observed_groups and args.device != "cpu":
            parser.error("The archived ConDex predictor runs on CPU")
        if args.replay and args.phase and (len(args.phase) != len(OPENING) or set(args.phase) != set(OPENING)):
            parser.error("--replay requires the entire recorded open_start through hold_final interval")
        run(args)


if __name__ == "__main__":
    main()
