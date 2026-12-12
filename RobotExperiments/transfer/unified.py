"""One frozen ConDex -> physical planning -> measured execution protocol for all demo_share cases."""

import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile
import traceback

import numpy as np

from anchor_transfer import HoldSearch, trial
from anchor_view import export
from desk import DeskRoles, body_properties
from refine import RefinementSettings
from replay import replay_sequence
from robot import PandaWorkcell
from common import HERE, WORKSPACE, OPENING, REVISION, predict_condex, write_json
from scene import load_scene
from s2_roles import S2Roles
from transfer import target_scene

CASES = {"S1-A": "1_S1-A-2", "S1-B": "2_S1-B-2", "S1-C": "3_S1-C-2", "S2": "4_S2"}
TABLE = HERE.parent / "table_assembly"
BATCH = HERE.parents[1] / "runs/unified_transfer"


def read(path):
    return json.loads(path.read_bytes())


def validate(report, scene, mask):
    if (
        report.get("seed") != 17
        or report["network_inference_executed"] is not True
        or report.get("training_performed") is not False
        or set(report["parts"]) != set(scene["links"])
    ):
        raise ValueError("Expected one original pretrained prediction per physical link")
    for name, kind in [("net1", "Stage1Net"), ("net2", "Stage2CondNet")]:
        if report[name]["class"] != kind or report[name]["state_loaded_strictly"] is not True:
            raise ValueError("Expected frozen original weights for " + name)
    if bool(report.get("decode_policy", "").endswith("third_slot_bottom")) != mask:
        raise ValueError("Support mask does not match the experiment")
    for link, part in report["parts"].items():
        geo = scene["links"][link]
        if not (part["net1_forward_executed"] and part["net2_forward_executed"] and part["candidates"]):
            raise ValueError("Missing learned candidates for " + link)
        src = part["source"]
        age = src["age_s"]
        gap = (
            src["selection"]["selected_max_gap_m"]
            if "selection" in src
            else src["part_local_contact_to_mesh_max_m"]
        )
        if not 0 <= age <= 0.25 + 1e-9 or not 0 <= gap <= 0.001:
            raise ValueError("Input violates the common 0.25 s / 1 mm observation rule")
        if "mesh_sha256" in geo and src["mesh_sha256"] != geo["mesh_sha256"]:
            raise ValueError("Mesh changed after inference")
        if len(geo["points_m"]) != 2048 or len(geo["normals"]) != 2048:
            raise ValueError("Inconsistent surface sample count")
        for row in part["candidates"]:
            if len(row["points"]) != 3:
                raise ValueError("Expected a conditional contact triple")
            for point in row["points"]:
                j = point["point_index"]
                if (
                    type(j) is not int
                    or not 0 <= j < 2048
                    or not np.array_equal(point["position_part_m"], geo["points_m"][j])
                    or not np.array_equal(point["normal_part"], geo["normals"][j])
                ):
                    raise ValueError("Material point differs from network output")


def prepare(case, episode, folder, args):
    if case == "S2":
        scene = load_scene(episode, list(OPENING))
        scene["task"] = "box"
        predict_condex(episode, scene, folder / "network_predictions.json", bottom_decode=args.support_mask)
        write_json(folder / "scene.json", scene)
        return [dict(folder=".", source="S2", rejected={})]
    command = [
        os.environ["S2_TORCH_PYTHON"],
        str(TABLE / "transfer_inputs.py"),
        case,
        str(episode),
        str(folder),
    ]
    if args.support_mask:
        command.append("--support-mask")
    env = dict(os.environ, PYTHONPATH=os.environ["TRANSFER_DEPS"])
    subprocess.run(command, check=True, env=env)
    return read(folder / "segments.json")


def execute_one(folder, scene, profiles, reference, report):
    """Commit the least-cost certified hardware profile before reading any measured outcome."""
    feasible = [
        (s["replay"]["cost"], name) for name, s in profiles.items() if s["status"] == "profile_plan_accepted"
    ]
    if not feasible:
        return None
    cost, name = min(feasible)
    summary = profiles[name]
    out = folder / name
    chosen = summary["replay"]["selected"]
    plan = out / chosen
    write_json(
        folder / "selection.json",
        dict(profile=name, plan=chosen, cost=cost, feasible_costs={n: c for c, n in feasible}),
    )
    cell = PandaWorkcell(reference, scene, two_grippers=name == "GG")
    result = replay_sequence(
        scene,
        read(plan / "keyframes.json"),
        cell,
        reference_root=reference,
        output_dir=plan,
        trajectory=read(plan / "motion.json"),
    )
    write_json(plan / "result.json", result)
    summary.update(
        status=result["status"],
        motion_executed=result["motion_executed"],
        passed=result["passed"] if result["motion_executed"] else None,
        physics_file=chosen + "/result.json",
    )
    summary["replay"].update({k: summary[k] for k in ("status", "motion_executed", "passed")})
    write_json(out / "summary.json", summary)
    ranked = [(r["proposal_id"], r) for r in read(out / "target_search.json")]
    export(out, scene, report, read(out / "anchor_search.json"), ranked, summary)
    return name


def solve(folder, args, reference):
    scene = read(folder / "scene.json")
    report = read(folder / "network_predictions.json")
    validate(report, scene, args.support_mask)
    desk = scene["task"] == "assembly"
    if desk:
        for link, body in body_properties(scene).items():
            scene["links"][link].update(body=body, mass_kg=body["mass_kg"])
    scale = args.desk_scale if desk else args.box_scale
    masses = [scene["links"][name]["mass_kg"] for name in (("top", "leg") if desk else ("base", "lid"))]
    settings = RefinementSettings(
        position_radius_m=args.radius_mm * 0.001,
        options_per_anchor=args.options,
        pad_depth_tolerance_m=args.pad_depth_mm * 0.001,
        pad_normal_cosine=float(np.cos(np.deg2rad(args.pad_normal_deg))),
    )
    target = target_scene(scene, scale, masses)
    scene.update(load_stage="source")
    target.update(
        load_stage="target",
        planner_settings=asdict(settings),
        screen_endpoint_geometry=True,
        defer_profile_selection=True,
        mass_source="Recorded masses held fixed under geometric transfer",
    )
    write_json(folder / "scene.json", scene)
    write_json(folder / "target_scene.json", target)
    roles = DeskRoles if desk else S2Roles
    source_search = HoldSearch(scene, settings, regions=roles(scene))
    target_search = HoldSearch(target, settings, regions=roles(target))
    summary = dict(
        task=scene["task"],
        seed=17,
        networks={k: report[k]["sha256"] for k in ("net1", "net2")},
        reference_commit=REVISION,
        mask=report.get("decode_policy", "observed_group_masks"),
        scale=scale,
        masses_kg=masses,
        settings=asdict(settings),
        profiles={},
        status="planning",
        motion_executed=False,
        passed=None,
    )
    write_json(folder / "summary.json", summary)
    for name in ["GGP", "GG"] if args.tools == "auto" else [args.tools]:
        summary["profiles"][name] = trial(
            report, target, source_search, target_search, args, name == "GGP", folder, reference
        )
        write_json(folder / "summary.json", summary)
    profiles = summary["profiles"]
    chosen = execute_one(folder, target, profiles, reference, report)
    summary["selected_profile"] = chosen
    if chosen:
        summary.update({k: profiles[chosen][k] for k in ["status", "motion_executed", "passed"]})
    else:
        summary["status"] = (
            next(iter(profiles.values()))["status"] if len(profiles) == 1 else "no_certified_profile"
        )
    write_json(folder / "summary.json", summary)
    return summary


def overview(root, rows, settings, finished=False):
    cols = [
        "case",
        "segment",
        "leg",
        "status",
        "detail",
        "selected_profile",
        "motion_executed",
        "passed",
        "GGP",
        "GG",
        "folder",
    ]
    tmp = root / "results.tsv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "results.tsv")
    write_json(
        root / "summary.json",
        dict(
            finished=finished,
            settings=settings,
            rows=rows,
            executed=sum(r["motion_executed"] for r in rows),
            passed=sum(r["passed"] is True for r in rows),
            errors=sum(r["status"] == "error" for r in rows),
        ),
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument(
        "--tools",
        choices=["GGP", "GG", "auto"],
        default="GGP",
        help="auto compares preflight-qualified GG and GGP plans before a single rollout",
    )
    p.add_argument(
        "--support-mask", action=argparse.BooleanOptionalAction,
        help="Restrict Net2 slot 3 to the underside (enabled by default for GGP)"
    )
    p.add_argument("--desk-scale", type=float, default=2.0)
    p.add_argument("--box-scale", type=float, default=1.25)
    p.add_argument("--radius-mm", type=float, default=8.0)
    p.add_argument("--pad-depth-mm", type=float, default=0.5)
    p.add_argument("--pad-normal-deg", type=float, default=15.0)
    p.add_argument("--options", type=int, default=3)
    p.add_argument("--proposals", type=int, default=48)
    p.add_argument("--robot-budget", type=int, default=24)
    p.add_argument("--max-plans", type=int, default=4)
    args = p.parse_args(argv)
    if args.support_mask is None:
        args.support_mask = args.tools == "GGP"
    if (
        len(args.cases) != len(set(args.cases))
        or min(args.options, args.proposals, args.robot_budget, args.max_plans) < 1
        or not np.isfinite(
            [args.desk_scale, args.box_scale, args.radius_mm, args.pad_depth_mm, args.pad_normal_deg]
        ).all()
        or min(args.desk_scale, args.box_scale) <= 0
        or args.radius_mm < 0
        or not 0 < args.pad_depth_mm < 1
        or not 0 <= args.pad_normal_deg <= 15
        or args.tools == "GG"
        and args.support_mask
    ):
        p.error("Invalid bounds, duplicate task or incompatible support mask")
    return args


def main():
    args = parse_args()
    reference = Path(os.environ["S2_REFERENCE"])
    BATCH.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=BATCH, prefix="batch-"))
    print("Output:", root, flush=True)
    rows = []
    overview(root, rows, vars(args))
    for case in args.cases:
        episode = WORKSPACE / "data/demo_share_261127" / CASES[case]
        folder = root / case
        folder.mkdir()
        print(case, "reading demo and predicting contacts", flush=True)
        row = dict(case=case, segment="input", motion_executed=False, passed=None, status="error", folder=case)
        try:
            segments = prepare(case, episode, folder, args)
            if len(segments) != (1 if case == "S2" else 4):
                raise ValueError("Unexpected number of recorded segments")
        except Exception:
            (folder / "error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
            rows.append(row)
            overview(root, rows, vars(args))
            continue
        for segment in segments:
            dest = folder / segment["folder"]
            row = dict(
                case=case,
                segment=segment.get("number", "opening"),
                leg=segment.get("leg"),
                folder=str(dest.relative_to(root)),
                motion_executed=False,
                passed=None,
            )
            print(case, row["segment"], flush=True)
            try:
                if segment["rejected"]:
                    row["status"] = "observation_rejected"
                    row["reason"] = segment["rejected"]
                    row["detail"] = ", ".join(
                        f"{part} {item['status']}" for part, item in segment["rejected"].items()
                    )
                    write_json(dest / "summary.json", row)
                else:
                    result = solve(dest, args, reference)
                    row.update(
                        {k: result[k] for k in ("status", "selected_profile", "motion_executed", "passed")}
                    )
                    row.update({name: r["status"] for name, r in result["profiles"].items()})
                    row["detail"] = " | ".join(
                        f"{name} proposals {r['evaluated_proposals']}, load {r['held_all_loads']}/{r['unique_target_geometries']}, arms {r['initial_robot_pass']}/{r['initial_geometries_checked']}"
                        for name, r in result["profiles"].items()
                    )
            except Exception:
                row.update(status="error")
                (dest / "error.txt").write_text(traceback.format_exc())
                traceback.print_exc()
            rows.append(row)
            print(case, row["segment"], row["status"], "executed:", row["motion_executed"], flush=True)
            overview(root, rows, vars(args))
    overview(root, rows, vars(args), finished=True)
    print("Results:", root / "results.tsv", flush=True)
    return int(any(r["status"] == "error" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
