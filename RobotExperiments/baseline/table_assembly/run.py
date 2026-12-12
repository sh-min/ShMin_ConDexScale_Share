"""Prepare a recorded table assembly or transfer its tabletop and leg grasps to two Panda arms."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp


HERE = Path(__file__).resolve().parent
CASE_IDS = ("S1-A", "S1-B", "S1-C", "S2-A")
LOCAL_DEMO_ROOT = HERE.parents[3] / "Shmin_ConDexScale/data/demo_share_261127"


def write_json(path, contents):
    # Readers can open previous completed stages even if the next one is interrupted.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contents, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def source_directory(args, case):
    if args.episode_dir:
        src = args.episode_dir
    elif case["default_episode_folder"]:
        src = (args.demo_root or LOCAL_DEMO_ROOT) / case["default_episode_folder"]
    else:
        raise ValueError(f"{case['case_id']} 원본은 --episode-dir로 명시하세요. 자동으로 선택하는 시연이 없습니다.")
    if not src.is_dir():
        raise FileNotFoundError(f"시연 폴더를 찾을 수 없습니다: {src}. --episode-dir로 실제 경로를 지정하세요.")
    return src.resolve()


def summarize_episode(episode):
    rows = []
    for seg in episode["insertions"]:
        observations = seg["observations"]
        rows.append({
            "number": seg["number"], "leg": seg["leg"], "socket": seg["socket"],
            "holder_hand": seg["holder_hand"], "manipulator_hand": seg["manipulator_hand"],
            "approach_t_s": seg["approach_t_s"], "recorded_seat_t_s": seg["seat_t_s"],
            "trajectory_samples": len(seg["frames"]),
            "observations": {part: obs["status"] for part, obs in observations.items()},
        })
    return rows


def required_meshes(episode, mesh_dir):
    needed = {part for seg in episode["insertions"] for part in (seg["top_part"], seg["leg"])}
    meshes = {}
    for part in sorted(needed):
        name = episode["parts"][part]["mesh_name"]
        if name != Path(name).name or not name or name in {".", ".."}:
            raise ValueError(f"Invalid mesh name for {part}: {name!r}")
        meshes[part] = mesh_dir / f"{name}.obj"
    missing = sorted({str(path) for path in meshes.values() if not path.is_file()})
    if missing:
        raise FileNotFoundError("책상 시연의 원본 OBJ 메시가 필요합니다. --mesh-dir를 확인하세요:\n" +
                                "\n".join(missing))
    return meshes


def compute_grasps(episode, meshes, max_gap_m, *, tabletop_tool="gripper", net1_variant="original"):
    from grasp import load_models, predict_grasp

    models = load_models(net1_variant)
    reports = {}
    for seg in episode["insertions"]:
        per_part = {}
        gripped_parts = (seg["leg"],) if tabletop_tool == "tip" else (seg["top_part"], seg["leg"])
        for part in gripped_parts:
            obs = seg["observations"][part]
            if obs["status"] != "ok":
                report = {"status": obs["status"], "reason": obs.get("reason", obs["status"]),
                          "grasps": [], "selected": None}
            else:
                report = predict_grasp(
                    models, part=part, hand=obs["hand"], contacts=obs["contacts"],
                    mesh_path=meshes[part], component_scale=episode["parts"][part]["scale"],
                    max_observation_gap_m=max_gap_m,
                    source={"case_id": episode["case_id"],
                            "source_scenario_id": episode["source_scenario_id"],
                            "insertion_number": seg["number"], "contact_st_s": obs["contact_st_s"],
                            "age_s": obs["age_s"]},
                )
            per_part[part] = report
        reports[str(seg["number"])] = per_part
    return {"model_metadata": models.metadata, "insertions": reports}


def record_preview(run, episode, segment, reports, mesh_dir, collision_dir, cell, identity, tabletop_tool,
                   fixed_distance=None, elevation_offset=0.):
    from desk_preview_trial import run_preview_trial
    from preview_video import PhysicsPreviewVideo

    path = run / "preview.mp4"
    print(f"MuJoCo 미리보기: {segment['leg']} → {segment['socket']}", flush=True)
    peg = episode["parts"][segment["leg"]]["anchors"]["PEG"][:3]
    hole = episode["parts"][segment["socket"]]["anchors"]["HOLE"][:3]
    with PhysicsPreviewVideo(path, leg=segment["leg"], socket=segment["socket"],
                             top=segment["top_part"], fps=24, peg_local=peg, hole_local=hole,
                             tabletop_tool=tabletop_tool, fixed_distance=fixed_distance,
                             elevation_offset=elevation_offset) as video:
        result = run_preview_trial(episode, segment, reports, mesh_dir, collision_dir,
                                   on_frame=video.capture, cell=cell, fps=24, tabletop_tool=tabletop_tool)
    saved = path.is_file() and path.stat().st_size > 0
    write_json(run / "preview.json", {**result, **identity, "video": path.name if saved else None})
    if saved:
        print(f"영상: {path}", flush=True)
    else:
        print(f"저장할 물리 프레임이 없습니다 ({result['status']}). 자세한 이유: {run / 'preview.json'}",
              file=sys.stderr, flush=True)
    return {"status": result["status"], "preview_video": str(path) if saved else None,
            "preview_steps_completed": result.get("steps_completed", 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASE_IDS)
    parser.add_argument("--stage", choices=("inspect", "plan", "physics", "preview"), required=True,
                        help="Inspect, plan, simulate eligible robot insertions, or film a recorded-wrist diagnostic.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo-root", type=Path, help="Extracted demo_share_261127; S1-A has a known folder.")
    source.add_argument("--episode-dir", type=Path, help="One episode with frame/contact logs and keyframes.")
    parser.add_argument("--source-scenario-id", help="Explicit source ID for a confirmed S2-A recording.")
    parser.add_argument("--mesh-dir", type=Path, help="Original part-local, unscaled meshes in RH metres.")
    parser.add_argument("--contact-policy", choices=("latest", "latest-mesh-valid"), default="latest",
                        help="Use the original latest observation, or the latest complete hand observation "
                             "within 0.25 s whose contacts all meet the observation tolerance.")
    parser.add_argument("--preview-insertion", type=int, metavar="N",
                        help="Film this recorded insertion number (default 1 in preview mode).")
    parser.add_argument("--preview-gap-mm", type=float, metavar="MM",
                        help="Preview-only observed hand contact tolerance in mm (default 1.5).")
    parser.add_argument("--preview-fixed-distance", type=float, metavar="M",
                        help="Fix both preview cameras this many metres from the initial assembly.")
    parser.add_argument("--preview-elevation-offset", type=float, metavar="DEG",
                        help="Tilt both fixed cameras by this many degrees; negative looks farther down.")
    parser.add_argument("--tabletop-tool", choices=("gripper", "tip"),
                        help="Tool for the tabletop in preview (default gripper); the leg always uses a gripper.")
    parser.add_argument("--net1", choices=("original", "shared-contact"),
                        help="Net1 partition scorer for plan, physics or preview; the original Net2 decodes both.")
    parser.add_argument("--open-video", action="store_true", help="Open the completed preview MP4 with xdg-open.")
    parser.add_argument("--cell", type=Path, help="Calibrated cell registration and two Panda base placements.")
    parser.add_argument("--collision-dir", type=Path, help="CAD convex collision pieces for physics or preview.")
    parser.add_argument("--output-root", type=Path, default=Path("runs"),
                        help="Each call creates a unique table_assembly/CASE/run folder under this directory.")
    args = parser.parse_args()
    case = json.loads((HERE / args.case / "case.json").read_text(encoding="utf-8"))
    preview = args.stage == "preview"
    if not preview and any((args.preview_insertion is not None, args.preview_gap_mm is not None,
                            args.preview_fixed_distance is not None, args.tabletop_tool is not None,
                            args.open_video)):
        parser.error("--preview-insertion, --preview-gap-mm, --preview-fixed-distance, --tabletop-tool and --open-video "
                     "require --stage preview")
    if args.stage == "inspect" and args.net1 is not None:
        parser.error("--net1 requires --stage plan, physics or preview")
    tabletop_tool = args.tabletop_tool or "gripper"
    net1_variant = args.net1 or "original"
    if args.preview_insertion is not None and args.preview_insertion < 1:
        parser.error("--preview-insertion must be a positive insertion number")
    if args.preview_gap_mm is not None and (not math.isfinite(args.preview_gap_mm) or args.preview_gap_mm <= 0):
        parser.error("--preview-gap-mm must be a positive finite number")
    if args.preview_fixed_distance is not None and (not math.isfinite(args.preview_fixed_distance)
                                                    or args.preview_fixed_distance <= 0):
        parser.error("--preview-fixed-distance must be a positive finite number")
    if args.preview_elevation_offset is not None and (
            not preview or args.preview_fixed_distance is None or not math.isfinite(args.preview_elevation_offset)):
        parser.error("--preview-elevation-offset requires a finite angle and a fixed preview camera")
    gap_mm = (args.preview_gap_mm or 1.5) if preview else 1.0
    if preview:
        os.environ.setdefault("MUJOCO_GL", "egl")
    if args.stage == "inspect" and args.cell:
        parser.error("--cell is used with --stage plan or physics")
    if args.stage == "inspect" and args.mesh_dir and args.contact_policy == "latest":
        parser.error("For a mesh-aware inspection, use --contact-policy latest-mesh-valid")
    if args.collision_dir and args.stage not in ("physics", "preview"):
        parser.error("--collision-dir is used with --stage physics or preview")
    if args.collision_dir and not args.collision_dir.is_dir():
        parser.error(f"충돌 형상 폴더를 찾을 수 없습니다: {args.collision_dir}")
    try:
        directory = source_directory(args, case)
        cell = json.loads(args.cell.read_bytes()) if args.cell else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    parent = args.output_root.resolve() / case["task"] / case["case_id"]
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(mkdtemp(prefix=f"{stamp}-{args.stage}-", dir=parent))
    print(f"결과 폴더: {run}", flush=True)
    summary = {"task": case["task"], "case_id": case["case_id"],
               "baseline": case["baseline"] and not preview and net1_variant == "original",
               "stage": args.stage, "episode_dir": str(directory), "status": "reading_episode",
               "contact_policy": args.contact_policy, "observation_gap_tolerance_mm": gap_mm,
               "robot_physical_seating": "not_evaluated"}
    write_json(run / "summary.json", summary)
    try:
        from episode import prepare_episode
        episode = prepare_episode(args.case, directory, source_scenario_id=args.source_scenario_id)
        provenance = episode["provenance"]
        identity = {"task": case["task"], "baseline": summary["baseline"], "case_id": args.case,
                    "source_scenario_id": episode["source_scenario_id"],
                    "source_record_sha256": provenance["files_sha256"][provenance["record"]],
                    "contact_policy": args.contact_policy, "observation_gap_tolerance_mm": gap_mm}
        if args.stage != "inspect":
            identity["net1_variant"] = net1_variant
        inputs = episode
        if preview:
            number = args.preview_insertion or 1
            matches = [seg for seg in episode["insertions"] if seg["number"] == number]
            if len(matches) != 1:
                raise ValueError(f"시연에서 {number}번 삽입을 찾을 수 없습니다.")
            inputs = {**episode, "insertions": matches}
            identity.update(stage="preview", preview_insertion=number, panda_reachability_checked=False,
                            tabletop_tool=tabletop_tool)
        summary.update(**identity, legs_without_approach=episode["legs_without_approach"])
        if case.get("source_video"):
            record_dir = directory if (directory / provenance["record"]).is_file() else (
                directory / provenance["dataset_folder"])
            source_video = record_dir / case["source_video"]
            if source_video.is_file():
                summary["source_vr_video"] = str(source_video)
                print(f"원본 VR 시연 영상: {source_video}", flush=True)
        if args.stage != "inspect" or args.contact_policy == "latest-mesh-valid":
            if not (directory / provenance["record"]).is_file():
                directory = directory / provenance["dataset_folder"]
            mesh_dir = (args.mesh_dir or directory / "meshes").resolve()
            summary.update(mesh_dir=str(mesh_dir), status="checking_meshes")
            meshes = required_meshes(inputs, mesh_dir)
            if args.contact_policy == "latest-mesh-valid":
                from contact_selection import apply_mesh_contact_selection
                summary["status"] = "checking_hand_contacts"
                write_json(run / "summary.json", summary)
                observed_inputs = inputs
                if tabletop_tool == "tip":
                    # This configuration only uses the human contact observation on the leg.
                    segment = inputs["insertions"][0]
                    leg = segment["leg"]
                    observed_inputs = {**inputs, "insertions": [
                        {**segment, "observations": {leg: segment["observations"][leg]}}]}
                selection = apply_mesh_contact_selection(observed_inputs, directory, meshes,
                                                         max_observation_gap_m=gap_mm / 1000)
                write_json(run / "contact_selection.json", {**identity, **selection})
                summary["mesh_valid_insertions"] = selection["insertions_mesh_valid"]
                summary["mesh_checked_insertions"] = selection["insertions_total"]
                print(f"메시 입력 조건 통과: {selection['insertions_mesh_valid']}/{selection['insertions_total']}개 삽입 구간",
                      flush=True)
        write_json(run / "episode.json", {**inputs, **identity})
        summary["recorded_insertions"] = summarize_episode(inputs)
        if args.stage == "inspect":
            summary["status"] = "inspected"
        else:
            summary.update(seed=17, status="predicting_grasps")
            write_json(run / "summary.json", summary)
            grasps = compute_grasps(inputs, meshes, gap_mm / 1000, tabletop_tool=tabletop_tool,
                                    net1_variant=net1_variant)
            write_json(run / "grasps.json", {**identity, **grasps})
        if preview:
            segment = inputs["insertions"][0]
            collision_dir = args.collision_dir or (directory / "collision")
            summary.update(status="recording_preview", collision_dir=str(collision_dir))
            write_json(run / "summary.json", summary)
            info = record_preview(run, episode, segment, grasps["insertions"][str(segment["number"])],
                                  mesh_dir, collision_dir, cell, identity, tabletop_tool,
                                  fixed_distance=args.preview_fixed_distance,
                                  elevation_offset=args.preview_elevation_offset or 0.)
            summary.update(info)
        elif args.stage in ("plan", "physics"):
            summary["status"] = "planning"
            write_json(run / "summary.json", summary)
            from robot import plan_insertions
            result = plan_insertions(episode, grasps["insertions"], cell, mesh_dir=mesh_dir)
            write_json(run / "robot_plan.json", {**identity, **result})
            summary.update(status=result["status"], robot_kinematics=result["summary"])
            if args.stage == "physics":
                from physics import replay_insertions
                summary["status"] = "simulating_contacts"
                write_json(run / "summary.json", summary)
                dynamics = replay_insertions(episode, grasps["insertions"], result,
                                             mesh_dir=mesh_dir, collision_dir=args.collision_dir)
                write_json(run / "physics.json", {**identity, **dynamics})
                summary.update(status=dynamics["status"], robot_physical_seating=dynamics["summary"])
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        summary.update(failed_stage=summary["status"], status="error", error=str(exc))
        write_json(run / "summary.json", summary)
        print(f"{args.case}: {exc}", file=sys.stderr)
        return 2
    write_json(run / "summary.json", summary)
    print(f"{args.case}: {summary['status']} ({run / 'summary.json'})")
    if preview:
        if not summary["preview_video"]:
            return 2
        if args.open_video:
            try:
                subprocess.Popen(["xdg-open", summary["preview_video"]], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as exc:
                print(f"재생기를 열 수 없습니다. 위 영상 경로를 직접 여세요 ({exc}).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
