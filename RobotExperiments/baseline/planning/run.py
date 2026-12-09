"""Transfer S2 grasp predictions to two grippers and plan the CAD underside point arm."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=HERE / "data/predictions.json",
                        help="S2 base and lid predictions in the archived Net1/Net2 format")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New or empty output directory")
    args = parser.parse_args()
    predictions = args.predictions.resolve(strict=True)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        parser.error(f"Choose a new or empty output directory: {directory}")

    sys.path.insert(0, str(HERE / "scripts"))
    from s2_learned_robot import dump, run
    from s2_point_support import plan_support

    source = directory / "mesh_opposing_pad"
    run(predictions, source, mesh_opposing_pad=True)
    transfer = json.loads((source / "robot_transfer.json").read_bytes())
    if transfer["status"] != "feasible_robot_plan":
        raise SystemExit(f"{transfer['status']}. Rejected candidates: {source / 'robot_transfer.json'}")
    if transfer["predictions_sha256"] != hashlib.sha256(predictions.read_bytes()).hexdigest():
        raise ValueError("Transfer report and prediction file do not match")
    reach = json.loads((source / "reach_two_grippers.json").read_bytes())
    for role, part in (("right_base", "base"), ("left_lid", "lid")):
        selected = transfer["selected"][part]["jaw"]
        recorded = reach["arms"][role]["jaw_test"]
        for key in ("learned_point_indices", "pads_robot_world_m"):
            if selected[key] != recorded[key]:
                raise ValueError(f"Inconsistent {key} for {role}")
    for name in ("opening_plan.json", "reach_two_grippers.json"):
        shutil.copyfile(source / name, directory / name)
    support = plan_support(directory)
    support["gripper_predictions_sha256"] = transfer["predictions_sha256"]
    support["support_target_source"] = "S2 CAD underside and assembly center of mass"
    path = directory / "point_support_plan.json"
    dump(path, support)
    if not support["summary"]["passed"]:
        raise SystemExit(f"Underside support failed one or more sampled clearance checks: {path}")
    print(f"Accepted underside-tip plan: {path}")


if __name__ == "__main__":
    main()
