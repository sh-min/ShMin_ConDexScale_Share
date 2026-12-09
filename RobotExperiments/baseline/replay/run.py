"""Replay the S2 opening with a free base, two grippers and optional underside contact."""

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_PLANS = Path(__file__).resolve().parents[1] / "inputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, default=DEFAULT_PLANS,
                        help="Directory containing the two gripper reach, opening and underside tip plans")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for the three input snapshots and both physics reports")
    args = parser.parse_args()

    names = ("reach_two_grippers.json", "opening_plan.json", "point_support_plan.json")
    files = {name: (args.plan_dir / name).read_bytes() for name in names}
    reach = json.loads(files["reach_two_grippers.json"])
    support = json.loads(files["point_support_plan.json"])
    if not reach.get("network_inference_executed"):
        parser.error("The two gripper plan must contain learned S2 contacts")
    if not support["summary"]["passed"]:
        parser.error("The underside tip must pass the sampled geometry checks before replay")
    if support["source_two_gripper_plan_sha256"] != hashlib.sha256(files["opening_plan.json"]).hexdigest():
        parser.error("The underside tip and opening plans come from different trajectories")

    import s2_opening_physics as grippers
    import s2_opening_point_support_physics as tip

    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"The output path already exists. Choose a new directory: {args.output_dir}")
    for name, snapshot in files.items():
        (args.output_dir / name).write_bytes(snapshot)
    grippers.main(args.output_dir)
    tip.main(args.output_dir)


if __name__ == "__main__":
    main()
