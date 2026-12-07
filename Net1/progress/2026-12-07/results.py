"""Recount first-attempt outcomes from pilot.csv and holdout.csv. Uses only the standard library."""

import csv
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = (
    "original_net1", "shared_net1", "local_normal_net1",
    "pair_lp_min", "pair_force_ranker", "pair_force_probability",
    "one_tip", "guard_min", "guard_axes", "pair_move", "spread_move",
)
VERDICTS = {"pass", "fail_settle", "fail", "unstable"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_case(row):
    # Evaluate the two guards using only capacities available before simulation.
    start, edited = "pair_force_probability", "one_tip"
    before, after = (json.loads(row[key]) for key in ("original_alpha14", "one_tip_alpha14"))
    if len(before) != 14 or len(after) != 14:
        raise ValueError(f"Missing directional capacities for {row['gid']}")
    conditions = {"guard_min": min(after) >= min(before),
                  "guard_axes": all(a >= b for a, b in zip(after[:6], before[:6]))}
    for guard, allow in conditions.items():
        choice = edited if allow else start
        if any(row[f"{guard}_{field}"] != row[f"{choice}_{field}"] for field in ("combo", "verdict")):
            raise ValueError(f"Guard choice or outcome mismatch for {row['gid']} in {guard}")
    # With a shared seed and load, identical ordered triples must have the same physical outcome.
    outcomes = {}
    for method in METHODS:
        combo = tuple(json.loads(row[f"{method}_combo"]))
        verdict = row[f"{method}_verdict"]
        if len(combo) != 3 or verdict not in VERDICTS or outcomes.setdefault(combo, verdict) != verdict:
            raise ValueError(f"Inconsistent contact trial for {row['gid']} in {method}")


def summarize(split, rows):
    expected = {"pilot": 84, "holdout": 156}[split]
    if (len(rows) != expected or len({r["gid"] for r in rows}) != expected
            or [int(r["seed"]) for r in rows] != list(range(expected))):
        raise ValueError(f"Different {split} cohort or seed order")
    for row in rows:
        check_case(row)
    output = []
    for method in METHODS:
        stages = Counter(row[f"{method}_verdict"] for row in rows)
        gained = sum(row[f"{method}_verdict"] == "pass" and row["original_net1_verdict"] != "pass" for row in rows)
        lost = sum(row[f"{method}_verdict"] != "pass" and row["original_net1_verdict"] == "pass" for row in rows)
        output.append({
            "split": split, "method": method, "grasps": expected, "objects": len({r["object"] for r in rows}),
            "passes": stages["pass"], "success_pct": f"{100 * stages['pass'] / expected:.2f}",
            "gained_vs_original": gained, "lost_vs_original": lost, "net_vs_original": gained - lost,
            "delta_pp_vs_original": f"{100 * (gained - lost) / expected:.2f}",
            "settle_failures": stages["fail_settle"], "force_failures": stages["fail"], "unstable": stages["unstable"],
        })
    return output


if __name__ == "__main__":
    result = []
    objects = set()
    for split in ("pilot", "holdout"):
        rows = read_csv(HERE / f"{split}.csv")
        split_objects = {r["object"] for r in rows}
        if objects & split_objects:
            raise ValueError("Pilot and holdout have objects in common")
        objects.update(split_objects)
        result.extend(summarize(split, rows))
    expected = read_csv(HERE / "summary.csv")
    if [{k: str(v) for k, v in row.items()} for row in result] != expected:
        raise ValueError("Recomputed totals differ from summary.csv")
    for row in result:
        print(f"{row['split']:7} {row['method']:23} {row['passes']:3}/{row['grasps']}  "
              f"gained {row['gained_vs_original']:2}  lost {row['lost_vs_original']:2}  "
              f"net {row['net_vs_original']:+d}")
