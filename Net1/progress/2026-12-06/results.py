"""Summarize both frozen-Net2 evaluations from the adjacent public case tables."""

import csv
from collections import Counter
from pathlib import Path


def compare(rows, left, right):
    states = Counter((row[f"{left}_verdict"], row[f"{right}_verdict"]) for row in rows)
    passed = Counter()
    for (before, after), count in states.items():
        passed[before == "pass", after == "pass"] += count

    print(f"  {left} vs {right}")
    print(f"    both pass / left only / right only / both fail: "
          f"{passed[True, True]} / {passed[True, False]} / "
          f"{passed[False, True]} / {passed[False, False]}")
    print(f"    at least one recorded proposal passes: {sum(passed.values()) - passed[False, False]}")
    for field in ("partition", "combo", "verdict"):
        changed = sum(row[f"{left}_{field}"] != row[f"{right}_{field}"] for row in rows)
        print(f"    {field} unchanged / changed: {len(rows) - changed} / {changed}")
    for outcome in ("fail_settle", "fail", "unstable"):
        if states[outcome, "pass"] or states["pass", outcome]:
            print(f"    {outcome} to pass / pass to {outcome}: "
                  f"{states[outcome, 'pass']} / {states['pass', outcome]}")


def summarize(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != len({r["gid"] for r in rows}):
        raise ValueError(f"Expected one row per grasp in {path}")
    print(f"{path.stem}: {len(rows)} grasps, {len({r['object'] for r in rows})} objects")
    for arm in ("baseline", "shared", "normal_off", "normal_on"):
        stages = Counter(row[f"{arm}_verdict"] for row in rows)
        print(f"  {arm} " + ", ".join(f"{label}={n}" for label, n in sorted(stages.items())))
    compare(rows, "shared", "normal_on")
    compare(rows, "normal_off", "normal_on")


if __name__ == "__main__":
    for split in ("pilot", "holdout"):
        summarize(Path(__file__).with_name(f"{split}.csv"))
