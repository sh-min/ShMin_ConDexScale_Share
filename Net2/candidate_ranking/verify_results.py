"""Recount the archived 156 paired grasp tests using Python's standard library."""

import csv
from pathlib import Path


def main():
    with Path(__file__).with_name("holdout.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["grasp_id"] for row in rows}
    if len(ids) != len(rows) or any(not row["grasp_id"] for row in rows):
        raise ValueError("Expected unique grasp IDs")

    def passes(key):
        verdicts = [row[key] for row in rows]
        if set(verdicts) - {"pass", "fail", "fail_settle", "unstable"}:
            raise ValueError(f"Unknown verdict in {key}")
        return [verdict == "pass" for verdict in verdicts]

    before = passes("original_top1")
    after = passes("reranked_top1_fixed_load")
    pairs = list(zip(before, after))
    print(f"Grasps: {len(rows)}; objects: {len(set(r['object_id'] for r in rows))}")
    print(f"Same loads, first try: {sum(before)} -> {sum(after)}")
    print(f"  Gained: {pairs.count((False, True))}; lost: {pairs.count((True, False))}")
    print(f"  Both passed: {pairs.count((True, True))}; both failed: {pairs.count((False, False))}")
    print(f"Candidate-specific loads, first try: {sum(before)} -> {sum(passes('reranked_top1_native_load'))}")
    for field in ("pass_within6", "attempts"):
        old, new = (sum(int(r[f"{arm}_{field}"]) for r in rows) for arm in ("original", "reranked"))
        print(f"Candidate-specific loads, {field}: {old} -> {new}")


if __name__ == "__main__":
    main()
