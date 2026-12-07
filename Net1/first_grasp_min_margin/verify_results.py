"""Recount the original and minimum-margin first attempts in results.csv."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
VERDICTS = {"pass", "fail", "fail_settle", "unstable"}
# Digest of the ordered (grasp, object, seed, load directions, levels) tuples
# from the original paired benchmark, before selecting either method's columns.
COHORT_DIGEST = {
    "pilot": "178d3c7e2d5adc5e2890b76eb4b35c2697c803669e866dc0d108ecbcec94fc31",
    "holdout": "6dde1ebb066e83a6fe19cf1733075efaadaa0f557f46be6efa789e052f06b125",
}


def recount(rows, split):
    conditions = []
    transitions = Counter()
    for seed, row in enumerate(rows):
        if int(row["seed"]) != seed:
            raise ValueError(f"Unexpected seed at {row['gid']}")
        conditions.append((row["gid"], row["object"], seed,
                           json.loads(row["dirs"]), json.loads(row["levels"])))
        before, after = row["original_net1_verdict"], row["guard_min_verdict"]
        original, selected = (json.loads(row[k]) for k in ("original_net1_combo", "guard_min_combo"))
        if (before not in VERDICTS or after not in VERDICTS
                or any(len(combo) != 3 or any(type(i) is not int or i < 0 for i in combo)
                       for combo in (original, selected))
                or (original == selected and before != after)):
            raise ValueError(f"Inconsistent paired trial at {row['gid']}")
        transitions[before == "pass", after == "pass"] += 1

    payload = json.dumps(conditions, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(payload.encode()).hexdigest() != COHORT_DIGEST[split]:
        raise ValueError(f"{split}: the grasps, objects, seeds or external loads changed")
    both = transitions[True, True]
    gained, lost = transitions[False, True], transitions[True, False]
    return both + lost, both + gained, gained, lost


def main():
    with (HERE / "results.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if {r["split"] for r in records} != set(COHORT_DIGEST):
        raise ValueError("Expected pilot and holdout trials")
    expected = {"pilot": (35, 43, 10, 2), "holdout": (70, 84, 20, 6)}
    for split, published in expected.items():
        rows = [r for r in records if r["split"] == split]
        original, selected, gained, lost = recount(rows, split)
        if (original, selected, gained, lost) != published:
            raise ValueError(f"{split}: recount differs from the reported paired results")
        print(f"{split}: {original}/{len(rows)} -> {selected}/{len(rows)}, "
              f"gained {gained}, lost {lost}, net {gained - lost:+d}")


if __name__ == "__main__":
    main()
