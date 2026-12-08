"""Recount the first-attempt comparisons in paired_results.csv with Python 3."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ARMS = ("original_greedy", "contact_greedy", "original_lp", "contact_lp",
        "original_ranked", "contact_ranked")
VERDICTS = {"pass", "fail_settle", "fail", "unstable"}
# Fingerprints of the original ordered (grasp, object, seed, directions, levels)
# benchmark, also used in the December 7 first-grasp report.
COHORT_DIGEST = {
    "pilot": "178d3c7e2d5adc5e2890b76eb4b35c2697c803669e866dc0d108ecbcec94fc31",
    "holdout": "6dde1ebb066e83a6fe19cf1733075efaadaa0f557f46be6efa789e052f06b125",
}
EXPECTED_PASSES = {"pilot": (35, 35, 56, 55, 59, 61), "holdout": (70, 73, 107, 107, 117, 118)}
# Each pair lists newly successful grasps and lost successes against original greedy.
EXPECTED_VS_BASELINE = {
    "pilot": {"original_ranked": (26, 2), "contact_ranked": (27, 1)},
    "holdout": {"original_ranked": (51, 4), "contact_ranked": (52, 4)},
}


def recount(split, rows):
    conditions = []
    totals = Counter()
    outcomes = Counter()
    vs_baseline = {arm: Counter() for arm in EXPECTED_VS_BASELINE[split]}
    different_partitions = different_contacts = 0
    for seed, row in enumerate(rows):
        if seed != int(row["seed"]):
            raise ValueError(f"Unexpected seed order at {row['gid']}")
        conditions.append((row["gid"], row["object"], seed, json.loads(row["dirs"]),
                           json.loads(row["levels"])))
        known = {}
        for arm in ARMS:
            combo = tuple(json.loads(row[arm + "_combo"]))
            verdict = row[arm + "_verdict"]
            if (len(combo) != 3 or any(type(i) is not int or not 0 <= i < 2048 for i in combo)
                    or verdict not in VERDICTS or known.setdefault(combo, verdict) != verdict):
                raise ValueError(f"Inconsistent ordered contacts or verdict in {row['gid']}: {arm}")
            totals[arm] += verdict == "pass"
        original, contact = (row[name + "_ranked_verdict"] == "pass" for name in ("original", "contact"))
        outcomes[original, contact] += 1
        baseline_pass = row["original_greedy_verdict"] == "pass"
        for arm, transitions in vs_baseline.items():
            transitions[baseline_pass, row[arm + "_verdict"] == "pass"] += 1
        different_partitions += row["original_ranked_partition"] != row["contact_ranked_partition"]
        different_contacts += json.loads(row["original_ranked_combo"]) != json.loads(row["contact_ranked_combo"])

    payload = json.dumps(conditions, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(payload.encode()).hexdigest() != COHORT_DIGEST[split]:
        raise ValueError(f"{split}: cohort, seed, or loads differ from the original benchmark")
    if tuple(totals[arm] for arm in ARMS) != EXPECTED_PASSES[split]:
        raise ValueError(f"{split}: counts differ from the published results")
    print(f"{split}: {len(rows)} grasps")
    for arm in ARMS:
        print(f"  {arm}: {totals[arm]}")
    for arm, transitions in vs_baseline.items():
        gained, lost = transitions[False, True], transitions[True, False]
        net = gained - lost
        if ((gained, lost) != EXPECTED_VS_BASELINE[split][arm]
                or net != totals[arm] - totals["original_greedy"]):
            raise ValueError(f"{split}: paired counts differ for {arm} versus original greedy")
        print(f"  original_greedy -> {arm}: {totals['original_greedy']}/{len(rows)} -> "
              f"{totals[arm]}/{len(rows)}, gained {gained}, lost {lost}, "
              f"net {net:+d} ({100 * net / len(rows):+.2f} percentage points)")
    print(f"  Ranked first attempts: both pass {outcomes[True, True]}, "
          f"original only {outcomes[True, False]}, contact only {outcomes[False, True]}, "
          f"neither {outcomes[False, False]}")
    print(f"  Selected partition changed {different_partitions}, contact triple changed {different_contacts}")


if __name__ == "__main__":
    with Path(__file__).with_name("paired_results.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if {row["split"] for row in records} != set(COHORT_DIGEST):
        raise ValueError("Expected pilot and holdout results")
    for split in COHORT_DIGEST:
        recount(split, [row for row in records if row["split"] == split])
