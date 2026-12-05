"""Export the matched Net1 arms or summarize the bundled case-level results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def export_report(source, destination):
    report = json.loads(source.read_text(encoding="utf-8"))
    arms = {"baseline": "baseline", "shared": "new_net1_original_net2"}
    expected = {"baseline": "baseline", "shared": "joint"}
    for label, record in arms.items():
        if report["arms"][record] != {"partition_from": expected[label], "decoder_from": "baseline"}:
            raise ValueError(f"{record} does not use the expected Net1 and frozen original Net2")
    records = []
    for src in report["grasps"]:
        row = {k: src[k] for k in ("gid", "object", "seed", "eligible_count", "dirs", "levels")}
        for label, record in arms.items():
            result = src[record]
            if (result["verdict"] == "pass") != result["physical_pass"]:
                raise ValueError(f"Inconsistent verdict for {src['gid']}")
            for key in ("partition", "blocks", "combo", "verdict"):
                row[f"{label}_{key}"] = result[key]
        records.append({k: json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v
                        for k, v in row.items()})
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len({r["gid"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate cases in {path}")
    transitions = Counter((r["baseline_verdict"], r["shared_verdict"]) for r in rows)
    print(f"{path.name}: {len(rows)} grasps, {len({r['object'] for r in rows})} objects")
    for verdict in ("pass", "fail_settle", "fail", "unstable"):
        old = sum(n for (a, b), n in transitions.items() if a == verdict)
        new = sum(n for (a, b), n in transitions.items() if b == verdict)
        if old or new:
            print(f"  {verdict}: {old} -> {new}")
    gained = sum(n for (a, b), n in transitions.items() if a != 'pass' and b == 'pass')
    lost = sum(n for (a, b), n in transitions.items() if a == 'pass' and b != 'pass')
    print(f"  gained: {gained}, lost: {lost}, net: {gained-lost:+d}")
    for key in ("partition", "combo"):
        changed = sum(r[f"baseline_{key}"] != r[f"shared_{key}"] for r in rows)
        print(f"  changed {key}: {changed}")
    for (a, b), n in sorted(transitions.items()):
        print(f"    {a} -> {b}: {n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="REPORT", help="Original full-evaluation JSON")
    parser.add_argument("--output", type=Path, metavar="CSV", help="CSV path for --export")
    args = parser.parse_args()
    if bool(args.export) != bool(args.output):
        parser.error("Pass both --export and --output together")
    if args.export:
        export_report(args.export, args.output)
    else:
        for split in ("pilot", "holdout"):
            summarize(Path(__file__).with_name(f"{split}.csv"))
