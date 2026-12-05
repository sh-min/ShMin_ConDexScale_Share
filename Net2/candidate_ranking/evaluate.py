"""Evaluate Net2 candidate order with the original ConDexScale MuJoCo gate."""
import argparse
import hashlib
import json
import os
import pickle
from multiprocessing import get_context
from pathlib import Path

import numpy as np

SPLIT_SALT = "ShMin-Net2-force-v1:"
VERDICTS = {"pass", "fail", "fail_settle", "unstable"}


def split_for(oid):
    digest = hashlib.sha256((SPLIT_SALT + oid).encode()).digest()
    return "pilot" if int.from_bytes(digest[:8], "big") % 3 == 0 else "holdout"


def candidate_key(candidate):
    # Surface point order matters to the derived directions, as do the gate levels.
    combo = tuple(int(i) for i in candidate["combo"])
    alpha = np.array(candidate["alpha14"], dtype=np.float32, copy=True)
    if len(combo) != 3 or alpha.shape != (14,) or not np.isfinite(alpha).all():
        raise ValueError("Expected three contact indices and fourteen finite alpha levels")
    alpha[alpha == 0] = 0.0  # -0 and +0 are equal float32 gate inputs
    return combo, alpha.tobytes()


def describe(candidate, gt, verdict, source, seed=None):
    from contraction_gt.gate_runner import GAMMA, LEVEL_FLOOR

    if verdict not in VERDICTS:
        raise ValueError(f"MuJoCo returned {verdict!r}")
    alpha = np.asarray(candidate["alpha14"], dtype=np.float32)
    row = {
        "combo": [int(i) for i in candidate["combo"]], "part": int(candidate["part"]),
        "alpha14": alpha.tolist(), "min_alpha": float(candidate["min_alpha"]),
        "weakest_test_level": max(float(alpha.min()) * GAMMA, LEVEL_FLOOR),
        "verdict": verdict, "official": bool(verdict == "pass" and candidate["min_alpha"] >= 0.8 * gt),
        "source": source, "simulation_index": seed,
    }
    if "force_score" in candidate:
        row["force_score"] = float(candidate["force_score"])
    return row


def make_job(idx, m, samples, c, asset_root):
    from scratchpad.net2_viz_mine import build_sim_job

    job = build_sim_job(idx, *m["ds_oid"], m["ts"], m["r_obj"], samples,
                        np.asarray(c["combo"], dtype=int),
                        np.asarray(c["alpha14"], dtype=np.float32).astype(np.float64),
                        m["mu_tor"])
    dataset, object_id = m["ds_oid"]
    job["coacd"] = str(asset_root / dataset / "processed_data" / object_id / "urdf" / "meshes")
    if not any(Path(job["coacd"]).glob("*.obj")):
        raise FileNotFoundError(job["coacd"])
    return job


def prepare(records, split, ranker, asset_root, baseline_only, paired_load):
    from contraction_gt.surface import SurfaceSamples
    if not baseline_only:
        from ranker.stage2_force_selection import select_force_candidates

    rows, jobs, pending, load_trials = [], [], {}, {}
    for m in records:
        ds, oid = m["ds_oid"]
        group = split_for(oid)
        if split != "all" and split != group:
            continue
        gt = float(m["gt_best_pass"])
        if gt <= 0:
            raise ValueError(f"No passing ground truth for {m['gid']}")
        base = m["cands"]
        archived = {}
        before = []
        for c in base:
            key = candidate_key(c)
            if key in archived and archived[key] != c["verdict"]:
                raise ValueError(f"Conflicting archived verdicts for {m['gid']}")
            archived[key] = c["verdict"]
            row = describe(c, gt, c["verdict"], "archive")
            if row["official"] != bool(c["success"]):
                raise ValueError(f"Archived success flag disagrees for {m['gid']}")
            before.append(row)
        if baseline_only:
            proposals = base
        else:
            candidates = [{k: c[k] for k in ("part", "combo", "alpha14", "min_alpha")} for c in base]
            parts = [{k: v for k, v in p.items() if k not in ("gt_anchor", "rec_verdict", "rec_alpha")}
                     for p in m["parts"]]
            proposals = select_force_candidates(candidates, parts, m["pts"], m["nrm"],
                                               m["com"], m["r_obj"], ranker)
        if len(proposals) != len(base) or not 1 <= len(base) <= 6:
            raise ValueError(f"Unexpected candidate budget for {m['gid']}")
        after = [None] * len(proposals)
        samples = SurfaceSamples(points=m["pts"].astype(np.float64), normals=m["nrm"].astype(np.float64),
                                 r_obj=m["r_obj"], com=m["com"])
        seen_new = {}
        for i, c in enumerate(proposals):
            key = candidate_key(c)
            if key in archived:
                after[i] = describe(c, gt, archived[key], "archive")
                continue
            if key not in seen_new:
                idx = len(jobs)
                jobs.append(make_job(idx, m, samples, c, asset_root))
                seen_new[key] = idx
                pending[idx] = []
            pending[seen_new[key]].append((after, i, c, gt))
        row = {"gid": m["gid"], "dataset": ds, "oid": oid, "split": group,
               "gt_best_pass": gt, "baseline": before, "patched": after}
        if paired_load:
            if candidate_key(proposals[0]) == candidate_key(base[0]):
                row["paired_load_top1"] = {"source": "identical_top1", "verdict": before[0]["verdict"]}
            else:
                idx = len(jobs)
                original = make_job(idx, m, samples, base[0], asset_root)
                trial = make_job(idx, m, samples, proposals[0], asset_root)
                trial["dirs"] = original["dirs"].copy()
                trial["levels"] = original["levels"].copy()
                jobs.append(trial)
                row["paired_load_top1"] = {
                    "source": "mujoco", "simulation_index": idx,
                    "dirs": trial["dirs"].tolist(), "levels": trial["levels"][:, 0].tolist(),
                }
                load_trials[idx] = row["paired_load_top1"]
        rows.append(row)
    if not rows or len({r["gid"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty, unique evaluation grasps")
    return rows, jobs, pending, load_trials


def run_jobs(jobs, pending, load_trials, workers):
    from contraction_gt.gate_runner import _worker

    if jobs:
        with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            for idx, verdict, unstable in pool.imap_unordered(_worker, jobs, chunksize=1):
                if verdict not in VERDICTS:
                    raise RuntimeError(f"MuJoCo trial {idx}: {verdict}")
                if idx in load_trials:
                    load_trials[idx].update(verdict=verdict, unstable_trials=int(unstable))
                    continue
                for dest, i, c, gt in pending[idx]:
                    dest[i] = describe(c, gt, verdict, "mujoco", seed=idx)
                    dest[i]["unstable_trials"] = int(unstable)


def paired_counts(matched):
    return {"baseline": sum(a for a, b in matched), "patched": sum(b for a, b in matched),
            "gained": matched.count((False, True)), "lost": matched.count((True, False))}


def summarize(rows):
    methods = ("baseline", "patched")
    result = {"grasps": len(rows), "objects": len({r["oid"] for r in rows}),
              "candidates": {k: sum(len(r[k]) for r in rows) for k in methods}}
    result["physical_trial_counts"] = {}
    for method in methods:
        passing = 0
        attempts_until_first_pass = 0
        for row in rows:
            verdicts = [c["verdict"] for c in row[method]]
            passing += verdicts.count("pass")
            attempts_until_first_pass += verdicts.index("pass") + 1 if "pass" in verdicts else len(verdicts)
        result["physical_trial_counts"][method] = {
            "passing": passing, "all_attempts": result["candidates"][method],
            "attempts_until_first_pass_or_exhaustion": attempts_until_first_pass,
        }
    for metric in ("physical", "official"):
        for budget in (1, 6):
            matched = []
            for r in rows:
                matched.append(tuple(any((c["verdict"] == "pass" if metric == "physical" else c["official"])
                                         for c in r[k][:budget]) for k in methods))
            result[f"{metric}@{budget}"] = paired_counts(matched)
    if "paired_load_top1" in rows[0]:
        result["paired_load_physical@1"] = paired_counts([
            (r["baseline"][0]["verdict"] == "pass", r["paired_load_top1"]["verdict"] == "pass")
            for r in rows])
    first = {}
    for name in ("min_alpha", "weakest_test_level"):
        before, after = (np.array([r[k][0][name] for r in rows]) for k in methods)
        positive = before > 0
        first[name] = {"baseline_mean": float(before.mean()), "patched_mean": float(after.mean()),
                       "median_patched_over_baseline": float(np.median(after[positive] / before[positive]))
                       if np.any(positive) else None, "ratio_count": int(positive.sum()),
                       "decreased": int((after < before).sum()), "increased": int((after > before).sum())}
    gt = np.array([r["gt_best_pass"] for r in rows])
    first["median_min_alpha_over_gt"] = {k: float(np.median(np.array([r[k][0]["min_alpha"] for r in rows]) / gt))
                                        for k in methods}
    result["first_attempt"] = first
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Trusted original 240-grasp benchmark archive")
    parser.add_argument("--asset-root", type=Path, required=True, help="Object mesh root under dexonomy/assets/object")
    parser.add_argument("--ranker", type=Path)
    parser.add_argument("--baseline-only", action="store_true", help="Validate the archived baseline alone")
    parser.add_argument("--split", choices=("pilot", "holdout", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--paired-load", action="store_true",
                        help="Also test the new first attempt against the baseline's exact wrench schedule")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or (args.baseline_only and args.ranker):
        parser.error("Use a positive worker count. --baseline-only and --ranker are mutually exclusive.")
    asset_root = args.asset_root.resolve()
    ranker = None
    ranker_sha256 = None
    if args.ranker:
        from ranker.stage2_force_ranker import ForceRanker
        ranker_sha256 = hashlib.sha256(args.ranker.read_bytes()).hexdigest()
        ranker = ForceRanker.load(args.ranker)
    with args.archive.open("rb") as f:
        rows, jobs, pending, load_trials = prepare(pickle.load(f), args.split, ranker, asset_root,
                                                   args.baseline_only, args.paired_load)
    print(f"{len(rows)} grasps, {len(jobs)} new MuJoCo trials", flush=True)
    run_jobs(jobs, pending, load_trials, args.workers)
    summary = summarize(rows)
    report = {"split": args.split, "split_salt": SPLIT_SALT, "archive": str(args.archive),
              "asset_root": str(asset_root), "ranker": str(args.ranker) if args.ranker else None,
              "ranker_sha256": ranker_sha256,
              "baseline_only": args.baseline_only, "new_trials": len(pending), "paired_load_trials": len(load_trials),
              "summary": summary, "grasps": rows}
    if args.split == "all":
        report["per_split"] = {}
        for group in ("pilot", "holdout"):
            subset = [r for r in rows if r["split"] == group]
            if subset:
                report["per_split"][group] = summarize(subset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
