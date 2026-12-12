"""Generate profile-specific, physics-labelled S2 training examples from training scenes."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import heapq
import json
from pathlib import Path
import os

import numpy as np

from refine import RefinementSettings, refine_proposal
from run import profiles


@dataclass(frozen=True)
class TeacherBudget:
    partitions: int = 8
    sites_per_group: int = 4
    tuples_per_partition: int = 12

    def __post_init__(self):
        if min(self.partitions, self.sites_per_group, self.tuples_per_partition) < 1:
            raise ValueError("Search budgets must be positive")


def _site_candidates(scene, frame, group, count):
    units = [frame["units"][i] for i in group]
    link = units[0]["link"]
    if any(u["link"] != link for u in units):
        raise ValueError("Expected one link per teacher group")
    geo = scene["links"][link]
    points = np.asarray(geo["points_m"])
    normals = np.asarray(geo["normals"])
    span = float(np.linalg.norm(np.ptp(points, axis=0)))
    # Score in metres. Equal weight per anatomical unit prevents many contacts
    # from one finger from drowning out another represented unit.
    nearest = []
    for u in units:
        touch = np.asarray(u["points_m"])
        directions = np.asarray(u["normals"])
        dist = np.linalg.norm(points[:, None] - touch[None], axis=2)
        disagreement = 1. - np.clip(normals @ directions.T, -1., 1.)
        nearest.append((dist + 0.03 * span * disagreement).min(axis=1))
    costs = np.asarray(nearest).mean(axis=0)
    order = np.argsort(costs, kind="stable")
    # Prefer several distinct local surface sites over repeated samples of the
    # same feature. The demonstration term ranks sites; no observation mask.
    chosen = []
    for gap in (0.02 * span, 0.):
        for i in order:
            i = int(i)
            if i in chosen or any(np.linalg.norm(points[i] - points[j]) < gap for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) == count:
                break
        if len(chosen) == count:
            break
    return sorted(((float(costs[i]), i) for i in chosen), key=lambda pair: pair)


def _tuples(sites, budget):
    """Yield the lowest-cost tuples without materializing a Cartesian product."""
    start = (0,) * len(sites)
    queue = [(sum(s[0][0] for s in sites), start)]
    seen = {start}
    for _ in range(budget):
        if not queue:
            break
        _, indices = heapq.heappop(queue)
        yield [s[i][1] for i, s in zip(indices, sites)]
        for dim, s in enumerate(sites):
            if indices[dim] + 1 < len(s):
                nb = list(indices)
                nb[dim] += 1
                nb = tuple(nb)
                if nb not in seen:
                    seen.add(nb)
                    heapq.heappush(queue, (sum(s[j][0] for j, s in zip(nb, sites)), nb))


def teach_profile(scene, frame, profile, budget=None):
    """Score discrete CAD tuples. Returned margins and indices describe the same geometry."""
    from grouping import partition_candidates
    from contact_transfer.optimization import SolverUnavailableError

    budget = budget or TeacherBudget()
    settings = RefinementSettings(position_radius_m=0., normal_radius_deg=0., options_per_anchor=1)
    links = tuple(u["link"] for u in frame["units"])
    groups_to_score = partition_candidates(links, len(profile), budget.partitions)
    alternatives = []
    audit = {"partitions": len(groups_to_score), "tuples": 0, "unique_configurations": 0, "solver_calls": 0,
             "counts": Counter(), "best_margin": None, "solver_errors": {}, "partition_assessments": []}

    @lru_cache(maxsize=None)
    def group_sites(group):
        return _site_candidates(scene, frame, group, budget.sites_per_group)

    # The static force solve depends on tool/link/geometry, independent of the
    # partition that nominated that physical configuration.
    @lru_cache(maxsize=None)
    def assess(key):
        audit["unique_configurations"] += 1
        anchors = [{"link": link, "kind": "G" if cap["type"] == "gripper" else "P", "point_index": i}
                   for (link, i), cap in zip(key, profile)]
        try:
            result = refine_proposal(scene, frame, {"anchors": anchors, "profile": profile}, settings=settings)
        except SolverUnavailableError:
            raise
        except RuntimeError as err:
            # A solver failure is unknown, never labelled as an infeasible GT.
            detail = str(err)
            audit["solver_errors"][detail] = 1 + audit["solver_errors"].get(detail, 0)
            return "solver_error", None
        audit["solver_calls"] += result["tested_geometries"]
        if result["nominal_feasible"] and result["rho"] is not None:
            status = "required_margin_reached" if result["feasible"] else "nominal_below_required_margin"
            return status, float(result["rho"])
        if result["nominal_feasible"] is False:
            return "nominal_infeasible", None
        return result["status"], None

    definite_rejections = {"nominal_infeasible", "coincident_anchors", "no_admissible_grasp_patch"}
    for groups in groups_to_score:
        sites = [group_sites(g) for g in groups]
        group_ids = [list(g) for g in groups]
        outcomes = Counter()
        has_feasible = False
        for point_ids in _tuples(sites, budget.tuples_per_partition):
            audit["tuples"] += 1
            key = tuple((links[g[0]], i) for g, i in zip(groups, point_ids))
            if len(key) != len(set(key)):
                outcomes["coincident_anchors"] += 1
                continue
            status, margin = assess(key)
            outcomes[status] += 1
            if margin is None:
                continue
            has_feasible = True
            alternatives.append({"groups": group_ids, "point_indices": point_ids, "margin": margin,
                                 "feasible": True, "passes_required_margin": status == "required_margin_reached"})
            if audit["best_margin"] is None or margin > audit["best_margin"]:
                audit["best_margin"] = margin
        if has_feasible:
            quality = "feasible"
        elif outcomes and set(outcomes) <= definite_rejections:
            quality = "all_tested_rejected"
        else:
            quality = "unknown"
        audit["counts"].update(outcomes)
        audit["partition_assessments"].append({"groups": group_ids, "status": quality})
    return alternatives, audit


def _write_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def generate(scene_paths, output, phases, budget):
    from run import REVISION

    scene_paths = [p.resolve(strict=True) for p in scene_paths]
    if len(set(scene_paths)) != len(scene_paths):
        raise ValueError("Repeated training scene path")
    output.mkdir(parents=True, exist_ok=False)
    summary = {"source": "offline finite demonstration-derived CAD tuple search", "split": "user-supplied training episodes",
               "reference_commit": REVISION, "budget": asdict(budget), "rows": 0, "alternatives": 0, "counts": Counter(),
               "settings": asdict(RefinementSettings(position_radius_m=0., normal_radius_deg=0., options_per_anchor=1)),
               "quality": "7D quasi-static source-scale contact margin. All nominally feasible tuples retained, including zero margin.",
               "scope": "S2 base/lid free hinge, closed CAD, homogeneous link density. Robot IK, torque and motion are downstream.",
               "scenes": [], "status": "running"}
    summary_path = output / "summary.json"

    def save_summary():
        temporary = output / "summary.pending"
        temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(summary_path)

    save_summary()
    try:
        with (output / "labels.pending").open("x") as labels, (output / "audit.jsonl").open("x") as audits:
            for path in scene_paths:
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                if any(item["sha256"] == digest for item in summary["scenes"]):
                    raise ValueError(f"Identical training scene supplied twice: {path}")
                scene = json.loads(path.read_text())
                frames = scene["keyframes"]
                available = [f["name"] for f in frames]
                if len(available) != len(set(available)):
                    raise ValueError(f"Ambiguous phase names in {path}")
                if phases and set(phases) - set(available):
                    raise ValueError(f"Unknown requested phases in {path}: {sorted(set(phases) - set(available))}")
                scene_name = os.path.relpath(path, output)
                summary["scenes"].append({"path": scene_name, "episode": scene.get("episode"), "sha256": digest})
                for frame in frames:
                    if phases and frame["name"] not in phases:
                        continue
                    for profile in profiles(range(1, 4)):
                        alternatives, audit = teach_profile(scene, frame, profile, budget)
                        key = {"scene": scene_name, "scene_sha256": digest, "phase": frame["name"], "profile": profile}
                        _write_line(audits, {**key, **audit, "nominally_feasible_tuples": len(alternatives)})
                        summary["counts"].update(audit["counts"])
                        if alternatives:
                            _write_line(labels, {**key, "partition_assessments": audit["partition_assessments"],
                                                 "alternatives": alternatives})
                            summary["rows"] += 1
                            summary["alternatives"] += len(alternatives)
                    labels.flush()
                    audits.flush()
                    save_summary()
        (output / "labels.pending").replace(output / "labels.jsonl")
        summary["status"] = "complete" if summary["rows"] else "no_feasible_training_rows"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        save_summary()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", type=Path, help="Separate training episodes exported in scene.json format.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for labels.jsonl, audit.jsonl and summary.json")
    parser.add_argument("--phase", nargs="+", help="Include these recorded keyframes in each training scene.")
    parser.add_argument("--partitions", type=int, default=8, help="Maximum link-consistent partitions per capability profile")
    parser.add_argument("--sites-per-group", type=int, default=4, help="Demonstration-derived CAD sites per anatomical group")
    parser.add_argument("--tuples-per-partition", type=int, default=12)
    args = parser.parse_args()
    budget = TeacherBudget(args.partitions, args.sites_per_group, args.tuples_per_partition)
    summary = generate(args.scenes, args.output.resolve(), args.phase, budget)
    print(f"{summary['status']}: {summary['rows']} profile/phase rows, {summary['alternatives']} nominally feasible tuples")
    if not summary["rows"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
