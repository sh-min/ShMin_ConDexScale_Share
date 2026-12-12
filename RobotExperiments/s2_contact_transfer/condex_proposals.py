"""Use the frozen Dexonomy models' original S2 surface indices for robot allocation."""

import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np


LEARNING = Path(__file__).resolve().parents[1] / "baseline/learning"
PART_HAND = {"base": "right", "lid": "left"}
OPENING_PHASES = ("open_start", "opening", "opening_late", "open_done", "hold_final")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_condex(report_path, episode, source_scene, *, shared_contact=False):
    """Verify a fresh predict.py report, then install its source material-point grid.

    The generic scene sampler distributes 2048 points across the complete object.
    The original checkpoints consume 2048 *per link*. Reuse those exact surfaces
    before calling target_scene so scaled targets keep the same material indices.
    """
    report = json.loads(Path(report_path).read_text())
    episode = Path(episode)
    if report.get("network_inference_executed") is not True or report.get("seed") != 17:
        raise ValueError("Expected a single-seed frozen ConDex inference report")
    net1_class = "Stage2CondNet" if shared_contact else "Stage1Net"
    for key, model in (("net1", net1_class), ("net2", "Stage2CondNet")):
        if report[key]["class"] != model or report[key]["state_loaded_strictly"] is not True:
            raise ValueError(f"Expected {model} weights loaded strictly for {key}")
    if shared_contact and report["net1"].get("used_for") != "partition_scores_from_observations":
        raise ValueError("Expected the shared-contact scorer for Net1")
    contacts_digest = _digest(episode / "S2_success.contacts.jsonl.gz")
    native = {}
    for part, hand in PART_HAND.items():
        result = report["parts"][part]
        packaged = json.loads((LEARNING / "data" / f"{part}_observation.json").read_text())
        source = packaged["source"]
        geo = source_scene["links"][part]
        if (not result["net1_forward_executed"] or not result["net2_forward_executed"]
                or result["hand"] != hand or result["part"] != part or result["source"] != source
                or report["dataset"] != source["dataset"] or result["part_pose_vr"] != packaged["part_pose_vr"]
                or geo["component_scale"] != source["component_scale"]
                or abs(source_scene["registration_reference"]["st"] - source["open_start_st_s"]) > 1e-6):
            raise ValueError(f"{part}: model observation does not match the recorded S2 opening")
        if (contacts_digest != source["contacts_sha256"]
                or _digest(episode / geo["mesh"]) != source["mesh_sha256"]):
            raise ValueError(f"{part}: recorded contact or mesh file differs from the model input")
        with np.load(LEARNING / "data" / f"{part}_surface.npz", allow_pickle=False) as mesh:
            xyz, normal = mesh["points"], -mesh["normals_inward"]
        if xyz.shape != (result["n_surface_points"], 3) or xyz.shape != normal.shape:
            raise ValueError(f"{part}: network surface length disagrees with the source mesh sample")
        if not result["candidates"]:
            raise ValueError(f"{part}: Net2 produced no ranked contact triples")
        for rank, candidate in enumerate(result["candidates"], 1):
            if candidate["rank"] != rank or len(candidate["points"]) != 3:
                raise ValueError(f"{part}: expected three jointly decoded contacts per ranked candidate")
            for pt in candidate["points"]:
                index = pt["point_index"]
                if (type(index) is not int or not 0 <= index < len(xyz)
                        or not np.array_equal(xyz[index], pt["position_part_m"])
                        or not np.array_equal(normal[index], pt["normal_part"])):
                    raise ValueError(f"{part}: decoder index {index!r} disagrees with the original surface")
        native[part] = dict(points_m=xyz.tolist(), normals=normal.tolist())
    for part, geometry in native.items():
        source_scene["links"][part].update(geometry)
    return report


def _triplet(part, candidate):
    return [dict(pt, part=part, contact_slot=i, beam_rank=candidate["rank"],
                 partition_rank=candidate["partition_rank"], partition_id=candidate["partition_id"])
            for i, pt in enumerate(candidate["points"])]


def _anchor(first, second=None):
    anchor = dict(kind="G" if second else "P", link=first["part"], point_index=first["point_index"],
                  position_local_m=first["position_part_m"], normal_local=first["normal_part"],
                  model_contact=first)
    if second:
        anchor.update(opposite_point_index=second["point_index"],
                      opposite_position_local_m=second["position_part_m"],
                      opposite_normal_local=second["normal_part"], opposite_model_contact=second)
    return anchor


def _represented_units(anchor):
    names = list(anchor["model_contact"]["group_units"])
    if "opposite_model_contact" in anchor:
        names.extend(anchor["opposite_model_contact"]["group_units"])
    return [dict(hand=PART_HAND[anchor["link"]], anatomy=name) for name in dict.fromkeys(names)]


def _jaw_assignments_by_triple(part, candidates, pad_ok):
    rows, tested = {}, {}
    for candidate in candidates:
        points = _triplet(part, candidate)
        eligible = []
        for i, j in combinations(range(3), 2):
            jaw = _anchor(points[i], points[j])
            key = (part, jaw["point_index"], jaw["opposite_point_index"])
            if key not in tested:
                tested[key] = pad_ok is None or bool(pad_ok(jaw))
            if tested[key]:
                eligible.append((i, j))
        rows[candidate["rank"]] = (points, eligible)
    counts = dict(triples=len(rows), eligible_triples=sum(bool(row[1]) for row in rows.values()),
                  unique_jaw_pairs=len(tested), eligible_unique_jaw_pairs=sum(tested.values()),
                  eligible_jaw_assignments=sum(len(row[1]) for row in rows.values()))
    return rows, counts


def proposals_for_frame(report, frame, *, max_pairs=8, pad_ok=None, diagnostics=None, support_tip=True):
    """Rank joint triples from each hand and try assignments of their exact points.

    pad_ok optionally checks both decoded jaw sites on a single link. Scan all
    single-hand candidates first; a budget on combined base/lid predictions must
    not silently exclude feasible jaws deep in either single-hand beam. Tool
    feasibility never changes Net1 or Net2 probabilities. If one link has no
    eligible jaw, return the highest-score pair's nine assignments as diagnostics.
    With no support tip, check each distinct pair of gripper placements once
    across the full ranked set.
    The five keyframes track the same initial grasp on moving rigid links.
    """
    from run import TOOLS

    if frame["name"] not in OPENING_PHASES:
        raise ValueError(f"Initial S2 material grasp applies only to {', '.join(OPENING_PHASES)}")
    if support_tip and (type(max_pairs) is not int or max_pairs < 1):
        raise ValueError("max_pairs must be a positive integer")
    hands = report["parts"]
    maps, counts = {}, {}
    for part in PART_HAND:
        maps[part], counts[part] = _jaw_assignments_by_triple(part, hands[part]["candidates"], pad_ok)
    eligible_count = counts["base"]["eligible_triples"] * counts["lid"]["eligible_triples"]
    pairs = product(hands["base"]["candidates"], hands["lid"]["candidates"])
    ranked = sorted(pairs, key=lambda pair: (-sum(c["joint_log_probability"] for c in pair),
                                             pair[0]["rank"], pair[1]["rank"]))
    active = {(u["hand"], u["anatomy"], u["link"]): i for i, u in enumerate(frame["units"])}
    proposals, selected_count = [], 0
    seen_jaws = set()
    for rank, (base, lid) in enumerate(ranked, 1):
        bp, base_options = maps["base"][base["rank"]]
        lp, lid_options = maps["lid"][lid["rank"]]
        if not eligible_count:
            base_options = lid_options = list(combinations(range(3), 2))
        if not base_options or not lid_options:
            continue
        selected_count += 1
        points = {"base": bp, "lid": lp}
        for (i, j), (k, l) in product(base_options, lid_options):
            anchors = [_anchor(bp[i], bp[j]), _anchor(lp[k], lp[l])]
            roles = ["base_gripper", "lid_gripper"]
            unused = {"unused_lid_contact_slot": 3 - k - l}
            if support_tip:
                anchors.append(_anchor(bp[3 - i - j]))
                roles.append("base_point_support")
            else:
                jaw_ids = tuple(tuple(sorted((a["point_index"], a["opposite_point_index"]))) for a in anchors)
                if jaw_ids in seen_jaws:
                    continue
                seen_jaws.add(jaw_ids)
                unused["unused_base_contact_slot"] = 3 - i - j
            units = [_represented_units(a) for a in anchors]
            groups = [[active[key] for u in represented
                       if (key := (u["hand"], u["anatomy"], a["link"])) in active]
                      for a, represented in zip(anchors, units)]
            proposals.append(dict(frame=frame["name"], model_contacts=points,
                                  proposal_source="frozen_condex_net1_net2", network_observation_phase="open_start",
                                  tool_roles=roles, **unused, pair_rank=rank,
                                  eligible_pair_rank=selected_count if eligible_count else None,
                                  pair_log_probability=base["joint_log_probability"] + lid["joint_log_probability"],
                                  groups=groups, unit_groups=units,
                                  profile=[TOOLS[a["kind"]].copy() for a in anchors], anchors=anchors))
        if not eligible_count or (support_tip and selected_count >= max_pairs):
            break
    if diagnostics is not None:
        diagnostics.update(links=counts, total_ranked_pairs=len(ranked), eligible_ranked_pairs=eligible_count,
                           returned_pairs=selected_count, returned_assignments=len(proposals),
                           jaw_filter_applied=(pad_ok is not None), diagnostic_top_pair_only=(eligible_count == 0))
    return proposals
