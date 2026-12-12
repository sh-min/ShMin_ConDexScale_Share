"""Use the frozen Dexonomy models' original S2 surface indices for robot allocation."""

import hashlib
import json
from pathlib import Path

import numpy as np


LEARNING = Path(__file__).resolve().parents[1] / "learning"
PART_HAND = {"base": "right", "lid": "left"}


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_condex(report_path, episode, source_scene):
    """Verify a fresh predict.py report, then install its source material-point grid.

    The generic scene sampler distributes 2048 points across the complete object.
    The original checkpoints consume 2048 *per link*. Reuse those exact surfaces
    before calling target_scene so scaled targets keep the same material indices.
    """
    report = json.loads(Path(report_path).read_text())
    episode = Path(episode)
    if report.get("network_inference_executed") is not True or report.get("seed") != 17:
        raise ValueError("Expected a single-seed frozen ConDex inference report")
    for key, model in (("net1", "Stage1Net"), ("net2", "Stage2CondNet")):
        if report[key]["class"] != model or report[key]["state_loaded_strictly"] is not True:
            raise ValueError(f"Expected {model} weights loaded strictly for {key}")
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
