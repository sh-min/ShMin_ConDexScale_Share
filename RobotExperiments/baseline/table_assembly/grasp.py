"""Use the frozen ConDexScale models to generate candidate 2F-85 grasps on a recorded desk part."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import trimesh

LEARNING = Path(__file__).resolve().parents[1] / "learning"
SHARED_CONTACT_CHECKPOINT = (Path(__file__).resolve().parents[4] / "Shmin_ConDexScale" / "checkpoints"
                             / "net1_shared_contact_v1" / "run" / "joint" / "last.pt")
SHARED_CONTACT_SHA256 = "52ea3b7fa0f0bac48d725521a93ae9e5f269ba778b19dc322d268c6267ce9495"
sys.path.insert(0, str(LEARNING))
from features import build_observed_inputs
from models.observations import UNITS, _LINK_NAMES, _LINK_UNIT
from models.partition_vocab import PartitionVocab, enumerate_valid
from models.stage1_model import Stage1Net
from models.stage2_cond_model import Stage2CondNet
from predict import SEED, load_network, predict, sha

SURFACE_COUNT = 2048
MAX_JAW_WIDTH_M = .085
MAX_NORMAL_ERROR_DEG = 15.
MAX_OBSERVATION_GAP_M = .001


def validate_observation_gap(max_observation_gap_m):
    if not np.isfinite(max_observation_gap_m) or max_observation_gap_m <= 0:
        raise ValueError("The observed contact distance tolerance must be positive and finite (metres).")


@dataclass
class FrozenModels:
    vocab: PartitionVocab
    net1: Stage1Net | Stage2CondNet
    net2: Stage2CondNet
    metadata: dict
    shared_contact_net1: bool = False


def _load_shared_contact_net1(vocab):
    path = SHARED_CONTACT_CHECKPOINT
    digest = sha(path)
    if digest != SHARED_CONTACT_SHA256:
        raise ValueError(f"Shared-contact Net1 differs from the evaluated checkpoint: {path} ({digest})")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = Stage2CondNet(vocab, d_pf=11, d_ptf=10, shared_contact_prior=True)
    state = checkpoint["model"]
    if not torch.equal(net.member, state["member"]):
        raise ValueError("The shared-contact checkpoint uses a different partition vocabulary")
    net.load_state_dict(state, strict=True)
    net.eval()
    return net, {"path": str(path), "sha256": digest, "class": type(net).__name__,
                 "used_for": "partition_scores_from_observations", "epoch": checkpoint["epoch"],
                 "n_parameters": sum(p.numel() for p in net.parameters()), "state_loaded_strictly": True,
                 "training_args": checkpoint["args"]}


def load_models(net1_variant="original"):
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    vocab = PartitionVocab.load(LEARNING / "data/partition_vocab.json")
    shared_contact = net1_variant == "shared-contact"
    if shared_contact:
        net1, net1_metadata = _load_shared_contact_net1(vocab)
    elif net1_variant == "original":
        net1 = Stage1Net(len(vocab))
        net1_metadata = load_network("stage1_v11", net1)
    else:
        raise ValueError(f"Unknown Net1 variant {net1_variant!r}")
    net2 = Stage2CondNet(vocab, d_pf=11, d_ptf=10)
    metadata = {
        "seed": SEED,
        "training_dataset": "Dexonomy Shadow",
        "net1_variant": net1_variant,
        "net1": net1_metadata,
        "net2": load_network("stage2_cond_v1", net2),
        "partition_vocab_sha256": sha(LEARNING / "data/partition_vocab.json"),
        "net2_feature_statistics_sha256": sha(LEARNING / "data/feat_stats.json"),
    }
    return FrozenModels(vocab, net1, net2, metadata, shared_contact)


def load_mesh(mesh_path, component_scale):
    """Load one unscaled source mesh in RH part-local meters. Returned mesh is shared; copy to mutate."""
    path = Path(mesh_path).resolve(strict=True)
    if not np.isscalar(component_scale) or not np.isfinite(component_scale) or component_scale <= 0:
        raise ValueError(f"{path.name}: expected a positive finite uniform component scale")
    return _load_mesh(path, float(component_scale))


@lru_cache(maxsize=32)
def _load_mesh(path, scale):
    mesh = trimesh.load_mesh(path)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"{path}: expected finite part-local triangles")
    mesh.apply_scale(scale)
    if not mesh.is_volume:
        raise ValueError(f"{path}: expected closed, consistently outward faces enclosing positive volume")
    return mesh


def _surface(mesh):
    # Same face sampling seed and inward normal convention as contraction_gt.surface.sample_surface.
    rng = np.random.default_rng(SEED)
    pts, face_ids = trimesh.sample.sample_surface(mesh, SURFACE_COUNT, seed=int(rng.integers(2**31)))
    normals = -mesh.face_normals[face_ids]
    center = mesh.center_mass
    radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
    if not np.isfinite(radius) or radius <= 0 or not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-5):
        raise ValueError("Invalid CAD mass center, radius, or surface normals")
    return pts.astype(np.float32), normals.astype(np.float32), center.astype(np.float32), radius


def _contact_records(contacts):
    fingers = {"index": "ff", "middle": "mf", "ring": "rf", "pinky": "lf", "little": "lf", "thumb": "th"}
    joints = {"01": "proximal", "02": "middle", "03": "distal"}
    records = []
    for row in contacts:
        force = float(row["fn_N"])
        xyz = np.asarray(row["position_part_m"], dtype=float)
        if not np.isfinite(force) or xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Contact contains a nonfinite force or invalid 3D local position")
        if force <= 0:
            continue
        segment = row["segment"]
        if segment == "palm" or segment.startswith("palm_"):
            name = "rh_palm"
        else:
            finger, _, joint = segment.partition("_")
            if finger not in fingers or joint not in joints:
                raise ValueError(f"Unrecognized anatomical segment {segment!r}")
            name = "rh_" + fingers[finger] + joints[joint]
        records.append({"segment": segment, "link": _LINK_NAMES.index(name),
                        "position_part_m": xyz.tolist(), "fn_N": force})
    return records


def _opposing_pad(mesh, point):
    anchor = np.asarray(point["position_part_m"])
    outward = np.asarray(point["normal_part"])
    inward = -outward
    hits, _, face_ids = mesh.ray.intersects_location([anchor + 1e-7 * inward], [inward])
    if not len(hits):
        return None, "no_mesh_exit"
    distances = (hits - anchor) @ inward
    beyond = np.flatnonzero(distances > 1e-6)
    if not len(beyond):
        return None, "no_mesh_exit"
    i = beyond[np.argmin(distances[beyond])]
    delta = hits[i] - anchor
    width = float(np.linalg.norm(delta))
    if width > MAX_JAW_WIDTH_M:
        return None, "jaw_width"
    axis = delta / width
    exit_normal = mesh.face_normals[face_ids[i]]
    cosine = min(float(-axis @ outward), float(axis @ exit_normal))
    error = float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))
    if error > MAX_NORMAL_ERROR_DEG:
        return None, "non_opposing_normals"
    return {"pad_points_part_m": [anchor.tolist(), hits[i].tolist()],
            "pad_normals_part": [outward.tolist(), exit_normal.tolist()],
            "opposing_face_index": int(face_ids[i]), "jaw_width_m": width,
            "normal_error_deg": error}, None


def _grippers(mesh, prediction):
    accepted, rejected, seen = [], Counter(), set()
    for proposal in prediction["candidates"]:
        for slot, point in enumerate(proposal["points"]):
            idx = point["point_index"]
            if idx in seen:
                continue
            seen.add(idx)
            jaw, reason = _opposing_pad(mesh, point)
            if reason:
                rejected[reason] += 1
                continue
            accepted.append({**jaw, "part": prediction["part"], "hand": prediction["hand"],
                             "anchor_point_index": idx, "triplet_slot": slot,
                             "triplet_indices": [p["point_index"] for p in proposal["points"]],
                             "group_units": point["group_units"], "rank": proposal["rank"],
                             "partition_id": proposal["partition_id"],
                             "joint_log_probability": proposal["joint_log_probability"]})
    return accepted, dict(rejected)


def predict_grasp(models, *, part, hand, mesh_path, component_scale, contacts, pose=None, source=None,
                  max_observation_gap_m=MAX_OBSERVATION_GAP_M):
    """Rank one hand's part-local grasps. The first pad is a learned point, the second a CAD ray exit."""
    validate_observation_gap(max_observation_gap_m)
    if hand not in {"left", "right"}:
        raise ValueError(f"Expected a single anatomical hand for {part}, got {hand!r}")
    path = Path(mesh_path).resolve(strict=True)
    mesh = load_mesh(path, component_scale)
    records = _contact_records(contacts)
    active = sorted({UNITS[_LINK_UNIT[row["link"]]] for row in records}, key=UNITS.index)
    report = {"part": part, "hand": hand, "component_scale": float(component_scale),
              "mesh_path": str(path), "mesh_sha256": sha(path), "source": source,
              "observation_gap_tolerance_m": max_observation_gap_m,
              "active_units": active, "contact_count": len(records), "net1_forward_executed": False,
              "net2_forward_executed": False, "selected": None, "grasps": []}
    if "thumb" not in active or len(active) < 3:
        return dict(report, status="ineligible_observation",
                    reason="At least three simultaneous hand units, including the thumb, are required.")
    valid_classes = enumerate_valid(active, "thumb", 3)
    if not valid_classes or any(c not in models.vocab.index for c in valid_classes):
        return dict(report, status="ineligible_observation", reason="Partition vocabulary incompatible with hand units.")
    observed = np.asarray([r["position_part_m"] for r in records])
    _, distances, _ = mesh.nearest.on_surface(observed)
    gap = float(np.max(distances))
    report["max_contact_mesh_gap_m"] = gap
    if not np.isfinite(gap) or gap > max_observation_gap_m:
        return dict(report, status="contact_mesh_mismatch",
                    reason=f"Recorded contacts exceed the {max_observation_gap_m * 1000:g} mm "
                           "scaled mesh surface tolerance.")
    pts, normals, com, radius = _surface(mesh)
    observation = {"contacts": records, "component_scale": float(component_scale),
                   "mesh_sha256": report["mesh_sha256"], "surface_seed": SEED}

    def build(part_id, **options):
        return build_observed_inputs(part_id, hand, observation, pose, pts, normals, com, radius, **options)

    with torch.inference_mode():
        prediction = predict(part, models.net1, models.net2, models.vocab, input_builder=build,
                             shared_contact_net1=models.shared_contact_net1)
    grasps, rejected = _grippers(mesh, prediction)
    return dict(report, status="ok" if grasps else "no_gripper_pair", grasps=grasps,
                selected=grasps[0] if grasps else None, rejected_unique_anchors=rejected,
                candidate_triplets=len(prediction["candidates"]), surface_count=SURFACE_COUNT,
                eligible_partitions=prediction["n_eligible_partitions"],
                partition_scores=prediction["partitions"],
                net1_forward_executed=True, net2_forward_executed=True)
