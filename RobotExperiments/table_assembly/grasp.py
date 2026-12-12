"""Frozen ConDex models and source surface sampling for the S1 adapter."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
import trimesh

LEARNING = Path(__file__).resolve().parents[1] / "learning"
sys.path.insert(0, str(LEARNING))
from models.observations import _LINK_NAMES
from models.partition_vocab import PartitionVocab
from models.stage1_model import Stage1Net
from models.stage2_cond_model import Stage2CondNet
from predict import SEED, load_network, sha

SURFACE_COUNT = 2048
MAX_OBSERVATION_GAP_M = .001


def validate_observation_gap(max_observation_gap_m):
    if not np.isfinite(max_observation_gap_m) or max_observation_gap_m <= 0:
        raise ValueError("The observed contact distance tolerance must be positive and finite (metres).")


@dataclass
class FrozenModels:
    vocab: PartitionVocab
    net1: Stage1Net
    net2: Stage2CondNet
    metadata: dict


def load_models():
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    vocab = PartitionVocab.load(LEARNING / "data/partition_vocab.json")
    net1 = Stage1Net(len(vocab))
    net1_metadata = load_network("stage1_v11", net1)
    net2 = Stage2CondNet(vocab, d_pf=11, d_ptf=10)
    metadata = {
        "seed": SEED,
        "training_dataset": "Dexonomy Shadow",
        "net1_variant": "original",
        "net1": net1_metadata,
        "net2": load_network("stage2_cond_v1", net2),
        "partition_vocab_sha256": sha(LEARNING / "data/partition_vocab.json"),
        "net2_feature_statistics_sha256": sha(LEARNING / "data/feat_stats.json"),
    }
    return FrozenModels(vocab, net1, net2, metadata)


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
