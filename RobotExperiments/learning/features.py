"""Build network features from the frozen S2 surface samples and observed hand contacts."""
import json
from pathlib import Path

import numpy as np
import torch

from models.observations import (
    K_LOCAL, KNN, N_PATCH, REL_PATCH_ADJ, REL_PATCH_NON, REL_UNIT_CON,
    REL_UNIT_NON, REL_UNIT_UNIT, REL_CLS, REL_SELF, UNITS, _LINK_NAMES,
    _LINK_UNIT, _LINK_BIN, fps, patch_interp_weights,
)

DATA = Path(__file__).resolve().parent / "data"
PART_HAND = {"base": "right", "lid": "left"}


def patch_data(points, normals):
    idx = fps(points, N_PATCH)
    centers = points[idx]
    pid = np.linalg.norm(points[:, None] - centers, axis=-1).argmin(axis=1)
    rng = np.random.default_rng(0)  # local subsampling matches Stage1Dataset._load_object
    patch_normals = np.empty_like(centers)
    curvature = np.empty(N_PATCH, dtype=np.float32)
    local = np.zeros((N_PATCH, K_LOCAL, 6), dtype=np.float32)
    mask = np.zeros((N_PATCH, K_LOCAL), dtype=bool)
    for p in range(N_PATCH):
        members = np.flatnonzero(pid == p)
        mean = normals[members].mean(0)
        length = np.linalg.norm(mean)
        patch_normals[p] = mean / max(length, 1e-9)
        curvature[p] = 1 - length
        if len(members) > K_LOCAL:
            members = rng.choice(members, K_LOCAL, replace=False)
        size = len(members)
        local[p, :size, :3] = points[members] - centers[p]
        local[p, :size, 3:] = normals[members]
        mask[p, :size] = True
    return centers, pid, patch_normals, curvature, local, mask


def contact_features(records, points, normals, centers, radius, contact_geom):
    links = np.array([r["link"] for r in records])
    unit = np.asarray(_LINK_UNIT)[links]
    positions = np.array([r["position_part_m"] for r in records])
    count = len(_LINK_NAMES)
    lp = np.zeros((1, count, 3))
    area = np.bincount(links, minlength=count)[None, :].astype(float)
    for link in np.unique(links):
        lp[0, link] = positions[links == link].mean(axis=0)
    con = {"link_contact_point": lp, "link_area": area, "link_contact": area > 0}
    ufeat = np.zeros((len(UNITS), 10), np.float32)
    for u in range(len(UNITS)):
        match = unit == u
        if match.any():
            ratios = np.bincount(_LINK_BIN[links[match]], minlength=3)
            ufeat[u, 6:9] = ratios / ratios.sum()
            ufeat[u, 9] = 1
        if contact_geom:
            centroid = positions[match].mean(axis=0) if match.any() else np.zeros(3)
            nn = np.linalg.norm(points - centroid, axis=1).argmin()
            ufeat[u, :3] = points[nn] / radius
            ufeat[u, 3:6] = normals[nn]
    n = len(centers)
    rel = np.full((n + len(UNITS) + 1,) * 2, REL_PATCH_NON, dtype=np.int8)
    rel[n:-1, :n] = rel[:n, n:-1] = REL_UNIT_NON
    rel[n:-1, n:-1] = REL_UNIT_UNIT
    rel[-1, :] = rel[:, -1] = REL_CLS
    d = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    neighbours = np.argsort(d, axis=1)[:, :KNN]
    rel[np.arange(n)[:, None], neighbours] = REL_PATCH_ADJ
    rel[neighbours, np.arange(n)[:, None]] = REL_PATCH_ADJ
    associated = np.linalg.norm(positions[:, None] - centers, axis=-1).argmin(axis=1)
    rel[n + unit, associated] = rel[associated, n + unit] = REL_UNIT_CON
    np.fill_diagonal(rel, REL_SELF)
    return ufeat, rel, con


def build_inputs(part, *, feat_norm=False, com_feat=True, contact_geom=False, seed=17):
    """Return unbatched network inputs, plus native part-frame geometry and data provenance."""
    observation = json.loads((DATA / f"{part}_observation.json").read_text())
    source, pose = observation["source"], observation["part_pose_vr"]
    if seed != source["surface_seed"]:
        raise ValueError(f"Packaged surface seed is {source['surface_seed']}")
    with np.load(DATA / f"{part}_surface.npz", allow_pickle=False) as surface:
        points = surface["points"]
        normals = surface["normals_inward"]
        radius = float(surface["radius_m"])
        com = surface["com_m"]
    return build_observed_inputs(part, PART_HAND[part], source, pose, points, normals, com, radius,
                                 feat_norm=feat_norm, com_feat=com_feat, contact_geom=contact_geom, seed=seed)


def build_observed_inputs(part, hand, source, pose, points, normals, com, radius, *,
                          feat_norm=False, com_feat=True, contact_geom=False, seed=17):
    """Encode a sampled rigid surface and one hand's measured contacts in the same local frame."""
    records = source["contacts"]
    centers, pid, cn, curv, local, lmask = patch_data(points, normals)
    ufeat, rel, links = contact_features(records, points, normals, centers, radius, contact_geom)
    patch = [centers / radius, cn, curv[:, None]]
    point = [(points - centers[pid]) / radius, normals]
    relative = (points - com) / radius
    if com_feat:
        c = (centers - com) / radius
        patch += [c, np.linalg.norm(c, axis=1, keepdims=True)]
        point += [relative, np.linalg.norm(relative, axis=1, keepdims=True)]
    local[:, :, :3] /= radius
    i3, w3 = patch_interp_weights(points, centers)
    array = {
        "patch_feat": np.concatenate(patch, axis=1), "patch_local": local,
        "patch_local_mask": lmask, "unit_feat": ufeat, "rel_type": rel,
        "log_robj": np.array([np.log(radius / .1)], dtype=np.float32),
        "point_feat": np.concatenate(point, axis=1), "point_patch": pid.astype(np.int64),
        "point_patch3": i3, "point_patch3_w": w3, "cond_pos": relative, "cond_nrm": normals,
    }
    if feat_norm:
        if not com_feat or contact_geom:
            raise ValueError("Stored feature statistics require com_feat=True and contact_geom=False")
        stats = json.loads((DATA / "feat_stats.json").read_text())
        for key, entry in stats.items():
            array[key] = (array[key] - np.asarray(entry["mean"], np.float32)) / np.asarray(entry["std"], np.float32)
    features = {key: torch.from_numpy(value) for key, value in array.items()}
    ctx = {"part": part, "hand": hand, "points_m": points, "normals_inward": normals,
           "com_m": com, "radius_m": radius, "link_contacts": links,
           "active_units": [name for u, name in enumerate(UNITS) if ufeat[u, 9]],
           "part_pose_vr": pose, "source": {**source, "surface_seed": seed}}
    return features, ctx
