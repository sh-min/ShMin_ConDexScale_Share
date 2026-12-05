"""Score three-contact Net2 proposals before a MuJoCo force test.

Coordinates, inward normals and COM follow SurfaceSamples. The ranker uses
the input object surface and the LP claims available at candidate selection.
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def length(v):
    return np.linalg.norm(v, axis=-1)


def dot(x, y):
    return (x * y).sum(axis=-1)


def unit(v):
    return v / np.maximum(length(v)[..., None], 1e-8)


class SurfaceContext:
    def __init__(self, points, normals, r_obj):
        self.points = np.asarray(points, np.float64)
        self.normals = unit(np.asarray(normals, np.float64))
        self.radius = float(r_obj)
        self.tree = cKDTree(self.points)

    def local_geometry(self, indices, tip_radius=None):
        """Estimate clearance and surface curvature around each proposed tip."""
        idx, inverse = np.unique(indices, return_inverse=True)
        p, n = self.points[idx], self.normals[idx]
        tip = max(0.1 * self.radius, 0.002) if tip_radius is None else tip_radius
        centers = p - tip * n
        clearance = self.tree.query(centers)[0] / tip
        distances, neighbors = self.tree.query(p, k=min(32, len(self.points)))
        distances = distances.reshape(len(p), -1) / tip
        neighbors = neighbors.reshape(len(p), -1)
        cosines = np.clip(dot(n[:, None], self.normals[neighbors]), -1, 1)
        local = distances <= 1.0
        mean_cos = np.sum(cosines * local, axis=1) / np.maximum(1, local.sum(1))
        min_cos = np.min(np.where(local, cosines, 1), axis=1)
        deviations = dot(self.points[neighbors] - p[:, None], n[:, None]) / tip
        intrusion = np.max(np.where(local, -deviations, 0), axis=1)
        features = np.column_stack((clearance, mean_cos, min_cos, intrusion))
        return features[inverse].reshape((*np.shape(indices), features.shape[1]))


def geometry_features(anchor_pos, anchor_normal, com, r_obj, alpha14, local):
    """Permutation-invariant descriptors in the physical gate coordinate frame."""
    p = np.asarray(anchor_pos, np.float32)
    if p.ndim != 3 or p.shape[1:] != (3, 3):
        raise ValueError("expected batched three-contact proposals [B,3,3]")
    batch = len(p)
    r = np.broadcast_to(np.asarray(r_obj, np.float32), (batch,))
    center = np.broadcast_to(np.asarray(com, np.float32), (batch, 3))
    p = (p - center[:, None]) / r[:, None, None]
    n = unit(np.asarray(anchor_normal, np.float32))
    local = np.asarray(local, np.float32)
    a = np.asarray(alpha14, np.float32)
    if a.shape != (batch, 14) or local.shape != (batch, 3, 4):
        raise ValueError("expected alpha14[B,14] and local[B,3,4]")
    nxt = [1, 2, 0]
    edge = p[:, nxt] - p
    chord = unit(edge)
    inward0, inward1 = dot(n, chord), dot(n[:, nxt], -chord)
    plane = np.cross(edge[:, 0], -edge[:, 2])
    centroid = p.mean(1)
    avg_n = n.mean(1)
    centered = unit(centroid[:, None] - p)

    features = [np.log(r), length(plane), length(centroid),
                np.abs(dot(centroid, unit(plane))), length(avg_n),
                length(np.cross(p, n).mean(1))]
    per_contact = (length(p), dot(n, -unit(p)), dot(n, centered),
                   length(np.cross(p, n)), dot(n, n[:, nxt]), length(edge),
                   np.minimum(inward0, inward1), np.maximum(inward0, inward1),
                   np.abs(dot(n, unit(plane)[:, None])))
    features.extend(np.sort(v, axis=1) for v in per_contact)
    features.append(np.sort(local, axis=1).reshape(batch, 12))
    for segment in (a[:, :6], a[:, 6:12], a[:, 12:]):
        features.append(np.sort(np.log1p(np.maximum(segment, 0)), axis=1))
    features.append(np.log1p(np.maximum(a, 0)))
    feature_matrix = np.column_stack(features).astype(np.float32)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("nonfinite surface, LP claim or object radius")
    return feature_matrix


class ForceRanker:
    def __init__(self, state):
        if state["version"].item() != 1:
            raise ValueError("unsupported force ranker checkpoint")
        self.state = state

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as checkpoint:
            return cls(dict(checkpoint))

    def predict_pass(self, anchor_pos, anchor_normal, com, r_obj, alpha14, local):
        x = geometry_features(anchor_pos, anchor_normal, com, r_obj, alpha14, local)
        return self.predict_features(x)

    def predict_features(self, x):
        """Predict pass probabilities from precomputed geometry features."""
        s = self.state
        x = np.clip((x - s["mean"]) / s["scale"], -8, 8)
        x = np.maximum(x @ s["w0"] + s["b0"], 0)
        x = np.maximum(x @ s["w1"] + s["b1"], 0)
        logits = np.clip((x @ s["w2"] + s["b2"]).reshape(-1), -40, 40)
        return 1 / (1 + np.exp(-logits))

    def score_combos(self, pts, nrm, com, r_obj, combos, alpha14):
        combos = np.asarray(combos, dtype=np.int64)
        if not len(combos):
            return np.empty(0, np.float32)
        context = SurfaceContext(pts, nrm, r_obj)
        p = self.predict_pass(context.points[combos], context.normals[combos],
                              com, r_obj, alpha14, context.local_geometry(combos))
        return self.scores_from_probabilities(p, alpha14)

    def scores_from_probabilities(self, p, alpha14):
        """Apply the fitted relative-load penalty across a single grasp's candidate pool."""
        strength = np.asarray(alpha14).min(1).clip(0)
        relative = strength / max(strength.max(), 1e-8) if strength.max() > 0 else np.ones_like(strength)
        # Penalize lower claimed loads because the simulator applies a fraction
        # of the selected candidate's own claim. No reference grasp is needed.
        return p * np.minimum(1, relative / self.state["load_floor"]) ** 3 * relative ** self.state["load_weight"]
