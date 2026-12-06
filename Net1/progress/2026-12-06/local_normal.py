"""Tip-scale surface normal variation and its use in Net1 contact pooling.

Run this file for a small CPU example. Inputs are surface geometry in meters
and the point scores already produced by the shared-contact Net1 module.
"""

import numpy as np
from scipy.spatial import cKDTree
import torch


def point_normal_variation(points_m, inward_normals, object_radius_m):
    """Return one float32 value per point, in the supplied surface-point order."""
    points = np.asarray(points_m, dtype=np.float64)
    normals = np.asarray(inward_normals, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
        raise ValueError("Expected points and normals of shape [P, 3]")
    if not np.isfinite(object_radius_m) or object_radius_m <= 0:
        raise ValueError("Object radius must be finite and positive")
    if not len(points):
        return np.empty(0, dtype=np.float32)

    normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    tip_radius = max(0.1 * object_radius_m, 0.002)
    count = len(points)
    distances, indices = cKDTree(points).query(points, k=min(32, count))
    distances = distances.reshape(count, -1)
    indices = indices.reshape(count, -1)
    # Include the query itself even if many samples have identical coordinates.
    missing_self = np.flatnonzero(~(indices == np.arange(count)[:, None]).any(axis=1))
    indices[missing_self, -1] = missing_self
    distances[missing_self, -1] = 0.0
    within_tip = distances / tip_radius <= 1
    cosines = (normals[:, None] * normals[indices]).sum(axis=-1).clip(-1.0, 1.0)
    mean_cosine = (cosines * within_tip).sum(axis=1) / within_tip.sum(axis=1)
    return (1.0 - mean_cosine).astype(np.float32)


def contact_pool_weights(point_scores, allowed, variation, local_normal_scale, *, enabled=True):
    """Compute Net1's surface weights from [B, groups, P] scores and matching mask.

    variation has shape [B, P]. During training local_normal_scale is one
    learnable scalar initialized to zero. The off condition skips its term.
    """
    scores = point_scores.float()
    if allowed.shape != scores.shape or allowed.dtype != torch.bool:
        raise ValueError("Expected a boolean contact mask matching point_scores")
    if enabled:
        if variation.shape != (scores.size(0), scores.size(-1)):
            raise ValueError("Expected variation with shape [B, P]")
        scores = scores + local_normal_scale * variation.float().unsqueeze(1)
    weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
    return weights.masked_fill(~allowed, 0)


if __name__ == "__main__":
    points = [[0, 0, 0], [0.001, 0, 0], [0.1, 0, 0]]
    normals = [[1, 0, 0], [0, 1, 0], [1, 0, 0]]
    variation = torch.from_numpy(point_normal_variation(points, normals, 0.01))[None]
    torch.testing.assert_close(variation, torch.tensor([[0.5, 0.5, 0.0]]))
    scores = torch.zeros(1, 2, 3)
    allowed = torch.tensor([[[True, False, True], [False, False, False]]])
    scale = torch.nn.Parameter(torch.zeros(()))
    weights = contact_pool_weights(scores, allowed, variation, scale)
    off = contact_pool_weights(scores, allowed, variation, scale, enabled=False)
    torch.testing.assert_close(weights, off)
    weights[0, 0, 0].backward()
    torch.testing.assert_close(scale.grad, torch.tensor(0.125))
    print("Normal variation:", variation.tolist())
    print("Initial grouping weights:", weights.tolist())
    print("Gradient of the first point's weight with respect to the scalar:", scale.grad.item())
