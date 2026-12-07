"""Select one first grasp from two Net1/original Net2 proposals and a local contact search.

The LP uses contraction_gt from the pinned ConDexScale batch checkout. Inputs contain
metric surface geometry and the two proposal-specific hand masks at inference time.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


SHARE_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(SHARE_ROOT))

from Net2.candidate_ranking.ranker.stage2_force_ranker import ForceRanker, SurfaceContext


DEFAULT_RANKER = SHARE_ROOT / "Net2/candidate_ranking/ranker/force_ranker.npz"
PAD_RADIUS_RATIO = 0.10
FRICTION = 0.6


def one_tip_candidates(points, normals, combo, masks, pad_radius):
    """Original first, then up to four closest eligible replacements for each tip."""
    candidates = [combo.copy()]
    for tip, anchor in enumerate(combo):
        offset = points - points[anchor]
        distance_sq = np.einsum("ij,ij->i", offset, offset)
        allowed = masks[tip] & (distance_sq <= pad_radius ** 2) & (normals @ normals[anchor] > 0)
        allowed[combo] = False
        eligible = np.flatnonzero(allowed)
        nearest = eligible[np.argsort(distance_sq[eligible], kind="stable")[:4]]
        for replacement in nearest:
            edited = combo.copy()
            edited[tip] = replacement
            candidates.append(edited)
    return np.asarray(candidates)


def select_first_grasp(points, normals, com, radius, proposals, group_masks, ranker):
    """Use inward normals and metre coordinates. Proposal 0 is the shared-contact Net1.

    proposals has shape (2, 3), in tip order. Each Boolean group_masks[m,t]
    indexes the surface samples eligible for proposal m's tip t.
    """
    from contraction_gt.search import _batched_alpha, mu_tor_from_pad
    from contraction_gt.surface import SurfaceSamples

    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    proposals = np.asarray(proposals)
    masks = np.asarray(group_masks)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or normals.shape != points.shape or com.shape != (3,) or radius.shape != ()
            or not np.isfinite(points).all() or not np.isfinite(normals).all()
            or not np.isfinite(com).all() or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Expected finite metric points, inward normals, center of mass and positive radius")
    if (proposals.shape != (2, 3) or not np.issubdtype(proposals.dtype, np.integer)
            or (proposals < 0).any() or (proposals >= len(points)).any()):
        raise ValueError("Expected two valid ordered triples of surface indices")
    if (masks.dtype != np.bool_ or masks.shape != (2, 3, len(points))
            or not masks[np.arange(2)[:, None], np.arange(3), proposals].all()):
        raise ValueError("Each proposed contact must be inside its assigned Boolean hand-region mask")

    radius = float(radius)
    samples = SurfaceSamples(points=points, normals=normals, com=com, r_obj=radius)
    surface = SurfaceContext(points.astype(np.float32), normals.astype(np.float16), radius)
    pad_radius = PAD_RADIUS_RATIO * radius
    torsion = mu_tor_from_pad(pad_radius, FRICTION)

    def score(combos):
        unique, inverse = np.unique(combos, axis=0, return_inverse=True)
        capacities = _batched_alpha(samples, unique, FRICTION, np.full(len(unique), torsion), "cpu")
        alpha = capacities.astype(np.float32)[inverse.reshape(-1)]
        probability = ranker.predict_pass(surface.points[combos], surface.normals[combos], com, radius,
                                          alpha, surface.local_geometry(combos))
        if not np.isfinite(alpha).all() or not np.isfinite(probability).all():
            raise ValueError("Nonfinite directional capacity or pass probability")
        return alpha, probability

    # Both proposals are scored before any edit. Ties pick the shared-contact Net1.
    _, proposal_probs = score(proposals)
    model = int(np.argmax(proposal_probs))
    options = one_tip_candidates(points, normals, proposals[model], masks[model], pad_radius)
    alpha, probabilities = score(options)
    best = int(np.argmax(probabilities))
    original_min, edited_min = float(alpha[0].min()), float(alpha[best].min())
    accepted = best != 0 and edited_min >= original_min
    return {
        "combo": options[best if accepted else 0].tolist(),
        "selected_proposal": model,
        "proposal_probabilities": proposal_probs.tolist(),
        "accepted_edit": accepted,
        "candidate_count": len(options),
        "original_combo": options[0].tolist(),
        "proposed_combo": options[best].tolist(),
        "original_probability": float(probabilities[0]),
        "proposed_probability": float(probabilities[best]),
        "original_min_alpha": original_min,
        "proposed_min_alpha": edited_min,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--ranker", type=Path, default=DEFAULT_RANKER)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    keys = ("points", "normals", "com", "radius", "proposals", "group_masks")
    with np.load(args.observation, allow_pickle=False) as observation:
        result = select_first_grasp(*(observation[k] for k in keys), ranker=ForceRanker.load(args.ranker))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
