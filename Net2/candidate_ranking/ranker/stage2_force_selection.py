"""Select the conditional Net2 grasp candidates sent to the external-force gate."""

import numpy as np

from .stage2_force_candidates import complete_candidates


def select_force_candidates(candidates, parts, points, normals, com, r_obj, ranker):
    """Keep the original trial budget and rank candidates using pre-simulation inputs."""
    pool = complete_candidates(candidates, parts)
    if not pool or ranker is None:
        return pool

    combos = np.stack([candidate["combo"] for candidate in pool])
    alpha14 = np.stack([candidate["alpha14"] for candidate in pool])
    scores = np.asarray(ranker.score_combos(points, normals, com, r_obj, combos, alpha14))
    if scores.shape != (len(pool),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite force score per candidate")
    return [dict(pool[i], force_score=float(scores[i]))
            for i in np.argsort(-scores, kind="stable")]
