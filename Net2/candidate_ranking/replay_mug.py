"""Replay ranking before simulation from the mug example's geometry descriptors."""

import json
from pathlib import Path

import numpy as np

from ranker.stage2_force_ranker import ForceRanker


def main():
    here = Path(__file__).resolve().parent
    fixture = json.loads((here / "mug_features.json").read_text(encoding="utf-8"))
    ranker = ForceRanker.load(here / "ranker" / "force_ranker.npz")
    probability = ranker.predict_features(np.array(fixture["features"], dtype=np.float32))
    scores = ranker.scores_from_probabilities(probability, np.array(fixture["alpha14"], dtype=np.float32))
    order = np.argsort(-scores, kind="stable")
    np.testing.assert_array_equal(order, fixture["archived_order"])
    np.testing.assert_allclose(scores[order], fixture["archived_scores"], rtol=1e-5, atol=1e-7)
    print("Original first contact indices:", fixture["original_top1_contacts"])
    print("Reranked first contact indices:", fixture["contacts"][order[0]])
    print("Reproduced all six archived ranking scores and their order.")


if __name__ == "__main__":
    main()
