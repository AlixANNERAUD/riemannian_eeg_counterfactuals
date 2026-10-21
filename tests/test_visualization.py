"""Synthetic checks for the visualization helpers (no EEG data)."""

import unittest

import numpy as np
from sklearn.manifold import trustworthiness

from utilities.riemannian_visualization import trustworthiness_from_distances


class TrustworthinessTests(unittest.TestCase):
    def test_matches_sklearn(self):
        rng = np.random.default_rng(0)
        points = rng.standard_normal((60, 5))
        for embedding in (points[:, :2], rng.standard_normal((60, 2))):
            input_distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
            embedding_distances = np.linalg.norm(embedding[:, None] - embedding[None], axis=-1)
            expected = trustworthiness(input_distances, embedding, n_neighbors=5, metric='precomputed')
            self.assertAlmostEqual(
                trustworthiness_from_distances(input_distances, embedding_distances, n_neighbors=5),
                expected, places=10,
            )


if __name__ == '__main__':
    unittest.main()
