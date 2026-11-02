"""Synthetic checks for the SPDNet rank-one counterfactual prototype (no EEG data)."""

import unittest

import numpy as np

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from utilities.counterfactuals import dominant_rank_one, whitened_log


def random_spd(rng, n_channels):
    A = rng.standard_normal((n_channels, 2 * n_channels))
    return A @ A.T / (2 * n_channels) + 0.1 * np.eye(n_channels)


@unittest.skipUnless(HAS_TORCH, 'PyTorch extra not installed')
class SpdnetCounterfactualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from utilities.classification.spdnet import build_spdnet
        from utilities.spdnet_counterfactuals import freeze_spdnet_float64

        cls.model32 = build_spdnet(6, seed=3).eval()  # BatchNorm SPD : comparer en mode évaluation
        cls.model = freeze_spdnet_float64(cls.model32)
        rng = np.random.default_rng(0)
        cls.C = random_spd(rng, 6)

    def _target(self, C):
        from utilities.spdnet_counterfactuals import spdnet_logits
        return 1 - int(spdnet_logits(self.model, C[None])[0].argmax())

    def test_float64_copy_matches_float32_model(self):
        from utilities.spdnet_counterfactuals import spdnet_logits
        np.testing.assert_allclose(spdnet_logits(self.model, self.C[None]),
                                   spdnet_logits(self.model32, self.C[None]), rtol=1e-4, atol=1e-5)
        self.assertTrue(next(self.model32.parameters()).dtype.is_floating_point)

    def test_gradient_matches_finite_differences(self):
        from utilities.spdnet_counterfactuals import finite_difference_check
        target = self._target(self.C)
        rng = np.random.default_rng(1)
        H = rng.standard_normal((6, 6))
        predicted, measured = finite_difference_check(self.model, self.C, target, H + H.T)
        self.assertAlmostEqual(predicted, measured[1e-4], delta=1e-6 * max(1, abs(predicted)))

    def test_gradient_equals_whitened_euclidean_gradient(self):
        import torch
        from pyriemann.geometry.base import sqrtm
        from utilities.spdnet_counterfactuals import spdnet_margin_gradient
        target = self._target(self.C)
        X = torch.as_tensor(self.C, dtype=torch.float64).requires_grad_(True)
        logits = self.model(X[None])[0]
        (logits[target] - logits[1 - target]).backward()
        G = X.grad.numpy()
        root = sqrtm(self.C)
        expected = root @ ((G + G.T) / 2) @ root
        np.testing.assert_allclose(spdnet_margin_gradient(self.model, self.C, target), expected,
                                   rtol=1e-8, atol=1e-10)

    def test_search_stops_just_after_flip_on_rank_one_ray(self):
        from utilities.spdnet_counterfactuals import (
            search_target_on_ray_spdnet, spdnet_margin, spdnet_margin_gradient,
        )
        from utilities.counterfactuals import tangent_ray
        target = self._target(self.C)
        _, _, S1 = dominant_rank_one(spdnet_margin_gradient(self.model, self.C, target))
        result = search_target_on_ray_spdnet(self.model, self.C, S1, target, 10.0)
        if not result['success']:
            self.skipTest('no flip on this synthetic ray')
        self.assertGreater(result['margin'], 0)
        self.assertLessEqual(spdnet_margin(self.model, tangent_ray(self.C, S1, result['distance'] - 1e-5), target), 0)
        self.assertAlmostEqual(np.linalg.norm(whitened_log(self.C, result['covariance'])), result['distance'], places=6)
        delta = result['covariance'] - self.C
        self.assertEqual(np.linalg.matrix_rank(delta, tol=1e-8 * np.linalg.norm(self.C, 2)), 1)


if __name__ == '__main__':
    unittest.main()
