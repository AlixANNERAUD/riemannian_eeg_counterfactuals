"""Synthetic checks of the SPDNet rank-one axis optimisation (no EEG data)."""

import unittest

import numpy as np

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from tests.test_spdnet_counterfactuals import random_spd
from utilities.covariances import is_positive_definite
from utilities.rank_one_optimization import project_on_sphere_tangent, retract_on_sphere


def unit_tangent(rng, u):
    vector = project_on_sphere_tangent(u, rng.standard_normal(len(u)))
    return vector / np.linalg.norm(vector)


@unittest.skipUnless(HAS_TORCH, 'PyTorch extra not installed')
class SpdnetRankOneOptimizationTests(unittest.TestCase):
    BUDGET = 4.0

    @classmethod
    def setUpClass(cls):
        from utilities.classification.spdnet import build_spdnet
        from utilities.spdnet_counterfactuals import freeze_spdnet_float64, spdnet_logits
        from utilities.spdnet_rank_one_optimization import (
            SpdnetRankOneProblem, spdnet_gradient_axis, spdnet_rank_one_flip_distance,
        )

        cls.model = freeze_spdnet_float64(build_spdnet(6, seed=3).eval())
        rng = np.random.default_rng(0)
        cls.cases = []
        for _ in range(40):
            C = random_spd(rng, 6)
            target = 1 - int(spdnet_logits(cls.model, C[None])[0].argmax())
            problem = SpdnetRankOneProblem(cls.model, C, target)
            u, sign = spdnet_gradient_axis(cls.model, C, target)
            if spdnet_rank_one_flip_distance(problem, u, sign, cls.BUDGET)['success']:
                cls.cases.append((C, target))
            if len(cls.cases) == 4:
                break
        if not cls.cases:
            raise unittest.SkipTest('no synthetic trial flips inside the budget')

    def test_batched_margin_matches_the_network(self):
        from utilities.rank_one_optimization import rank_one_counterfactual
        from utilities.spdnet_counterfactuals import spdnet_margin
        from utilities.spdnet_rank_one_optimization import SpdnetRankOneProblem
        rng = np.random.default_rng(1)
        for C, target in self.cases[:2]:
            problem = SpdnetRankOneProblem(self.model, C, target)
            u = rng.standard_normal(6)
            u /= np.linalg.norm(u)
            for sign in (1, -1):
                distances = [0.0, 0.3, 1.1]
                batched = problem.margins(u, sign, distances)
                for distance, value in zip(distances, batched):
                    matrix = rank_one_counterfactual(C, u, sign, distance)
                    expected = spdnet_margin(self.model, matrix, target)
                    self.assertAlmostEqual(value, expected, places=8)

    def test_margin_derivatives_match_finite_differences(self):
        from utilities.spdnet_rank_one_optimization import SpdnetRankOneProblem
        rng = np.random.default_rng(2)
        h = 1e-6
        for C, target in self.cases[:2]:
            problem = SpdnetRankOneProblem(self.model, C, target)
            u = rng.standard_normal(6)
            u /= np.linalg.norm(u)
            for sign in (1, -1):
                r = 0.5
                margin, gradient_u, derivative_r = problem.margin_derivatives(u, sign, r)
                self.assertAlmostEqual(margin, problem.margins(u, sign, [r])[0], places=10)
                numeric_r = (problem.margins(u, sign, [r + h])[0] - problem.margins(u, sign, [r - h])[0]) / (2 * h)
                self.assertAlmostEqual(derivative_r, numeric_r, delta=1e-5 * max(1, abs(numeric_r)))
                xi = unit_tangent(rng, u)
                numeric_u = (problem.margins(retract_on_sphere(u, h * xi), sign, [r])[0]
                             - problem.margins(retract_on_sphere(u, -h * xi), sign, [r])[0]) / (2 * h)
                self.assertAlmostEqual(float(gradient_u @ xi), numeric_u, delta=1e-5 * max(1, abs(numeric_u)))

    def test_flip_distance_matches_the_ray_search_of_notebook_07(self):
        from utilities.spdnet_counterfactuals import search_target_on_ray_spdnet
        from utilities.spdnet_rank_one_optimization import (
            SpdnetRankOneProblem, spdnet_gradient_axis, spdnet_rank_one_flip_distance,
        )
        for C, target in self.cases:
            problem = SpdnetRankOneProblem(self.model, C, target)
            u, sign = spdnet_gradient_axis(self.model, C, target)
            fast = spdnet_rank_one_flip_distance(problem, u, sign, self.BUDGET)
            existing = search_target_on_ray_spdnet(self.model, C, sign * np.outer(u, u), target, self.BUDGET)
            self.assertEqual(fast['success'], existing['success'])
            self.assertAlmostEqual(fast['distance'], existing['distance'], delta=2e-6)
            self.assertLessEqual(fast['bracket_width'], 1e-6)
            self.assertGreater(fast['margin'], 0)

    def test_minimum_margin_moves_the_flip_further(self):
        from utilities.spdnet_rank_one_optimization import (
            SpdnetRankOneProblem, spdnet_gradient_axis, spdnet_rank_one_flip_distance,
        )
        C, target = self.cases[0]
        problem = SpdnetRankOneProblem(self.model, C, target)
        u, sign = spdnet_gradient_axis(self.model, C, target)
        zero = spdnet_rank_one_flip_distance(problem, u, sign, self.BUDGET)
        kappa = spdnet_rank_one_flip_distance(problem, u, sign, self.BUDGET, minimum_margin=0.05)
        if kappa['success']:
            self.assertGreater(kappa['distance'], zero['distance'])
            self.assertGreater(kappa['margin'], 0.05)

    def test_flip_distance_gradient_matches_finite_differences(self):
        from utilities.spdnet_rank_one_optimization import (
            SpdnetRankOneProblem, spdnet_flip_distance_gradient, spdnet_gradient_axis,
            spdnet_rank_one_flip_distance,
        )
        rng = np.random.default_rng(4)
        h = 1e-4
        settings = dict(tolerance=1e-12)
        checked = 0
        for C, target in self.cases:
            problem = SpdnetRankOneProblem(self.model, C, target)
            u, sign = spdnet_gradient_axis(self.model, C, target)
            found = spdnet_rank_one_flip_distance(problem, u, sign, self.BUDGET, **settings)
            gradient, derivative_r = spdnet_flip_distance_gradient(problem, u, sign, found['distance'])
            if gradient is None:
                continue
            self.assertGreater(derivative_r, 0)
            self.assertAlmostEqual(float(gradient @ u), 0.0, places=10)
            for _ in range(2):
                xi = unit_tangent(rng, u)
                forward = spdnet_rank_one_flip_distance(problem, retract_on_sphere(u, h * xi), sign, self.BUDGET, **settings)
                backward = spdnet_rank_one_flip_distance(problem, retract_on_sphere(u, -h * xi), sign, self.BUDGET, **settings)
                numeric = (forward['distance'] - backward['distance']) / (2 * h)
                self.assertAlmostEqual(float(gradient @ xi), numeric, delta=1e-5 + 1e-3 * abs(numeric))
            checked += 1
        self.assertGreater(checked, 0)

    def test_optimisation_is_never_worse_and_gives_a_valid_counterfactual(self):
        from utilities.rank_one_optimization import rank_one_counterfactual
        from utilities.spdnet_counterfactuals import spdnet_margin
        from utilities.spdnet_rank_one_optimization import optimize_spdnet_rank_one_direction
        for C, target in self.cases:
            result = optimize_spdnet_rank_one_direction(self.model, C, target, self.BUDGET, max_iterations=10)
            self.assertTrue(result['success'])
            self.assertLessEqual(result['distance'], result['initial_distance'])
            self.assertTrue(np.all(np.diff(result['history']) <= 0))
            self.assertAlmostEqual(float(np.linalg.norm(result['u'])), 1.0, places=12)
            matrix = rank_one_counterfactual(C, result['u'], result['sign'], result['distance'])
            self.assertTrue(is_positive_definite(matrix))
            self.assertGreater(spdnet_margin(self.model, matrix, target), 0)
            self.assertEqual(np.linalg.matrix_rank(matrix - C, tol=1e-9 * np.linalg.norm(C, 2)), 1)

    def test_optimisation_improves_a_poor_start(self):
        from utilities.spdnet_rank_one_optimization import (
            optimize_spdnet_rank_one_direction, spdnet_gradient_axis,
        )
        rng = np.random.default_rng(5)
        improved = 0
        for C, target in self.cases:
            u, sign = spdnet_gradient_axis(self.model, C, target)
            start = retract_on_sphere(u, 0.4 * unit_tangent(rng, u))
            result = optimize_spdnet_rank_one_direction(
                self.model, C, target, self.BUDGET, initial_u=start, initial_sign=sign, max_iterations=15)
            if result['success'] and result['distance'] < result['initial_distance'] - 1e-4:
                improved += 1
        self.assertGreater(improved, 0)


if __name__ == '__main__':
    unittest.main()
