"""Synthetic checks of the SPDNet rank-two direction optimisation (no EEG data)."""

import unittest

import numpy as np

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from tests.test_rank_two_optimization import random_stiefel, unit_stiefel_tangent
from tests.test_spdnet_counterfactuals import random_spd
from utilities.rank_two_optimization import (
    descend_on_rank_two,
    gradient_plane,
    rank_two_counterfactual,
    rank_two_direction,
    retract_on_stiefel,
)


@unittest.skipUnless(HAS_TORCH, "PyTorch extra not installed")
class SpdnetRankTwoOptimizationTests(unittest.TestCase):
    BUDGET = 4.0

    @classmethod
    def setUpClass(cls):
        from utilities.classification.spdnet import build_spdnet
        from utilities.spdnet_counterfactuals import (
            freeze_spdnet_float64, spdnet_logits, spdnet_margin_gradient,
        )
        from utilities.spdnet_rank_two_optimization import SpdnetRankTwoProblem, spdnet_rank_two_flip_distance

        cls.model = freeze_spdnet_float64(build_spdnet(6, seed=3).eval())
        rng = np.random.default_rng(0)
        cls.cases = []
        for _ in range(40):
            C = random_spd(rng, 6)
            target = 1 - int(spdnet_logits(cls.model, C[None])[0].argmax())
            problem = SpdnetRankTwoProblem(cls.model, C, target)
            U, angle, _ = gradient_plane(spdnet_margin_gradient(cls.model, C, target))
            if spdnet_rank_two_flip_distance(problem, U, angle, cls.BUDGET)["success"]:
                cls.cases.append((C, target))
            if len(cls.cases) == 4:
                break
        if not cls.cases:
            raise unittest.SkipTest("no synthetic trial flips inside the budget")

    def test_batched_margin_matches_the_network(self):
        from utilities.spdnet_counterfactuals import spdnet_margin
        from utilities.spdnet_rank_two_optimization import SpdnetRankTwoProblem

        rng = np.random.default_rng(1)
        for C, target in self.cases[:2]:
            problem = SpdnetRankTwoProblem(self.model, C, target)
            U = random_stiefel(rng, 6)
            for angle in (0.4, 2.5, -1.8):
                distances = [0.0, 0.3, 1.1]
                batched = problem.margins(U, angle, distances)
                for distance, value in zip(distances, batched):
                    matrix = rank_two_counterfactual(C, U, angle, distance)
                    expected = spdnet_margin(self.model, matrix, target)
                    self.assertAlmostEqual(value, expected, places=8)

    def test_margin_derivatives_match_finite_differences(self):
        from utilities.spdnet_rank_two_optimization import SpdnetRankTwoProblem

        rng = np.random.default_rng(2)
        h = 1e-6
        for C, target in self.cases[:2]:
            problem = SpdnetRankTwoProblem(self.model, C, target)
            U = random_stiefel(rng, 6)
            for angle in (0.4, 2.5, -1.8):
                r = 0.5
                derivatives = problem.margin_derivatives(U, angle, r)
                self.assertAlmostEqual(derivatives["margin"], problem.margins(U, angle, [r])[0], places=10)
                forward = problem.margins(U, angle, [r + h])[0]
                backward = problem.margins(U, angle, [r - h])[0]
                numeric_r = (forward - backward) / (2 * h)
                self.assertAlmostEqual(derivatives["derivative_distance"], numeric_r,
                                       delta=1e-5 * max(1, abs(numeric_r)))
                numeric_angle = (problem.margins(U, angle + h, [r])[0]
                                 - problem.margins(U, angle - h, [r])[0]) / (2 * h)
                self.assertAlmostEqual(derivatives["derivative_angle"], numeric_angle,
                                       delta=1e-5 * max(1, abs(numeric_angle)))
                tangent = unit_stiefel_tangent(rng, U)
                numeric_U = (problem.margins(retract_on_stiefel(U, h * tangent), angle, [r])[0]
                             - problem.margins(retract_on_stiefel(U, -h * tangent), angle, [r])[0]) / (2 * h)
                self.assertAlmostEqual(float(np.sum(derivatives["gradient_U"] * tangent)), numeric_U,
                                       delta=1e-5 * max(1, abs(numeric_U)))

    def test_flip_distance_matches_the_ray_search_of_notebook_07(self):
        from utilities.spdnet_counterfactuals import search_target_on_ray_spdnet, spdnet_margin_gradient
        from utilities.spdnet_rank_two_optimization import SpdnetRankTwoProblem, spdnet_rank_two_flip_distance

        for C, target in self.cases:
            problem = SpdnetRankTwoProblem(self.model, C, target)
            U, angle, _ = gradient_plane(spdnet_margin_gradient(self.model, C, target))
            fast = spdnet_rank_two_flip_distance(problem, U, angle, self.BUDGET)
            existing = search_target_on_ray_spdnet(
                self.model, C, rank_two_direction(U, angle), target, self.BUDGET)
            self.assertEqual(fast["success"], existing["success"])
            self.assertAlmostEqual(fast["distance"], existing["distance"], delta=2e-6)
            self.assertLessEqual(fast["bracket_width"], 1e-6)
            self.assertGreater(fast["margin"], 0)

    def test_flip_distance_gradient_matches_finite_differences(self):
        from utilities.spdnet_counterfactuals import spdnet_margin_gradient
        from utilities.spdnet_rank_two_optimization import (
            SpdnetRankTwoProblem, spdnet_rank_two_flip_distance, spdnet_rank_two_flip_distance_gradient,
        )

        rng = np.random.default_rng(4)
        h = 1e-4
        settings = dict(tolerance=1e-12)
        checked = 0
        for C, target in self.cases:
            problem = SpdnetRankTwoProblem(self.model, C, target)
            U, angle, _ = gradient_plane(spdnet_margin_gradient(self.model, C, target))
            found = spdnet_rank_two_flip_distance(problem, U, angle, self.BUDGET, **settings)
            gradient_U, gradient_angle, slope = spdnet_rank_two_flip_distance_gradient(
                problem, U, angle, found["distance"])
            if gradient_U is None:
                continue
            self.assertGreater(slope, 0)
            forward = spdnet_rank_two_flip_distance(problem, U, angle + h, self.BUDGET, **settings)
            backward = spdnet_rank_two_flip_distance(problem, U, angle - h, self.BUDGET, **settings)
            numeric = (forward["distance"] - backward["distance"]) / (2 * h)
            self.assertAlmostEqual(gradient_angle, numeric, delta=1e-5 + 1e-3 * abs(numeric))
            tangent = unit_stiefel_tangent(rng, U)
            forward = spdnet_rank_two_flip_distance(
                problem, retract_on_stiefel(U, h * tangent), angle, self.BUDGET, **settings)
            backward = spdnet_rank_two_flip_distance(
                problem, retract_on_stiefel(U, -h * tangent), angle, self.BUDGET, **settings)
            numeric = (forward["distance"] - backward["distance"]) / (2 * h)
            exact = float(np.sum(gradient_U * tangent))
            self.assertAlmostEqual(exact, numeric, delta=1e-5 + 1e-3 * abs(numeric))
            checked += 1
        self.assertGreater(checked, 0)

    def test_optimisation_is_never_worse_and_gives_a_valid_counterfactual(self):
        from utilities.rank_two import verify_counterfactual
        from utilities.spdnet_counterfactuals import spdnet_logits, spdnet_margin_gradient
        from utilities.spdnet_rank_two_optimization import (
            SpdnetRankTwoProblem, spdnet_rank_two_flip_distance, spdnet_rank_two_flip_distance_gradient,
        )

        for C, target in self.cases:
            problem = SpdnetRankTwoProblem(self.model, C, target)
            U, angle, _ = gradient_plane(spdnet_margin_gradient(self.model, C, target))
            result = descend_on_rank_two(
                lambda U, angle: spdnet_rank_two_flip_distance(problem, U, angle, self.BUDGET),
                lambda U, angle, distance: spdnet_rank_two_flip_distance_gradient(
                    problem, U, angle, distance),
                U, angle, max_iterations=10)
            self.assertTrue(result["success"])
            self.assertLessEqual(result["distance"], result["initial_distance"])
            self.assertTrue(np.all(np.diff(result["history"]) <= 0))
            matrix = rank_two_counterfactual(C, result["U"], result["angle"], result["distance"])

            def predict(candidate):
                return int(spdnet_logits(self.model, candidate[None])[0].argmax())

            check = verify_counterfactual(
                C, matrix, target, predict,
                budget=self.BUDGET, expected_rank=2, reported_distance=result["distance"])
            self.assertTrue(check["passed"], check)


if __name__ == "__main__":
    unittest.main()
