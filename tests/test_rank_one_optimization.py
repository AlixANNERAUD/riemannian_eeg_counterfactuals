"""Synthetic checks for the rank-one direction optimisation on the sphere (no EEG data)."""

import unittest

import numpy as np
from pyriemann.classification import MDM

from tests.test_counterfactuals import two_class_dataset
from utilities.counterfactuals import (
    mdm_margin,
    search_target_on_ray,
    tangent_ray,
    whitened_log,
)
from utilities.covariances import is_positive_definite
from utilities.rank_one_optimization import (
    flip_distance_gradient,
    gradient_axis,
    margin_floor,
    optimize_rank_one_direction,
    prepare_rank_one_problem,
    project_on_sphere_tangent,
    rank_one_counterfactual,
    rank_one_flip_distance,
    rank_one_ray_margin,
    rank_one_ray_margin_derivatives,
    retract_on_sphere,
)


def unit_tangent(rng, u):
    """Random unit vector orthogonal to ``u``."""
    vector = project_on_sphere_tangent(u, rng.standard_normal(len(u)))
    return vector / np.linalg.norm(vector)


class SphereTests(unittest.TestCase):
    def test_projection_is_orthogonal_and_retraction_stays_on_sphere(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            u = rng.standard_normal(6)
            u /= np.linalg.norm(u)
            vector = rng.standard_normal(6)
            projected = project_on_sphere_tangent(u, vector)
            self.assertAlmostEqual(float(u @ projected), 0.0, places=12)
            for step in (1e-3, 0.5, 3.0):
                moved = retract_on_sphere(u, step * projected)
                self.assertAlmostEqual(float(np.linalg.norm(moved)), 1.0, places=12)

    def test_projection_is_idempotent(self):
        rng = np.random.default_rng(1)
        u = rng.standard_normal(5)
        u /= np.linalg.norm(u)
        once = project_on_sphere_tangent(u, rng.standard_normal(5))
        np.testing.assert_allclose(project_on_sphere_tangent(u, once), once, atol=1e-14)


class RankOneOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = two_class_dataset()
        cls.model = MDM(metric='riemann').fit(cls.X, cls.y)
        predictions = cls.model.predict(cls.X)
        correct = np.flatnonzero(predictions == cls.y)
        cls.cases = []
        for index in correct[:: max(1, len(correct) // 6)]:
            initial = predictions[index]
            target = 'b' if initial == 'a' else 'a'
            C = cls.X[index]
            target_position = list(cls.model.classes_).index(target)
            budget = float(np.linalg.norm(whitened_log(C, cls.model.covmeans_[target_position])))
            cls.cases.append((C, target, budget))

    def test_closed_form_margin_matches_model(self):
        rng = np.random.default_rng(2)
        for C, target, _ in self.cases[:3]:
            problem = prepare_rank_one_problem(self.model, C, target)
            u = rng.standard_normal(len(C))
            u /= np.linalg.norm(u)
            for sign in (1, -1):
                for r in (0.0, 0.4, 1.3):
                    expected = mdm_margin(self.model, rank_one_counterfactual(C, u, sign, r), target)
                    self.assertAlmostEqual(
                        rank_one_ray_margin(problem, u, sign, r), expected, places=9,
                    )

    def test_margin_derivatives_match_finite_differences(self):
        rng = np.random.default_rng(3)
        h = 1e-6
        for C, target, _ in self.cases[:3]:
            problem = prepare_rank_one_problem(self.model, C, target)
            u = rng.standard_normal(len(C))
            u /= np.linalg.norm(u)
            for sign in (1, -1):
                r = 0.7
                _, gradient_u, derivative_r = rank_one_ray_margin_derivatives(problem, u, sign, r)
                numeric_r = (
                    rank_one_ray_margin(problem, u, sign, r + h)
                    - rank_one_ray_margin(problem, u, sign, r - h)
                ) / (2 * h)
                self.assertAlmostEqual(derivative_r, numeric_r, places=6)
                xi = unit_tangent(rng, u)
                numeric_u = (
                    rank_one_ray_margin(problem, retract_on_sphere(u, h * xi), sign, r)
                    - rank_one_ray_margin(problem, retract_on_sphere(u, -h * xi), sign, r)
                ) / (2 * h)
                self.assertAlmostEqual(float(gradient_u @ xi), numeric_u, places=6)

    def test_flip_distance_matches_existing_ray_search(self):
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            u, sign = gradient_axis(self.model, C, target)
            fast = rank_one_flip_distance(problem, u, sign, budget)
            existing = search_target_on_ray(
                self.model, C, sign * np.outer(u, u), target, budget,
            )
            self.assertEqual(fast['success'], existing['success'])
            if fast['success']:
                self.assertAlmostEqual(fast['distance'], existing['distance'], delta=2e-6)
            else:
                self.assertEqual(fast['distance'], np.inf)

    def test_flip_distance_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(4)
        h = 1e-4
        settings = dict(tolerance=1e-13)
        checked = 0
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            u, sign = gradient_axis(self.model, C, target)
            found = rank_one_flip_distance(problem, u, sign, budget, **settings)
            if not found['success']:
                continue
            gradient, derivative_r = flip_distance_gradient(problem, u, sign, found['distance'])
            self.assertGreater(derivative_r, 0)
            self.assertAlmostEqual(float(gradient @ u), 0.0, places=10)
            for _ in range(2):
                xi = unit_tangent(rng, u)
                forward = rank_one_flip_distance(
                    problem, retract_on_sphere(u, h * xi), sign, budget, **settings)
                backward = rank_one_flip_distance(
                    problem, retract_on_sphere(u, -h * xi), sign, budget, **settings)
                numeric = (forward['distance'] - backward['distance']) / (2 * h)
                self.assertAlmostEqual(float(gradient @ xi), numeric, delta=1e-5 + 1e-3 * abs(numeric))
            checked += 1
        self.assertGreater(checked, 0)

    def test_optimisation_is_never_worse_and_gives_a_valid_counterfactual(self):
        checked = 0
        for C, target, budget in self.cases:
            result = optimize_rank_one_direction(self.model, C, target, budget, max_iterations=15)
            if not result['success']:
                self.assertEqual(result['iterations'], 0)
                continue
            self.assertLessEqual(result['distance'], result['initial_distance'])
            self.assertTrue(np.all(np.diff(result['history']) <= 0))
            self.assertAlmostEqual(float(np.linalg.norm(result['u'])), 1.0, places=12)
            matrix = rank_one_counterfactual(C, result['u'], result['sign'], result['distance'])
            self.assertTrue(is_positive_definite(matrix))
            self.assertEqual(self.model.predict(matrix[None])[0], target)
            self.assertGreater(mdm_margin(self.model, matrix, target), 0)
            self.assertEqual(np.linalg.matrix_rank(matrix - C, tol=1e-9 * np.linalg.norm(C, 2)), 1)
            self.assertGreaterEqual(result['distance'], margin_floor(self.model, C, target))
            checked += 1
        self.assertGreater(checked, 0)

    def test_optimisation_improves_a_poor_start(self):
        # A start far from the gradient axis leaves room for improvement.
        rng = np.random.default_rng(5)
        improved = 0
        for C, target, budget in self.cases:
            u_gradient, sign = gradient_axis(self.model, C, target)
            start = retract_on_sphere(u_gradient, 0.4 * unit_tangent(rng, u_gradient))
            result = optimize_rank_one_direction(
                self.model, C, target, budget, initial_u=start, initial_sign=sign, max_iterations=20,
            )
            if result['success'] and result['distance'] < result['initial_distance'] - 1e-4:
                improved += 1
        self.assertGreater(improved, 0)

    def test_minimum_margin_is_reached(self):
        checked = 0
        for C, target, budget in self.cases[:3]:
            kappa = 0.05
            result = optimize_rank_one_direction(
                self.model, C, target, budget, max_iterations=5, minimum_margin=kappa,
            )
            if not result['success']:
                continue
            matrix = rank_one_counterfactual(C, result['u'], result['sign'], result['distance'])
            self.assertGreater(mdm_margin(self.model, matrix, target), kappa)
            self.assertGreaterEqual(
                result['distance'], margin_floor(self.model, C, target, minimum_margin=kappa),
            )
            checked += 1
        self.assertGreater(checked, 0)

    def test_opposite_vector_gives_the_same_ray(self):
        # The ray depends on u only through u uᵀ: u and -u give the same margin and the
        # same flip distance, and the Riemannian gradient of r* changes sign.
        checked = 0
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            u, sign = gradient_axis(self.model, C, target)
            for r in (0.0, 0.3, 0.9):
                self.assertAlmostEqual(
                    rank_one_ray_margin(problem, u, sign, r),
                    rank_one_ray_margin(problem, -u, sign, r), places=12,
                )
            found = rank_one_flip_distance(problem, u, sign, budget)
            found_opposite = rank_one_flip_distance(problem, -u, sign, budget)
            self.assertEqual(found['success'], found_opposite['success'])
            if not found['success']:
                continue
            self.assertEqual(found['distance'], found_opposite['distance'])
            gradient, _ = flip_distance_gradient(problem, u, sign, found['distance'])
            gradient_opposite, _ = flip_distance_gradient(problem, -u, sign, found['distance'])
            np.testing.assert_allclose(gradient_opposite, -gradient, atol=1e-12)
            checked += 1
        self.assertGreater(checked, 0)

    def test_negative_sign_flip_distance_and_optimisation(self):
        # The gradient axis fixes the sign; here both signs are forced on random axes,
        # with a larger budget so that some rays flip.
        rng = np.random.default_rng(6)
        h = 1e-4
        settings = dict(tolerance=1e-13)
        checked_signs = set()
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            for _ in range(4):
                u = rng.standard_normal(len(C))
                u /= np.linalg.norm(u)
                for sign in (1, -1):
                    found = rank_one_flip_distance(problem, u, sign, 3 * budget, **settings)
                    if not found['success']:
                        continue
                    gradient, derivative_r = flip_distance_gradient(problem, u, sign, found['distance'])
                    if gradient is None:
                        continue
                    xi = unit_tangent(rng, u)
                    forward = rank_one_flip_distance(
                        problem, retract_on_sphere(u, h * xi), sign, 3 * budget, **settings)
                    backward = rank_one_flip_distance(
                        problem, retract_on_sphere(u, -h * xi), sign, 3 * budget, **settings)
                    if not (forward['success'] and backward['success']):
                        continue
                    numeric = (forward['distance'] - backward['distance']) / (2 * h)
                    self.assertAlmostEqual(float(gradient @ xi), numeric, delta=1e-5 + 1e-3 * abs(numeric))
                    result = optimize_rank_one_direction(
                        self.model, C, target, 3 * budget, initial_u=u, initial_sign=sign, max_iterations=5,
                    )
                    self.assertTrue(result['success'])
                    self.assertEqual(result['sign'], sign)
                    self.assertLessEqual(result['distance'], result['initial_distance'])
                    matrix = rank_one_counterfactual(C, result['u'], result['sign'], result['distance'])
                    self.assertEqual(self.model.predict(matrix[None])[0], target)
                    checked_signs.add(sign)
        self.assertEqual(checked_signs, {1, -1})

    def test_initial_failure_is_reported_without_optimisation(self):
        C, target, _ = self.cases[0]
        u, sign = gradient_axis(self.model, C, target)
        result = optimize_rank_one_direction(
            self.model, C, target, 1e-3, initial_u=u, initial_sign=sign,
        )
        self.assertFalse(result['success'])
        self.assertEqual(result['distance'], np.inf)
        self.assertEqual(result['iterations'], 0)

    def test_invalid_inputs_are_rejected(self):
        C, target, budget = self.cases[0]
        problem = prepare_rank_one_problem(self.model, C, target)
        u, _ = gradient_axis(self.model, C, target)
        with self.assertRaises(ValueError):
            rank_one_ray_margin(problem, 2 * u, 1, 0.1)
        with self.assertRaises(ValueError):
            rank_one_ray_margin(problem, u, 0, 0.1)
        with self.assertRaises(ValueError):
            rank_one_flip_distance(problem, u, 1, budget, minimum_margin=-1.0)
        with self.assertRaises(ValueError):
            optimize_rank_one_direction(self.model, C, target, budget, initial_u=u)

    def test_counterfactual_matches_sensor_space_formula(self):
        C, target, _ = self.cases[0]
        u, sign = gradient_axis(self.model, C, target)
        r = 0.6
        matrix = rank_one_counterfactual(C, u, sign, r)
        S = whitened_log(C, matrix)
        np.testing.assert_allclose(S, sign * r * np.outer(u, u), atol=1e-8)
        np.testing.assert_allclose(matrix, tangent_ray(C, sign * np.outer(u, u), r))


if __name__ == '__main__':
    unittest.main()
