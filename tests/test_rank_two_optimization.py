"""Synthetic checks of the rank-two direction optimisation (no EEG data)."""

import unittest

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.distance import distance_riemann

from tests.test_counterfactuals import two_class_dataset
from utilities.counterfactuals import mdm_margin, mdm_margin_gradient, search_target_on_ray, whitened_log
from utilities.rank_one_optimization import prepare_rank_one_problem, rank_one_ray_margin
from utilities.rank_two import rank_two_directions, verify_counterfactual
from utilities.rank_two_optimization import (
    canonical_eigenvalues,
    check_stiefel_point,
    descend_on_rank_two,
    gradient_plane,
    principal_angles,
    project_on_stiefel_tangent,
    rank_two_counterfactual,
    rank_two_direction,
    rank_two_flip_distance,
    rank_two_flip_distance_gradient,
    rank_two_ray_margin,
    rank_two_ray_margin_derivatives,
    retract_on_stiefel,
)


def random_stiefel(rng, n_channels):
    """Random n x 2 matrix with orthonormal columns."""
    matrix, _ = np.linalg.qr(rng.standard_normal((n_channels, 2)))
    return matrix


def unit_stiefel_tangent(rng, U):
    """Random tangent vector of St(n, 2) at ``U``, with Frobenius norm 1."""
    tangent = project_on_stiefel_tangent(U, rng.standard_normal(U.shape))
    return tangent / np.linalg.norm(tangent)


def descend(model, C, target, budget, initial_U, initial_angle, max_iterations):
    """`descend_on_rank_two` on the flip distance of the MDM, with the default search settings."""
    problem = prepare_rank_one_problem(model, C, target)
    return descend_on_rank_two(
        lambda U, angle: rank_two_flip_distance(problem, U, angle, budget),
        lambda U, angle, distance: rank_two_flip_distance_gradient(problem, U, angle, distance),
        initial_U, initial_angle, max_iterations=max_iterations)


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


class StiefelTests(unittest.TestCase):
    def test_projection_gives_a_tangent_vector_and_is_idempotent(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            U = random_stiefel(rng, 6)
            tangent = project_on_stiefel_tangent(U, rng.standard_normal((6, 2)))
            inner = U.T @ tangent
            np.testing.assert_allclose(inner + inner.T, np.zeros((2, 2)), atol=1e-13)
            np.testing.assert_allclose(project_on_stiefel_tangent(U, tangent), tangent, atol=1e-13)

    def test_retraction_stays_on_the_manifold(self):
        rng = np.random.default_rng(1)
        U = random_stiefel(rng, 6)
        for step in (1e-3, 0.5, 3.0):
            moved = retract_on_stiefel(U, step * unit_stiefel_tangent(rng, U))
            np.testing.assert_allclose(moved.T @ moved, np.eye(2), atol=1e-12)
            check_stiefel_point(moved, 6)

    def test_retraction_is_the_identity_at_zero_and_has_the_right_first_order(self):
        rng = np.random.default_rng(2)
        U = random_stiefel(rng, 6)
        np.testing.assert_allclose(retract_on_stiefel(U, np.zeros_like(U)), U, atol=1e-14)
        tangent = unit_stiefel_tangent(rng, U)
        for t in (1e-3, 1e-4):
            difference = (retract_on_stiefel(U, t * tangent) - U) / t - tangent
            # The polar retraction is a second-order approximation of the geodesic step.
            self.assertLess(np.linalg.norm(difference), 2 * t)

    def test_retraction_is_equivariant_under_a_change_of_basis_of_the_plane(self):
        rng = np.random.default_rng(3)
        U = random_stiefel(rng, 6)
        tangent = 0.4 * unit_stiefel_tangent(rng, U)
        for Q in (rotation(0.7), np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])):
            np.testing.assert_allclose(
                retract_on_stiefel(U @ Q, tangent @ Q), retract_on_stiefel(U, tangent) @ Q, atol=1e-12)

    def test_retraction_rejects_a_step_that_collapses_the_plane(self):
        U = np.eye(4)[:, :2]
        with self.assertRaises(ValueError):
            retract_on_stiefel(U, -U)

    def test_principal_angles(self):
        rng = np.random.default_rng(4)
        U = random_stiefel(rng, 6)
        np.testing.assert_allclose(principal_angles(U, U @ rotation(1.1)), [0, 0], atol=1e-7)
        first = np.eye(6)[:, :2]
        second = np.eye(6)[:, [0, 2]]
        np.testing.assert_allclose(principal_angles(first, second), [0, np.pi / 2], atol=1e-7)

    def test_direction_norm_rank_and_eigenvalues(self):
        rng = np.random.default_rng(5)
        U = random_stiefel(rng, 6)
        for angle in (0.3, 2.0, -1.2):
            direction = rank_two_direction(U, angle)
            self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=12)
            eigenvalues = np.sort(np.linalg.eigvalsh(direction))
            expected = np.sort([np.cos(angle), np.sin(angle), 0, 0, 0, 0])
            np.testing.assert_allclose(eigenvalues, expected, atol=1e-12)
            large, small = canonical_eigenvalues(angle)
            self.assertGreaterEqual(abs(large), abs(small))
            self.assertAlmostEqual(large**2 + small**2, 1.0, places=12)

    def test_direction_is_invariant_under_the_symmetries_of_the_parametrisation(self):
        rng = np.random.default_rng(6)
        U = random_stiefel(rng, 6)
        angle = 0.4
        swapped = U[:, ::-1]
        reference = rank_two_direction(U, angle)
        np.testing.assert_allclose(rank_two_direction(swapped, np.pi / 2 - angle), reference, atol=1e-12)
        np.testing.assert_allclose(rank_two_direction(U * [1, -1], angle), rank_two_direction(U, angle),
                                   atol=1e-12)
        # Equal eigenvalues of equal signs: only the plane matters.
        np.testing.assert_allclose(rank_two_direction(U @ rotation(0.9), np.pi / 4),
                                   rank_two_direction(U, np.pi / 4), atol=1e-12)
        # Opposite signs: a turn inside the plane changes the direction.
        turned = rank_two_direction(U @ rotation(0.9), 3 * np.pi / 4)
        self.assertGreater(np.abs(turned - rank_two_direction(U, 3 * np.pi / 4)).max(), 0.1)

    def test_gradient_plane_gives_the_rank_two_direction_of_the_gradient(self):
        rng = np.random.default_rng(7)
        A = rng.standard_normal((6, 6))
        gradient = (A + A.T) / 2
        U, angle, eigenvalues = gradient_plane(gradient)
        directions, _ = rank_two_directions(gradient)
        expected = directions["rank_two"] / np.linalg.norm(directions["rank_two"])
        np.testing.assert_allclose(rank_two_direction(U, angle), expected, atol=1e-12)
        self.assertGreaterEqual(abs(eigenvalues[0]), abs(eigenvalues[1]))


class MdmRankTwoOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = two_class_dataset()
        cls.model = MDM(metric="riemann").fit(cls.X, cls.y)
        predictions = cls.model.predict(cls.X)
        correct = np.flatnonzero(predictions == cls.y)
        cls.cases = []
        for index in correct[:: max(1, len(correct) // 6)]:
            target = "b" if predictions[index] == "a" else "a"
            C = cls.X[index]
            target_position = list(cls.model.classes_).index(target)
            budget = float(np.linalg.norm(whitened_log(C, cls.model.covmeans_[target_position])))
            cls.cases.append((C, target, budget))

    def test_closed_form_margin_matches_the_model(self):
        rng = np.random.default_rng(10)
        for C, target, _ in self.cases[:3]:
            problem = prepare_rank_one_problem(self.model, C, target)
            U = random_stiefel(rng, len(C))
            for angle in (0.3, 2.4, -2.0):
                for distance in (0.0, 0.4, 1.3):
                    expected = mdm_margin(self.model, rank_two_counterfactual(C, U, angle, distance), target)
                    fast = rank_two_ray_margin(problem, U, angle, distance)
                    self.assertAlmostEqual(fast, expected, places=9)

    def test_angle_zero_is_the_rank_one_ray(self):
        rng = np.random.default_rng(11)
        C, target, _ = self.cases[0]
        problem = prepare_rank_one_problem(self.model, C, target)
        U = random_stiefel(rng, len(C))
        for distance in (0.2, 0.9):
            self.assertAlmostEqual(rank_two_ray_margin(problem, U, 0.0, distance),
                                   rank_one_ray_margin(problem, U[:, 0], 1, distance), places=12)
            self.assertAlmostEqual(rank_two_ray_margin(problem, U, np.pi, distance),
                                   rank_one_ray_margin(problem, U[:, 0], -1, distance), places=12)

    def test_margin_derivatives_match_finite_differences(self):
        rng = np.random.default_rng(12)
        h = 1e-6
        for C, target, _ in self.cases[:3]:
            problem = prepare_rank_one_problem(self.model, C, target)
            U = random_stiefel(rng, len(C))
            for angle in (0.5, 2.6, -1.9):
                r = 0.7
                derivatives = rank_two_ray_margin_derivatives(problem, U, angle, r)
                margin = rank_two_ray_margin(problem, U, angle, r)
                self.assertAlmostEqual(derivatives["margin"], margin, places=12)
                numeric_r = (rank_two_ray_margin(problem, U, angle, r + h)
                             - rank_two_ray_margin(problem, U, angle, r - h)) / (2 * h)
                self.assertAlmostEqual(derivatives["derivative_distance"], numeric_r, places=6)
                numeric_angle = (rank_two_ray_margin(problem, U, angle + h, r)
                                 - rank_two_ray_margin(problem, U, angle - h, r)) / (2 * h)
                self.assertAlmostEqual(derivatives["derivative_angle"], numeric_angle, places=6)
                # Any direction of R^(n x 2), not only tangent ones: the margin is defined there too.
                direction = rng.standard_normal(U.shape)
                numeric_U = (rank_two_ray_margin(problem, retract_on_stiefel(U, h * direction), angle, r)
                             - rank_two_ray_margin(problem, retract_on_stiefel(U, -h * direction), angle, r)
                             ) / (2 * h)
                tangent = project_on_stiefel_tangent(U, direction)
                exact_U = float(np.sum(derivatives["gradient_U"] * tangent))
                self.assertAlmostEqual(exact_U, numeric_U, places=6)

    def test_flip_distance_matches_the_existing_ray_search(self):
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            U, angle, _ = gradient_plane(mdm_margin_gradient(self.model, C, target))
            fast = rank_two_flip_distance(problem, U, angle, budget)
            existing = search_target_on_ray(self.model, C, rank_two_direction(U, angle), target, budget)
            self.assertEqual(fast["success"], existing["success"])
            if fast["success"]:
                self.assertAlmostEqual(fast["distance"], existing["distance"], delta=2e-6)
            else:
                self.assertEqual(fast["distance"], np.inf)

    def test_flip_distance_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(13)
        h = 1e-4
        settings = dict(tolerance=1e-13)
        checked = 0
        for C, target, budget in self.cases:
            problem = prepare_rank_one_problem(self.model, C, target)
            U, angle, _ = gradient_plane(mdm_margin_gradient(self.model, C, target))
            found = rank_two_flip_distance(problem, U, angle, budget, **settings)
            if not found["success"]:
                continue
            gradient_U, gradient_angle, slope = rank_two_flip_distance_gradient(
                problem, U, angle, found["distance"])
            self.assertGreater(slope, 0)
            inner = U.T @ gradient_U
            np.testing.assert_allclose(inner + inner.T, np.zeros((2, 2)), atol=1e-10)
            forward = rank_two_flip_distance(problem, U, angle + h, budget, **settings)
            backward = rank_two_flip_distance(problem, U, angle - h, budget, **settings)
            numeric = (forward["distance"] - backward["distance"]) / (2 * h)
            self.assertAlmostEqual(gradient_angle, numeric, delta=1e-5 + 1e-3 * abs(numeric))
            for _ in range(2):
                tangent = unit_stiefel_tangent(rng, U)
                forward = rank_two_flip_distance(problem, retract_on_stiefel(U, h * tangent), angle, budget,
                                                 **settings)
                backward = rank_two_flip_distance(problem, retract_on_stiefel(U, -h * tangent), angle, budget,
                                                  **settings)
                numeric = (forward["distance"] - backward["distance"]) / (2 * h)
                self.assertAlmostEqual(float(np.sum(gradient_U * tangent)), numeric,
                                       delta=1e-5 + 1e-3 * abs(numeric))
            checked += 1
        self.assertGreater(checked, 0)

    def test_equal_eigenvalues_give_no_gradient_inside_the_plane(self):
        rng = np.random.default_rng(14)
        C, target, _ = self.cases[0]
        problem = prepare_rank_one_problem(self.model, C, target)
        U = random_stiefel(rng, len(C))
        angle = np.pi / 4
        for distance in (0.3, 1.0):
            reference = rank_two_ray_margin(problem, U, angle, distance)
            turned = rank_two_ray_margin(problem, U @ rotation(0.8), angle, distance)
            self.assertAlmostEqual(turned, reference, places=12)
            gradient = rank_two_ray_margin_derivatives(problem, U, angle, distance)["gradient_U"]
            inner = U.T @ gradient
            # The part of the gradient along U Ω (Ω skew-symmetric) is the skew part of Uᵀ Z.
            np.testing.assert_allclose(inner - inner.T, np.zeros((2, 2)), atol=1e-12)

    def test_optimisation_is_never_worse_and_gives_a_valid_counterfactual(self):
        checked = 0
        for C, target, budget in self.cases:
            U, angle, _ = gradient_plane(mdm_margin_gradient(self.model, C, target))
            result = descend(self.model, C, target, budget, U, angle, max_iterations=15)
            if not result["success"]:
                self.assertEqual(result["iterations"], 0)
                continue
            self.assertLessEqual(result["distance"], result["initial_distance"])
            self.assertTrue(np.all(np.diff(result["history"]) <= 0))
            check_stiefel_point(result["U"], len(C))
            matrix = rank_two_counterfactual(C, result["U"], result["angle"], result["distance"])
            check = verify_counterfactual(
                C, matrix, target, lambda candidate: self.model.predict(candidate[None])[0], budget=budget,
                expected_rank=2, reported_distance=result["distance"])
            self.assertTrue(check["passed"], check)
            self.assertAlmostEqual(distance_riemann(C, matrix), result["distance"], places=8)
            checked += 1
        self.assertGreater(checked, 0)

    def test_optimisation_improves_a_poor_start(self):
        rng = np.random.default_rng(15)
        improved = 0
        for C, target, budget in self.cases:
            U, angle, _ = gradient_plane(mdm_margin_gradient(self.model, C, target))
            start = retract_on_stiefel(U, 0.4 * unit_stiefel_tangent(rng, U))
            result = descend(self.model, C, target, budget, start, angle + 0.3, max_iterations=20)
            if result["success"] and result["distance"] < result["initial_distance"] - 1e-4:
                improved += 1
        self.assertGreater(improved, 0)


if __name__ == "__main__":
    unittest.main()
