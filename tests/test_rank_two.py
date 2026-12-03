"""Synthetic checks for the rank-two counterfactual helpers (no EEG data)."""

import unittest

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.base import invsqrtm, sqrtm
from pyriemann.geometry.distance import distance_riemann

from utilities.counterfactuals import (
    dominant_rank_one,
    mdm_margin_gradient,
    search_target_on_ray,
    tangent_ray,
    whitened_log,
)
from utilities.rank_two import (
    RANK_TWO_DIRECTIONS,
    compare_rank_two_directions,
    first_order_slopes,
    match_reference_axis,
    normalised_profiles,
    rank_two_directions,
    rank_two_power_factors,
    ratio_with_failures,
    signed_axes,
    slopes_from_eigenvalues,
    top_electrodes,
    verify_counterfactual,
)


def random_spd(rng, n_channels, scale=1.0):
    A = rng.standard_normal((n_channels, 2 * n_channels))
    return scale * (A @ A.T / (2 * n_channels) + 0.1 * np.eye(n_channels))


def two_class_dataset(seed=0, n_per_class=30, n_channels=5):
    """Two classes whose covariances differ in the variance of the first channels."""
    rng = np.random.default_rng(seed)
    gain = np.ones(n_channels)
    gain[:2] = 3.0
    class_1 = [random_spd(rng, n_channels) for _ in range(n_per_class)]
    class_2 = [np.diag(gain) @ random_spd(rng, n_channels) @ np.diag(gain) for _ in range(n_per_class)]
    X = np.stack(class_1 + class_2)
    y = np.array(["a"] * n_per_class + ["b"] * n_per_class)
    return X, y


def random_orthogonal_pair(rng, size):
    q, _ = np.linalg.qr(rng.standard_normal((size, size)))
    return q[:, 0], q[:, 1]


class AxesTests(unittest.TestCase):
    def test_axes_are_sorted_by_decreasing_magnitude(self):
        gradient = np.diag([0.5, -3.0, 1.0, 2.0])
        eigenvalues, vectors = signed_axes(gradient)
        np.testing.assert_allclose(eigenvalues, [-3.0, 2.0, 1.0, 0.5])
        np.testing.assert_allclose(vectors @ np.diag(eigenvalues) @ vectors.T, gradient, atol=1e-12)

    def test_axes_reject_a_non_symmetric_matrix(self):
        with self.assertRaises(ValueError):
            signed_axes(np.array([[0.0, 1.0], [0.0, 0.0]]))

    def test_directions_of_a_known_gradient(self):
        gradient = np.diag([0.1, -3.0, 2.0, 0.5])
        directions, axes = rank_two_directions(gradient)
        np.testing.assert_allclose(directions["first_axis"], np.diag([0, -3.0, 0, 0]), atol=1e-12)
        np.testing.assert_allclose(directions["second_axis"], np.diag([0, 0, 2.0, 0]), atol=1e-12)
        np.testing.assert_allclose(directions["rank_two"], np.diag([0, -3.0, 2.0, 0]), atol=1e-12)
        np.testing.assert_allclose(directions["gradient"], gradient)
        self.assertEqual(np.linalg.matrix_rank(directions["rank_two"]), 2)
        self.assertAlmostEqual(abs(axes["first_axis"][1]), 1.0)
        self.assertAlmostEqual(abs(axes["second_axis"][2]), 1.0)
        self.assertEqual(set(directions), set(RANK_TWO_DIRECTIONS))

    def test_rank_two_is_the_projection_of_the_gradient_on_the_plane(self):
        rng = np.random.default_rng(2)
        H = rng.standard_normal((6, 6))
        gradient = H + H.T
        directions, axes = rank_two_directions(gradient)
        plane = np.stack([axes["first_axis"], axes["second_axis"]], axis=1)
        projector = plane @ plane.T
        np.testing.assert_allclose(projector @ gradient @ projector, directions["rank_two"], atol=1e-10)

    def test_first_order_slopes(self):
        gradient = np.diag([0.1, -3.0, 2.0, 0.5])
        slopes = first_order_slopes(gradient)
        self.assertAlmostEqual(slopes["first_axis"], 3.0)
        self.assertAlmostEqual(slopes["second_axis"], 2.0)
        self.assertAlmostEqual(slopes["rank_two"], np.hypot(3.0, 2.0))
        self.assertAlmostEqual(slopes["gradient"], np.linalg.norm(gradient))

    def test_rank_two_direction_agrees_with_the_rank_one_helper(self):
        rng = np.random.default_rng(3)
        H = rng.standard_normal((5, 5))
        gradient = H + H.T
        eigenvalue, _, rank_one = dominant_rank_one(gradient)
        directions, axes = rank_two_directions(gradient)
        np.testing.assert_allclose(directions["first_axis"], rank_one, atol=1e-12)
        self.assertEqual(axes["eigenvalues"][0], eigenvalue)

    def test_slopes_from_eigenvalues_match_the_scalar_product_definition(self):
        rng = np.random.default_rng(8)
        H = rng.standard_normal((6, 6))
        gradient = H + H.T
        directions, axes = rank_two_directions(gradient)
        slopes = slopes_from_eigenvalues(axes["eigenvalues"])
        for name, direction in directions.items():
            expected = np.sum(gradient * direction) / np.linalg.norm(direction)
            self.assertAlmostEqual(slopes[name], expected, places=10)

    def test_directions_agree_with_the_cluster_sweep_script(self):
        from scripts.sweeps import spdnet_rank_two as sweep

        rng = np.random.default_rng(9)
        for size in (4, 7, 22):
            H = rng.standard_normal((size, size))
            gradient = H + H.T
            directions, axes = rank_two_directions(gradient)
            sweep_directions, sweep_axes = sweep.rank_two_directions(gradient)
            self.assertEqual(set(directions), set(sweep_directions))
            self.assertEqual(sweep.RANK_TWO_DIRECTIONS, RANK_TWO_DIRECTIONS)
            for name in RANK_TWO_DIRECTIONS:
                np.testing.assert_allclose(directions[name], sweep_directions[name], atol=1e-12)
            np.testing.assert_allclose(axes["eigenvalues"], sweep_axes["eigenvalues"], atol=1e-12)
            for key in ("first_axis", "second_axis"):
                np.testing.assert_allclose(
                    np.outer(axes[key], axes[key]), np.outer(sweep_axes[key], sweep_axes[key]), atol=1e-10)
            slopes = first_order_slopes(gradient)
            self.assertAlmostEqual(slopes["gradient"], np.linalg.norm(gradient))
            self.assertAlmostEqual(slopes["first_axis"], abs(sweep_axes["eigenvalues"][0]))
            self.assertAlmostEqual(slopes["second_axis"], abs(sweep_axes["eigenvalues"][1]))
            self.assertAlmostEqual(
                slopes["rank_two"], np.hypot(sweep_axes["eigenvalues"][0], sweep_axes["eigenvalues"][1]))

    def test_rank_two_has_the_largest_slope_among_rank_two_directions(self):
        # Eckart-Young: no symmetric matrix of rank at most two has a larger <G, D> / ||D||.
        rng = np.random.default_rng(10)
        H = rng.standard_normal((6, 6))
        gradient = H + H.T
        best = first_order_slopes(gradient)["rank_two"]
        for _ in range(200):
            basis = np.linalg.qr(rng.standard_normal((6, 2)))[0]
            weights = rng.standard_normal(2)
            direction = basis @ np.diag(weights) @ basis.T
            slope = np.sum(gradient * direction) / np.linalg.norm(direction)
            self.assertLessEqual(slope, best + 1e-10)


class RayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.C = random_spd(rng, 6)
        H = rng.standard_normal((6, 6))
        self.gradient = H + H.T

    def test_rank_two_ray_is_at_the_requested_airm_distance(self):
        directions, _ = rank_two_directions(self.gradient)
        for radius in (0.2, 1.0, 2.5):
            moved = tangent_ray(self.C, directions["rank_two"], radius)
            self.assertAlmostEqual(distance_riemann(self.C, moved), radius, places=8)

    def test_rank_two_ray_changes_two_signal_powers_and_keeps_rank_two(self):
        directions, axes = rank_two_directions(self.gradient)
        radius = 1.3
        moved = tangent_ray(self.C, directions["rank_two"], radius)
        change_rank = np.linalg.matrix_rank(moved - self.C, tol=1e-10 * np.linalg.norm(self.C, 2))
        self.assertEqual(change_rank, 2)
        factors = rank_two_power_factors(axes["eigenvalues"], radius)
        for axis, factor in zip((axes["first_axis"], axes["second_axis"]), factors):
            filter_weights = invsqrtm(self.C) @ axis
            before = filter_weights @ self.C @ filter_weights
            after = filter_weights @ moved @ filter_weights
            self.assertAlmostEqual(before, 1.0, places=9)
            self.assertAlmostEqual(after / before, factor, places=8)

    def test_signed_factors_follow_the_eigenvalue_signs(self):
        factors = rank_two_power_factors(np.array([-3.0, 2.0, 0.1]), 1.0)
        self.assertLess(factors[0], 1.0)
        self.assertGreater(factors[1], 1.0)
        self.assertAlmostEqual(np.log(factors[0]) ** 2 + np.log(factors[1]) ** 2, 1.0)

    def test_power_factors_reject_two_zero_eigenvalues(self):
        with self.assertRaises(ValueError):
            rank_two_power_factors(np.array([0.0, 0.0, 0.0]), 1.0)


class RatioTests(unittest.TestCase):
    def test_failures_are_infinite_distances(self):
        numerator = np.array([1.0, np.nan, 2.0, np.nan])
        denominator = np.array([2.0, 2.0, np.nan, np.nan])
        ratio = ratio_with_failures(numerator, denominator)
        self.assertAlmostEqual(ratio[0], 0.5)
        self.assertTrue(np.isposinf(ratio[1]))
        self.assertEqual(ratio[2], 0.0)
        self.assertTrue(np.isnan(ratio[3]))


class MatchTests(unittest.TestCase):
    def test_matching_axis_and_sign(self):
        rng = np.random.default_rng(5)
        first, second = random_orthogonal_pair(rng, 6)
        axes = {"eigenvalues": np.array([2.0, -1.5, 0.1]), "first_axis": first, "second_axis": second}
        # Reference close to the second axis, with a negative eigenvalue: same sign as the second axis.
        match = match_reference_axis(axes, -second, -0.7)
        self.assertEqual(match["matching_axis"], 2)
        self.assertTrue(match["matching_axis_same_sign"])
        self.assertFalse(match["first_axis_same_sign"])
        self.assertAlmostEqual(match["cosine_second_axis"], 1.0)
        self.assertAlmostEqual(match["cosine_first_axis"], 0.0, places=10)
        self.assertAlmostEqual(match["cosine_plane"], 1.0)
        # Positive reference eigenvalue: the first axis has the sign, but the second axis matches.
        match = match_reference_axis(axes, second, 0.7)
        self.assertEqual(match["matching_axis"], 2)
        self.assertFalse(match["matching_axis_same_sign"])
        self.assertTrue(match["first_axis_same_sign"])

    def test_plane_cosine_of_an_axis_between_the_two(self):
        rng = np.random.default_rng(6)
        first, second = random_orthogonal_pair(rng, 5)
        axes = {"eigenvalues": np.array([1.0, 0.5]), "first_axis": first, "second_axis": second}
        reference = (first + second) / np.sqrt(2)
        match = match_reference_axis(axes, reference, 1.0)
        self.assertAlmostEqual(match["cosine_plane"], 1.0)
        self.assertAlmostEqual(match["cosine_first_axis"], 1 / np.sqrt(2))


class ProfileTests(unittest.TestCase):
    def test_profiles_sum_to_one_and_use_pattern_and_filter(self):
        rng = np.random.default_rng(7)
        C = random_spd(rng, 5)
        axis = rng.standard_normal(5)
        axis /= np.linalg.norm(axis)
        pattern, filter_weights = normalised_profiles(C, axis)
        self.assertAlmostEqual(pattern.sum(), 1.0)
        self.assertAlmostEqual(filter_weights.sum(), 1.0)
        expected = (sqrtm(C) @ axis) ** 2
        np.testing.assert_allclose(pattern, expected / expected.sum())

    def test_top_electrodes(self):
        names, share = top_electrodes([0.1, 0.5, 0.05, 0.3, 0.05], ["a", "b", "c", "d", "e"], count=2)
        self.assertEqual(names, ["b", "d"])
        self.assertAlmostEqual(share, 0.8)


class LinearMarginTests(unittest.TestCase):
    """A margin that grows linearly along every ray gives the first-order ratio exactly."""

    def test_flip_ratio_is_the_ratio_of_the_slopes(self):
        rng = np.random.default_rng(11)
        size = 6
        C = random_spd(rng, size)
        H = rng.standard_normal((size, size))
        gradient = H + H.T
        initial_margin = -2.0
        budget = 5.0

        def margin(matrix):
            # Linear in the whitened logarithm: the margin along a unit-speed ray is
            # initial_margin + r * <G, D> / ||D||.
            return initial_margin + float(np.sum(gradient * whitened_log(C, matrix)))

        def search(matrix, direction, target, maximum):
            lower, upper = 0.0, maximum
            if margin(tangent_ray(matrix, direction, upper)) <= 0:
                return {"success": False, "distance": None, "margin": None}
            while upper - lower > 1e-12:
                middle = (lower + upper) / 2
                if margin(tangent_ray(matrix, direction, middle)) > 0:
                    upper = middle
                else:
                    lower = middle
            return {"success": True, "distance": upper, "margin": margin(tangent_ray(matrix, direction, upper))}

        rows = compare_rank_two_directions([C], [1], [budget], [gradient], search)
        row = rows[0]
        self.assertEqual(row["status"], "ok", row["error"])
        ratio = ratio_with_failures([row["rank_two_distance"]], [row["first_axis_distance"]])[0]
        first, second = row["first_eigenvalue"], row["second_eigenvalue"]
        self.assertAlmostEqual(ratio, abs(first) / np.hypot(first, second), places=8)
        for name in RANK_TWO_DIRECTIONS:
            self.assertAlmostEqual(row[f"{name}_distance"], -initial_margin / row[f"{name}_slope"], places=8)
            self.assertGreater(row[f"{name}_margin"], 0)
            self.assertLess(row[f"{name}_margin"], 1e-9)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y = two_class_dataset()
        cls.model = MDM(metric="riemann").fit(X, y)
        cls.X, cls.y = X, y
        predictions = cls.model.predict(X)
        cls.indices = [int(i) for i in np.flatnonzero(predictions == y)[::12]]

    def _inputs(self):
        matrices, targets, budgets, gradients = [], [], [], []
        for index in self.indices:
            C = self.X[index]
            initial = self.model.predict(C[None])[0]
            target = self.model.classes_[self.model.classes_ != initial][0]
            centre = self.model.covmeans_[list(self.model.classes_).index(target)]
            matrices.append(C)
            targets.append(target)
            budgets.append(float(np.linalg.norm(whitened_log(C, centre))))
            gradients.append(mdm_margin_gradient(self.model, C, target))
        return matrices, targets, budgets, gradients

    def test_rows_have_all_columns_and_the_distances_flip_the_model(self):
        matrices, targets, budgets, gradients = self._inputs()

        def search(C, direction, target, budget):
            return search_target_on_ray(self.model, C, direction, target, budget, grid_size=33)

        rows = compare_rank_two_directions(matrices, targets, budgets, gradients, search, trial_indices=self.indices)
        self.assertEqual(len(rows), len(self.indices))
        for row, C, target, gradient in zip(rows, matrices, targets, gradients):
            self.assertEqual(row["status"], "ok")
            directions, axes = rank_two_directions(gradient)
            self.assertAlmostEqual(row["first_eigenvalue"], axes["eigenvalues"][0])
            for name in RANK_TWO_DIRECTIONS:
                self.assertIn(f"{name}_slope", row)
                if row[f"{name}_success"]:
                    moved = tangent_ray(C, directions[name], row[f"{name}_distance"])
                    self.assertEqual(self.model.predict(moved[None])[0], target)
                    self.assertLessEqual(row[f"{name}_distance"], row["budget"] + 1e-9)
                else:
                    self.assertTrue(np.isnan(row[f"{name}_distance"]))
        self.assertTrue(any(row["rank_two_success"] for row in rows))

    def test_a_failing_search_gives_an_error_row_and_the_others_continue(self):
        matrices, targets, budgets, gradients = self._inputs()
        calls = {"count": 0}

        def search(C, direction, target, budget):
            calls["count"] += 1
            if calls["count"] == 1:
                raise ValueError("synthetic failure")
            return {"success": False, "distance": None}

        rows = compare_rank_two_directions(matrices, targets, budgets, gradients, search)
        self.assertEqual(rows[0]["status"], "error")
        self.assertIn("synthetic failure", rows[0]["error"])
        self.assertTrue(all(row["status"] == "ok" for row in rows[1:]))
        self.assertTrue(all(not row["rank_two_success"] for row in rows))

    def test_an_error_in_the_middle_of_a_trial_resets_every_direction(self):
        matrices, targets, budgets, gradients = self._inputs()
        calls = {"count": 0}

        def search(C, direction, target, budget):
            calls["count"] += 1
            if calls["count"] == 3:
                raise ValueError("synthetic failure")
            return {"success": True, "distance": 0.1, "margin": 1e-7}

        rows = compare_rank_two_directions(matrices, targets, budgets, gradients, search)
        self.assertEqual(rows[0]["status"], "error")
        for name in RANK_TWO_DIRECTIONS:
            self.assertFalse(rows[0][f"{name}_success"])
            self.assertTrue(np.isnan(rows[0][f"{name}_distance"]))
            self.assertTrue(np.isnan(rows[0][f"{name}_margin"]))
        self.assertTrue(rows[1]["rank_two_success"])

    def test_the_margin_of_each_counterfactual_is_stored(self):
        matrices, targets, budgets, gradients = self._inputs()

        def search(C, direction, target, budget):
            return {"success": True, "distance": 0.1, "margin": 2e-7}

        rows = compare_rank_two_directions(matrices[:1], targets[:1], budgets[:1], gradients[:1], search)
        for name in RANK_TWO_DIRECTIONS:
            self.assertEqual(rows[0][f"{name}_margin"], 2e-7)

    def test_trial_indices_of_the_wrong_length_are_rejected(self):
        matrices, targets, budgets, gradients = self._inputs()
        with self.assertRaises(ValueError):
            compare_rank_two_directions(matrices, targets, budgets, gradients, lambda *args: None,
                                        trial_indices=self.indices[:-1])

    def test_inputs_of_different_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            compare_rank_two_directions([np.eye(3)], [0, 1], [1.0], [np.eye(3)], lambda *args: None)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        X, y = two_class_dataset(seed=1)
        self.model = MDM(metric="riemann").fit(X, y)
        self.C = X[int(np.flatnonzero(self.model.predict(X) == y)[0])]
        self.target = self.model.classes_[self.model.classes_ != self.model.predict(self.C[None])[0]][0]
        gradient = mdm_margin_gradient(self.model, self.C, self.target)
        self.directions, _ = rank_two_directions(gradient)
        centre = self.model.covmeans_[list(self.model.classes_).index(self.target)]
        # A budget larger than the distance to the centre: the rank-two ray flips inside it.
        self.budget = 5 * float(np.linalg.norm(whitened_log(self.C, centre)))
        self.predict = lambda matrix: self.model.predict(matrix[None])[0]

    def test_a_found_counterfactual_passes_every_check(self):
        found = search_target_on_ray(self.model, self.C, self.directions["rank_two"], self.target, self.budget)
        self.assertTrue(found["success"])
        moved = tangent_ray(self.C, self.directions["rank_two"], found["distance"])
        result = verify_counterfactual(
            self.C, moved, self.target, self.predict, budget=self.budget, expected_rank=2,
            reported_distance=found["distance"])
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["change_rank"], 2)

    def test_a_point_before_the_flip_fails_the_prediction_check(self):
        moved = tangent_ray(self.C, self.directions["rank_two"], 1e-3)
        result = verify_counterfactual(
            self.C, moved, self.target, self.predict, budget=self.budget, expected_rank=2,
            reported_distance=1e-3)
        self.assertFalse(result["flipped"])
        self.assertFalse(result["passed"])

    def test_a_rank_two_change_fails_a_rank_one_check(self):
        moved = tangent_ray(self.C, self.directions["rank_two"], 0.5)
        result = verify_counterfactual(
            self.C, moved, self.target, lambda matrix: self.target, budget=self.budget,
            expected_rank=1, reported_distance=0.5)
        self.assertFalse(result["rank_ok"])
        self.assertFalse(result["passed"])

    def test_a_wrong_reported_distance_or_budget_fails(self):
        moved = tangent_ray(self.C, self.directions["rank_two"], 0.5)
        always_target = lambda matrix: self.target
        wrong_distance = verify_counterfactual(
            self.C, moved, self.target, always_target, budget=self.budget, expected_rank=2,
            reported_distance=0.6)
        self.assertFalse(wrong_distance["distance_ok"])
        small_budget = verify_counterfactual(
            self.C, moved, self.target, always_target, budget=0.1, expected_rank=2,
            reported_distance=0.5)
        self.assertFalse(small_budget["within_budget"])

    def test_a_matrix_that_is_not_positive_definite_fails(self):
        broken = self.C - 2 * np.linalg.eigvalsh(self.C).max() * np.eye(len(self.C))
        result = verify_counterfactual(
            self.C, broken, self.target, lambda matrix: self.target, budget=self.budget,
            expected_rank=2, reported_distance=0.5)
        self.assertFalse(result["spd"])
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
