"""Synthetic checks of the summary tables and figures that several notebooks share."""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyriemann.classification import MDM

from utilities.counterfactuals import (
    centres_by_code,
    centres_by_label,
    distance_to_centre,
    mdm_margin_gradient,
    other_class,
    search_target_on_ray,
)
from utilities.plotting import (
    plot_confusion_matrix,
    plot_diagonal_scatter,
    plot_matrix_maps,
    plot_pattern_filter_bars,
    plot_ratio_boxplot,
)
from utilities.rank_two import check_direction, compare_rank_two_directions
from utilities.reporting import axis_profiles, direction_summary, quantile, quantile_table, reading_table


def random_spd_matrices(n_matrices, n_channels, seed):
    rng = np.random.default_rng(seed)
    matrices = []
    for _ in range(n_matrices):
        factor = rng.standard_normal((n_channels, n_channels + 3))
        matrices.append(factor @ factor.T / (n_channels + 3))
    return np.array(matrices)


def two_class_covariances(n_per_class=30, n_channels=4):
    """Two classes whose first channel has a different power."""
    first = random_spd_matrices(n_per_class, n_channels, seed=1)
    second = random_spd_matrices(n_per_class, n_channels, seed=2)
    second[:, 0, 0] *= 4.0
    labels = np.array(["left_hand"] * n_per_class + ["right_hand"] * n_per_class)
    return np.concatenate([first, second]), labels


class CentreHelperTests(unittest.TestCase):
    def setUp(self):
        self.covariances, labels = two_class_covariances()
        self.mdm = MDM(metric="riemann").fit(self.covariances, labels)

    def test_centres_by_label_and_by_code_agree(self):
        by_label = centres_by_label(self.mdm)
        by_code = centres_by_code(self.mdm, ["left_hand", "right_hand"])
        np.testing.assert_array_equal(by_code[0], by_label["left_hand"])
        np.testing.assert_array_equal(by_code[1], by_label["right_hand"])

    def test_other_class(self):
        self.assertEqual(other_class(["left_hand", "right_hand"], "left_hand"), "right_hand")
        with self.assertRaises(ValueError):
            other_class(["a", "b", "c"], "a")

    def test_distance_to_centre_is_the_airm_distance(self):
        from pyriemann.geometry.distance import distance_riemann

        centre = self.mdm.covmeans_[1]
        trial = self.covariances[0]
        self.assertAlmostEqual(distance_to_centre(trial, centre), distance_riemann(trial, centre), places=10)


class ReportingTests(unittest.TestCase):
    def test_quantile_table_values(self):
        table = quantile_table({"a": pd.Series([1.0, 2.0, 3.0, 4.0, np.inf])}, decimals=2)
        self.assertEqual(table.loc["a", "médiane"], 3.0)
        self.assertEqual(table.loc["a", "Q1"], 2.0)
        self.assertEqual(table.loc["a", "max"], np.inf)

    def test_infinite_value_counts_as_the_largest_value(self):
        series = pd.Series([1.0, 2.0, np.inf, np.inf, 5.0])
        self.assertTrue(np.isnan(series.quantile(0.75)))
        table = quantile_table({"a": series})
        self.assertEqual(table.loc["a", "médiane"], 5.0)
        self.assertEqual(table.loc["a", "Q3"], np.inf)

    def test_quantile_interpolates_finite_values_and_ignores_the_order(self):
        self.assertAlmostEqual(quantile([4.0, 1.0, 2.0, 3.0], 0.5), 2.5)
        self.assertEqual(quantile([1.0, np.inf], 0.5), np.inf)
        self.assertTrue(np.isnan(quantile([1.0, np.nan], 0.5)))

    def test_direction_summary_counts_failures_as_infinite(self):
        table = pd.DataFrame({
            "budget": [2.0, 2.0, 2.0, 2.0],
            "initial_class": ["a", "a", "b", "b"],
            "reference_success": [True, True, True, True],
            "reference_distance": [1.0, 1.0, 1.0, 1.0],
            "gradient_success": [True, False, True, True],
            "gradient_distance": [0.5, np.nan, 0.5, 1.0],
            "random_success_fraction": [0.0, 0.0, 0.5, 0.5],
            "random_median_distance": [np.nan, np.nan, 1.0, 1.0],
        })
        summary = direction_summary(
            table, ["reference", "gradient", "random"], denominator="budget",
            ratio_label="ratio", class_column="initial_class",
        )
        self.assertEqual(summary.loc["gradient", "bascule (%)"], 75.0)
        self.assertEqual(summary.loc["gradient", "bascule depuis a (%)"], 50.0)
        self.assertEqual(summary.loc["gradient", "ratio"], 0.375)
        self.assertEqual(summary.loc["random", "ratio"], np.inf)
        self.assertEqual(summary.loc["reference", "bascule (%)"], 100.0)

    def test_reading_table_names_heaviest_electrodes(self):
        axis = np.array([0.0, 0.0, 1.0, 0.0])
        profiles = axis_profiles(np.eye(4), {"axe 1": (0.5, axis)})
        table = reading_table(profiles, ["A", "B", "C", "D"], count=1)
        self.assertEqual(table.loc[("axe 1", "motif"), "électrodes principales"], "C")
        self.assertEqual(table.loc[("axe 1", "motif"), "poids (%)"], 100)
        self.assertEqual(table.loc[("axe 1", "filtre"), "puissance"], "augmente")


class CheckDirectionTests(unittest.TestCase):
    def test_check_direction_verifies_flipped_trials(self):
        covariances, labels = two_class_covariances(n_per_class=40)
        mdm = MDM(metric="riemann").fit(covariances, labels)
        predicted = mdm.predict(covariances)
        trials = np.flatnonzero(predicted == labels)[:4]
        matrices = [covariances[trial] for trial in trials]
        targets = [other_class(mdm.classes_, predicted[trial]) for trial in trials]
        centres = centres_by_label(mdm)
        budgets = [distance_to_centre(matrix, centres[target]) for matrix, target in zip(matrices, targets)]
        gradients = [mdm_margin_gradient(mdm, matrix, target) for matrix, target in zip(matrices, targets)]

        def search(C, direction, target, budget):
            return search_target_on_ray(mdm, C, direction, target, budget, grid_size=65, tolerance=1e-6)

        rows = compare_rank_two_directions(matrices, targets, budgets, gradients, search, trial_indices=trials)
        table = pd.DataFrame(rows)

        def predict(matrix):
            return mdm.predict(matrix[None])[0]

        result = check_direction(
            table, matrices, targets, gradients, "first_axis", predict, expected_rank=1, tolerance=1e-6
        )
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["n_independent_ok"], len(result["flipped"]))
        self.assertLessEqual(result["max_rank"], 1)


class PlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_matrix_maps_share_the_colour_scale(self):
        matrices = {"un": np.eye(3), "deux": 2 * np.eye(3)}
        fig, axes = plot_matrix_maps(matrices, ["A", "B", "C"], "valeur")
        self.assertEqual(len(axes), 2)
        scales = {tuple(ax.collections[0].get_clim()) for ax in axes}
        self.assertEqual(scales, {(-2.0, 2.0)})

    def test_confusion_matrix_has_the_counts(self):
        display = plot_confusion_matrix(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
        np.testing.assert_array_equal(display.confusion_matrix, [[1, 1], [0, 2]])

    def test_ratio_boxplot_counts_kept_values(self):
        fig, ax = plt.subplots()
        plot_ratio_boxplot({"x": pd.Series([1.0, np.nan, 2.0])}, ax, "ratio", "titre")
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        self.assertEqual(labels, ["x\nn=2"])
        self.assertEqual(ax.get_yscale(), "log")

    def test_diagonal_scatter_runs(self):
        fig, ax = plt.subplots()
        data = pd.DataFrame({"x": [1.0, 2.0], "y": [1.5, 1.0], "hue": ["a", "b"]})
        plot_diagonal_scatter(data, "x", "y", ax, hue="hue")

    def test_pattern_filter_bars_draw_two_panels(self):
        C = random_spd_matrices(1, 4, seed=3)[0]
        axes = {"a": np.array([1.0, 0, 0, 0]), "b": np.array([0, 1.0, 0, 0])}
        fig = plot_pattern_filter_bars(C, axes, ["c1", "c2", "c3", "c4"])
        self.assertEqual(len(fig.axes), 2)


if __name__ == "__main__":
    unittest.main()
