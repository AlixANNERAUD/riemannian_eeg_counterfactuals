"""Synthetic checks of the protocol, table and figure helpers of the notebooks (no EEG download)."""

import unittest
from unittest.mock import Mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from utilities.counterfactual_protocol import (
    FlipTrials,
    centres_by_code,
    centres_by_label,
    collect_flip_trials,
    distance_to_centre,
    other_class,
)
from utilities.gradient_axes import axis_gap, strongest_axes
from utilities.rank_one_checks import (
    flip_distance_gradient_check,
    floor_table,
    margin_derivative_check,
    target_budget,
    verify_rank_one_counterfactual,
)
from utilities.rank_one_optimization import gradient_axis
from utilities.rank_two import compare_rank_two_directions
from utilities.rank_two_reporting import (
    check_direction,
    direction_table,
    ratio_summary,
    task_statistics,
)
from utilities.plotting import (
    plot_confusion_matrix,
    plot_diagonal_scatter,
    plot_matrix_maps,
    plot_pattern_filter_bars,
    plot_ratio_boxplot,
    plot_scalp_maps,
    plot_traces,
    plot_weight_distribution,
)
from utilities.reporting import (
    accuracy_summary,
    axis_profiles,
    class_counts_text,
    direction_summary,
    electrode_share_text,
    percent_text,
    quantile_table,
    reading_table,
    scores_by_group,
)
from utilities.session_recentring import recentre_sessions


def random_spd_matrices(n_matrices, n_channels, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    matrices = []
    for _ in range(n_matrices):
        factor = rng.standard_normal((n_channels, n_channels + 3))
        matrices.append(factor @ factor.T / (n_channels + 3) + shift * np.eye(n_channels))
    return np.array(matrices)


def two_class_covariances(n_per_class=30, n_channels=4):
    """Two classes whose first channel has a different power."""
    first = random_spd_matrices(n_per_class, n_channels, seed=1)
    second = random_spd_matrices(n_per_class, n_channels, seed=2)
    second[:, 0, 0] *= 4.0
    covariances = np.concatenate([first, second])
    labels = np.array(["left_hand"] * n_per_class + ["right_hand"] * n_per_class)
    return covariances, labels


class CounterfactualProtocolTests(unittest.TestCase):
    def setUp(self):
        from pyriemann.classification import MDM

        covariances, labels = two_class_covariances()
        self.covariances = covariances
        self.mdm = MDM(metric="riemann").fit(covariances, labels)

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

    def test_collect_flip_trials_calls_gradient_function_per_trial(self):
        centres = centres_by_label(self.mdm)
        gradient_function = Mock(return_value=np.eye(4))
        trials = collect_flip_trials(
            self.covariances, [0, 5], ["right_hand", "right_hand"], centres, gradient_function
        )
        self.assertIsInstance(trials, FlipTrials)
        self.assertEqual(gradient_function.call_count, 2)
        np.testing.assert_array_equal(trials.trial_indices, [0, 5])
        np.testing.assert_array_equal(trials.matrices[1], self.covariances[5])
        self.assertAlmostEqual(
            trials.budgets[0], distance_to_centre(self.covariances[0], centres["right_hand"])
        )


class ReportingTests(unittest.TestCase):
    def test_quantile_table_values(self):
        table = quantile_table({"a": pd.Series([1.0, 2.0, 3.0, 4.0, np.inf])}, decimals=2)
        self.assertEqual(table.loc["a", "médiane"], 3.0)
        self.assertEqual(table.loc["a", "Q1"], 2.0)
        self.assertEqual(table.loc["a", "max"], np.inf)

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
        covariance = np.eye(4)
        axis = np.array([0.0, 0.0, 1.0, 0.0])
        profiles = axis_profiles(covariance, {"axe 1": (0.5, axis)})
        table = reading_table(profiles, ["A", "B", "C", "D"], count=1)
        self.assertEqual(table.loc[("axe 1", "motif"), "électrodes principales"], "C")
        self.assertEqual(table.loc[("axe 1", "motif"), "poids (%)"], 100)
        self.assertEqual(table.loc[("axe 1", "filtre"), "puissance"], "augmente")


class ScoreTextTests(unittest.TestCase):
    def test_accuracy_summary_reports_both_scores(self):
        y_true = np.array(["a", "a", "b", "b"])
        y_pred = np.array(["a", "a", "a", "b"])
        self.assertEqual(accuracy_summary(y_true, y_pred), "accuracy 75.0%, balanced accuracy 75.0%")

    def test_percent_text_for_one_and_several_scores(self):
        self.assertEqual(percent_text([0.845]), "84.5 %")
        self.assertEqual(percent_text([0.8, 0.9]), "85.0 ± 5.0 %")

    def test_scores_by_group_has_one_row_per_group_and_model(self):
        y_true = np.array(["left", "right", "left", "right"])
        groups = np.array([1, 1, 2, 2])
        predictions = {"first": np.array(["left", "right", "right", "right"]), "second": np.array(["right"] * 4)}
        table = scores_by_group(y_true, predictions, groups, positive_label="right")
        self.assertEqual(table.shape, (4, 2))
        self.assertAlmostEqual(table.loc[(1, "first"), "balanced accuracy (%)"], 100.0)
        self.assertAlmostEqual(table.loc[(2, "first"), "réponses « droite » (%)"], 100.0)
        self.assertAlmostEqual(table.loc[(1, "second"), "balanced accuracy (%)"], 50.0)


class TextSummaryTests(unittest.TestCase):
    def test_class_counts_text(self):
        labels = np.array(["right", "left", "right"])
        self.assertEqual(class_counts_text(labels), "1 depuis left, 2 depuis right")

    def test_electrode_share_text(self):
        profile = np.array([0.1, 0.5, 0.4])
        text = electrode_share_text(profile, ["a", "b", "c"], count=2)
        self.assertEqual(text, "b 50%, c 40%")


class GradientAxesTests(unittest.TestCase):
    def test_strongest_axes_sorted_by_absolute_intensity(self):
        G = np.diag([1.0, -3.0, 2.0])
        intensities, axes = strongest_axes(G, count=2)
        np.testing.assert_allclose(intensities, [-3.0, 2.0])
        np.testing.assert_allclose(np.abs(axes[:, 0]), [0.0, 1.0, 0.0], atol=1e-12)

    def test_axis_gap_and_signs(self):
        G = np.diag([4.0, -3.0, 0.5])
        relative_gap, opposite = axis_gap(G)
        self.assertAlmostEqual(relative_gap, 0.25)
        self.assertTrue(opposite)
        _, same_sign = axis_gap(np.diag([4.0, 3.0, 0.5]))
        self.assertFalse(same_sign)


class RankOneChecksTests(unittest.TestCase):
    def setUp(self):
        from pyriemann.classification import MDM

        covariances, labels = two_class_covariances(n_per_class=40)
        self.mdm = MDM(metric="riemann").fit(covariances, labels)
        predicted = self.mdm.predict(covariances)
        self.index = int(np.flatnonzero(predicted == labels)[0])
        self.C = covariances[self.index]
        self.target = other_class(["left_hand", "right_hand"], predicted[self.index])

    def test_target_budget_is_the_distance_to_the_target_centre(self):
        from pyriemann.geometry.distance import distance_riemann

        centre = centres_by_label(self.mdm)[self.target]
        self.assertAlmostEqual(target_budget(self.mdm, self.C, self.target), distance_riemann(self.C, centre), places=8)

    def test_margin_derivatives_match_finite_differences(self):
        result = margin_derivative_check(self.mdm, self.C, self.target, step=1e-5)
        self.assertLess(result["margin_error"], 1e-9)
        self.assertLess(result["error_r"], 1e-4)
        self.assertLess(result["error_u"], 1e-4)

    def test_flip_distance_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        results = flip_distance_gradient_check(
            self.mdm, self.C, self.target, rng, (1e-3,), grid_size=65, tolerance=1e-12
        )
        self.assertEqual([result["direction"] for result in results], ["descente", "hasard"])
        self.assertLess(results[0]["errors"][1e-3], 1e-3)

    def test_verify_reports_a_flip_on_the_gradient_axis(self):
        u, sign = gradient_axis(self.mdm, self.C, self.target)
        budget = target_budget(self.mdm, self.C, self.target)
        result = verify_rank_one_counterfactual(
            self.mdm, self.C, u, sign, self.target, budget, grid_size=65, tolerance=1e-6
        )
        if result["verified"]:
            self.assertLessEqual(result["airm_distance"], budget + 2e-6)
        else:
            self.assertTrue(np.isnan(result["checked_distance"]) or result["checked_distance"] > 0)

    def test_floor_table_has_one_row_per_trial(self):
        directions = pd.DataFrame(
            {
                "trial_index": [self.index],
                "target_class": [self.target],
                "initial_class": ["x"],
                "gradient_rank1_distance": [1.0],
                "gradient_distance": [0.5],
            }
        )
        covariances = np.stack([self.C] * (self.index + 1))
        table = floor_table(self.mdm, covariances, directions)
        self.assertEqual(len(table), 1)
        self.assertGreater(table.loc[0, "floor"], 0)
        self.assertGreater(table.loc[0, "gradient_rank1_floor_ratio"], 0)


class RankTwoReportingTests(unittest.TestCase):
    def setUp(self):
        from pyriemann.classification import MDM

        from utilities.counterfactual_protocol import collect_flip_trials
        from utilities.counterfactuals import mdm_margin_gradient, search_target_on_ray

        covariances, labels = two_class_covariances(n_per_class=40)
        self.mdm = MDM(metric="riemann").fit(covariances, labels)
        predicted = self.mdm.predict(covariances)
        trials = np.flatnonzero(predicted == labels)[:4]
        targets = [other_class(self.mdm.classes_, predicted[trial]) for trial in trials]

        def gradient(C, target):
            return mdm_margin_gradient(self.mdm, C, target)

        self.flip = collect_flip_trials(covariances, trials, targets, centres_by_label(self.mdm), gradient)

        def search(C, direction, target, budget):
            return search_target_on_ray(self.mdm, C, direction, target, budget, grid_size=65, tolerance=1e-6)

        rows = compare_rank_two_directions(
            self.flip.matrices, self.flip.targets, self.flip.budgets, self.flip.gradients, search,
            trial_indices=trials,
        )
        self.table = pd.DataFrame(rows)

    def test_direction_table_lists_the_four_directions(self):
        directions = [("gradient", "g", "tous"), ("first_axis", "a1", "1"), ("rank_two", "a12", "2")]
        summary = direction_table(self.table, directions)
        self.assertEqual(list(summary.index), ["g", "a1", "a12"])
        self.assertAlmostEqual(summary.loc["a1", "distance / axe 1 (médiane)"], 1.0)

    def test_ratio_summary_and_task_statistics(self):
        summary = ratio_summary(self.table["rank_two_distance"], self.table["first_axis_distance"])
        self.assertEqual(summary["n_defined"] + summary["n_undefined"], len(self.table))
        self.assertLessEqual(summary["minimum"], summary["median"])
        statistics = task_statistics(self.table)
        self.assertEqual(statistics["essais"], len(self.table))

    def test_check_direction_verifies_flipped_trials(self):
        def predict(matrix):
            return self.mdm.predict(matrix[None])[0]

        result = check_direction(
            self.table, self.flip.matrices, self.flip.targets, self.flip.gradients, "first_axis", predict,
            expected_rank=1, tolerance=1e-6,
        )
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["n_independent_ok"], len(result["flipped"]))
        self.assertLessEqual(result["max_rank"], 1)


class PlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_matrix_maps_share_the_colour_scale(self):
        names = ["A", "B", "C"]
        matrices = {"un": np.eye(3), "deux": 2 * np.eye(3)}
        fig, axes = plot_matrix_maps(matrices, names, "valeur")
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

    def test_diagonal_scatter_and_weight_distribution_run(self):
        fig, axes = plt.subplots(1, 2)
        data = pd.DataFrame({"x": [1.0, 2.0], "y": [1.5, 1.0], "hue": ["a", "b"]})
        plot_diagonal_scatter(data, "x", "y", axes[0], hue="hue")
        weights = np.full((4, 3), 1 / 3)
        plot_weight_distribution(weights, ["a", "a", "b", "b"], ["P", "Q", "R"], axes[1], ylabel="y", title="t")

    def test_traces_fill_the_grid_row_by_row(self):
        times = np.arange(5)
        traces = {name: np.arange(5.0) for name in ("a", "b", "c")}
        fig, axes = plot_traces(times, traces, ylabel="µV", ncols=2)
        self.assertEqual(axes.shape, (2, 2))
        self.assertEqual(axes[1, 0].get_title(), "c")

    def test_scalp_maps_use_the_electrode_positions(self):
        names = ["Fz", "Cz", "Pz", "C3", "C4"]
        info = mne.create_info(names, sfreq=250.0, ch_types="eeg")
        info.set_montage(mne.channels.make_standard_montage("standard_1005"))
        weights = np.full(5, 0.2)
        fig, axes = plot_scalp_maps({"motif": weights, "filtre": weights}, info)
        self.assertEqual(len(axes), 2)

class PatternFilterBarsTests(unittest.TestCase):
    def test_draws_two_panels(self):
        C = random_spd_matrices(1, 4, seed=3)[0]
        axes = {"a": np.array([1.0, 0, 0, 0]), "b": np.array([0, 1.0, 0, 0])}
        fig = plot_pattern_filter_bars(C, axes, ["c1", "c2", "c3", "c4"])
        self.assertEqual(len(fig.axes), 2)
        plt.close(fig)


class SessionRecentringTests(unittest.TestCase):
    def test_each_session_mean_of_training_trials_becomes_identity(self):
        from pyriemann.geometry.mean import mean_riemann

        first = random_spd_matrices(10, 3, seed=5)
        second = 5.0 * random_spd_matrices(10, 3, seed=6)
        matrices = np.concatenate([first, second])
        sessions = np.array(["a"] * 10 + ["b"] * 10)
        train_index = np.array([0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15])
        recentred = recentre_sessions(matrices, sessions, train_index)
        for session in ("a", "b"):
            trials = np.intersect1d(np.flatnonzero(sessions == session), train_index)
            np.testing.assert_allclose(mean_riemann(recentred[trials]), np.eye(3), atol=1e-8)
        np.testing.assert_array_equal(matrices[0], first[0])

    def test_recentring_keeps_airm_distances_inside_a_session(self):
        from pyriemann.geometry.distance import distance_riemann

        matrices = random_spd_matrices(8, 3, seed=7)
        sessions = np.array(["a"] * 8)
        recentred = recentre_sessions(matrices, sessions, np.arange(8))
        self.assertAlmostEqual(
            distance_riemann(recentred[0], recentred[1]), distance_riemann(matrices[0], matrices[1]), places=8
        )


if __name__ == "__main__":
    unittest.main()
