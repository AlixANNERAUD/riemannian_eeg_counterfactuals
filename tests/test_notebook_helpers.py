"""Synthetic checks of the helpers that several notebooks share (no EEG download)."""

import importlib.util
import unittest
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyriemann.classification import MDM

from utilities.classification.mdm import mdm_prediction
from utilities.classification.metrics import (
    fold_scores_per_subject,
    score_split,
    scores_over_folds,
    scores_over_random_splits,
)
from utilities.classification.spdnet import (
    SPDNetSettings,
    encode_labels,
    fit_spdnet,
    predict_spdnet_labels,
    spdnet_prediction,
)
from utilities.counterfactuals import (
    centres_by_code,
    centres_by_label,
    distance_to_centre,
    mdm_margin_gradient,
    other_class,
    search_target_on_ray,
)
from utilities.plotting import plot_confusion_matrix, plot_matrix_maps, plot_ratio_boxplot
from utilities.rank_two import axis_profiles, check_direction, compare_rank_two_directions, reading_table
from utilities.reporting import direction_summary, quantile, quantile_table
from utilities.subject_data import load_all_subjects, load_subject_data, split_reference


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


class SubjectDataTests(unittest.TestCase):
    @staticmethod
    def fake_epochs(n_trials, n_channels=3, n_times=50, seed=0):
        rng = np.random.default_rng(seed)
        epochs = Mock()
        epochs.get_data.return_value = rng.standard_normal((n_trials, n_channels, n_times))
        epochs.ch_names = [f"Ch{i}" for i in range(n_channels)]
        epochs.info = "info"
        return epochs

    def test_load_subject_data_returns_covariances_and_names(self):
        labels = np.array(["left_hand", "right_hand"] * 4)
        metadata = pd.DataFrame({"subject": [1] * 8})
        epochs = self.fake_epochs(8)
        with patch(
            "utilities.subject_data.load_motor_imagery_epochs", return_value=(epochs, labels, metadata)
        ) as loader:
            data = load_subject_data(1, (7, 35), {"left_hand": 1, "right_hand": 2}, dataset="dataset")
        loader.assert_called_once_with(
            "dataset", subjects=[1], filters=[(7, 35)], events={"left_hand": 1, "right_hand": 2}
        )
        self.assertEqual(data.covariances.shape, (8, 3, 3))
        self.assertEqual(data.channel_names, ["Ch0", "Ch1", "Ch2"])
        self.assertEqual(data.info, "info")
        np.testing.assert_array_equal(data.labels, labels)

    def test_split_reference_partitions_the_trials(self):
        covariances, labels = two_class_covariances()
        split = split_reference(covariances, labels, test_size=0.2, random_state=3)
        np.testing.assert_array_equal(split.X_test, covariances[split.test_index])
        np.testing.assert_array_equal(split.y_train, labels[split.train_index])
        self.assertEqual(len(split.train_index) + len(split.test_index), len(labels))
        self.assertEqual(len(np.intersect1d(split.train_index, split.test_index)), 0)

    def test_load_all_subjects_stacks_subjects_in_order(self):
        dataset = Mock()
        dataset.subject_list = [1, 2, 3]
        labels = np.array(["left_hand", "right_hand"] * 2)

        def fake_loader(dataset, subjects, filters, events):
            return self.fake_epochs(4, seed=subjects[0]), labels, pd.DataFrame({"subject": subjects * 4})

        with patch("utilities.subject_data.load_motor_imagery_epochs", side_effect=fake_loader):
            data = load_all_subjects((7, 35), {"left_hand": 1, "right_hand": 2}, dataset=dataset)
        self.assertEqual(data.covariances.shape, (12, 3, 3))
        np.testing.assert_array_equal(data.subjects, np.repeat([1, 2, 3], 4))
        self.assertEqual(len(data.labels), 12)



class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.covariances, self.labels = two_class_covariances()

    def test_score_split_uses_requested_metric(self):
        def always_left(X_train, y_train, X_test):
            return np.array(["left_hand"] * len(X_test))

        train = np.arange(0, 60, 2)
        test = np.arange(1, 60, 2)
        self.assertAlmostEqual(
            score_split(always_left, self.covariances, self.labels, train, test, "balanced_accuracy"), 0.5
        )

    def test_folds_give_one_score_per_fold(self):
        scores = scores_over_folds(mdm_prediction, self.covariances, self.labels, n_folds=3, seed=42)
        self.assertEqual(scores.shape, (3,))

    def test_random_splits_give_one_score_per_seed(self):
        scores = scores_over_random_splits(
            mdm_prediction, self.covariances, self.labels, n_splits=4, metric="accuracy"
        )
        self.assertEqual(scores.shape, (4,))
        self.assertGreater(scores.mean(), 0.8)

    def test_fold_scores_per_subject_splits_by_subject(self):
        covariances = np.concatenate([self.covariances, self.covariances])
        labels = np.concatenate([self.labels, self.labels])
        subjects = np.repeat([1, 2], len(self.labels))
        scores = fold_scores_per_subject(
            mdm_prediction, covariances, labels, subjects, n_folds=3, seed=42
        )
        self.assertEqual(sorted(scores), [1, 2])
        np.testing.assert_array_equal(scores[1], scores[2])


class SPDNetProtocolTests(unittest.TestCase):
    def test_encoding_matches_label_order(self):
        codes = encode_labels(["right_hand", "left_hand", "right_hand"], ["left_hand", "right_hand"])
        np.testing.assert_array_equal(codes, [1, 0, 1])

    @unittest.skipUnless(importlib.util.find_spec("spd_learn"), "SPDLearn is not installed")
    def test_fit_and_predict_return_class_names(self):
        covariances, labels = two_class_covariances(n_per_class=12, n_channels=4)
        classes = np.unique(labels)
        settings = SPDNetSettings(epochs=2)
        model, losses, seconds = fit_spdnet(covariances, labels, classes, settings, device="cpu")
        self.assertEqual(len(losses), 2)
        predicted = predict_spdnet_labels(model, covariances, classes, device="cpu")
        self.assertTrue(set(predicted) <= set(classes))
        predict = spdnet_prediction(classes, settings, device="cpu")
        again = predict(covariances, labels, covariances)
        np.testing.assert_array_equal(again, predicted)


class CentreHelperTests(unittest.TestCase):
    def setUp(self):
        self.covariances, labels = two_class_covariances()
        self.mdm = MDM(metric="riemann").fit(self.covariances, labels)

    def test_centres_by_label_and_by_code_agree(self):
        by_label = centres_by_label(self.mdm)
        by_code = centres_by_code(self.mdm, ["left_hand", "right_hand"])
        np.testing.assert_array_equal(by_code[0], by_label["left_hand"])
        np.testing.assert_array_equal(by_code[1], by_label["right_hand"])

    def test_other_class_needs_two_classes(self):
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

        rows = compare_rank_two_directions(
            matrices, targets, budgets, gradients, search, trial_indices=trials
        )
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


if __name__ == "__main__":
    unittest.main()
