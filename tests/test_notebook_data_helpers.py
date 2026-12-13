"""Synthetic checks of the data and evaluation helpers of the notebooks (no EEG download)."""

import importlib.util
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from utilities.evaluation import (
    fold_scores_per_subject,
    mdm_prediction,
    score_split,
    scores_over_folds,
    scores_over_random_splits,
)
from utilities.formatting import french_text
from utilities.spdnet_protocol import (
    SPDNetSettings,
    encode_labels,
    fit_spdnet,
    predict_spdnet_labels,
    spdnet_prediction,
)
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


class FormattingTests(unittest.TestCase):
    def test_decimal_point_between_digits_becomes_comma(self):
        self.assertEqual(french_text("accuracy 0.713 (n=52)."), "accuracy 0,713 (n=52).")

    def test_other_full_stops_stay(self):
        self.assertEqual(french_text("e.g. fin."), "e.g. fin.")
        self.assertEqual(french_text(1.5), "1,5")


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

    def test_split_reference_selects_the_split_indices(self):
        covariances, labels = two_class_covariances()
        split = split_reference(covariances, labels, test_size=0.2, random_state=3)
        np.testing.assert_array_equal(split.X_test, covariances[split.test_index])
        np.testing.assert_array_equal(split.y_train, labels[split.train_index])
        self.assertEqual(len(split.train_index) + len(split.test_index), len(labels))
        self.assertEqual(len(np.intersect1d(split.train_index, split.test_index)), 0)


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

    def test_random_splits_give_one_score_per_seed(self):
        scores = scores_over_random_splits(
            mdm_prediction, self.covariances, self.labels, n_splits=4, metric="accuracy"
        )
        self.assertEqual(scores.shape, (4,))
        self.assertGreater(scores.mean(), 0.8)

    def test_folds_give_one_score_per_fold(self):
        scores = scores_over_folds(mdm_prediction, self.covariances, self.labels, n_folds=3, seed=42)
        self.assertEqual(scores.shape, (3,))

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

    def test_settings_keep_the_reference_values(self):
        settings = SPDNetSettings()
        self.assertEqual((settings.seed, settings.epochs, settings.batch_size), (42, 90, 8))
        self.assertEqual((settings.lr_step, settings.lr_gamma, settings.learning_rate), (20, 0.9, 1e-3))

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

if __name__ == "__main__":
    unittest.main()
