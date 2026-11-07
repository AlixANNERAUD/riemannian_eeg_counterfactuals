"""Synthetic checks for the shared classification helpers (no EEG data)."""

import unittest

import numpy as np
import pandas as pd

from utilities.classification.metrics import classification_metrics
from utilities.classification.spdnet import build_spdnet, train_spdnet
from utilities.preprocessing import (
    split_by_group,
    split_by_session,
    split_stratified,
    split_stratified_folds,
)
from utilities.covariances import compute_covariances, validate_covariances
from utilities.covariances import are_symmetric, is_positive_definite, is_symmetric


class CovarianceTests(unittest.TestCase):
    def test_is_symmetric_accepts_a_single_matrix(self):
        self.assertTrue(is_symmetric(np.array([[2.0, 0.5], [0.5, 1.0]])))
        self.assertFalse(is_symmetric(np.array([[2.0, 0.5], [0.4, 1.0]])))

    def test_are_symmetric_checks_every_matrix(self):
        symmetric = np.array([[2.0, 0.5], [0.5, 1.0]])
        asymmetric = np.array([[2.0, 0.5], [0.4, 1.0]])
        self.assertTrue(are_symmetric(np.stack([symmetric, symmetric])))
        self.assertFalse(are_symmetric(np.stack([symmetric, asymmetric])))

    def test_is_positive_definite_checks_symmetry_and_eigenvalues(self):
        self.assertTrue(is_positive_definite(np.array([[2.0, 0.5], [0.5, 1.0]])))
        self.assertFalse(is_positive_definite(np.array([[1.0, 2.0], [2.0, 1.0]])))
        self.assertFalse(is_positive_definite(np.array([[2.0, 0.5], [0.4, 1.0]])))

    def test_compute_covariances_returns_spd_in_microvolts(self):
        rng = np.random.default_rng(0)
        epochs = 1e-6 * rng.standard_normal((4, 3, 200))
        covariances = compute_covariances(epochs)
        self.assertEqual(covariances.shape, (4, 3, 3))
        self.assertTrue(np.all(np.linalg.eigvalsh(covariances) > 0))
        # Unit-variance signals in microvolts give diagonal entries close to 1.
        np.testing.assert_allclose(np.diagonal(covariances, axis1=1, axis2=2), 1.0, atol=0.3)

    def test_validate_covariances_rejects_non_spd(self):
        with self.assertRaises(ValueError):
            validate_covariances(np.diag([1.0, -1.0])[None])
        with self.assertRaises(ValueError):
            validate_covariances(np.array([[[1.0, 2.0], [0.0, 1.0]]]))
        with self.assertRaises(ValueError):
            validate_covariances(np.eye(2)[None], expected_channels=3)

    def test_symmetry_check_is_relative_to_scale(self):
        base = np.array([[2.0, 0.5], [0.5, 1.0]])
        for scale in (1e-12, 1.0, 1e3):
            # Arrondi minuscule : accepté et symétrisé.
            nearly = base * scale
            nearly[0, 1] *= 1 + 1e-13
            out = validate_covariances(nearly[None])
            np.testing.assert_array_equal(out[0], out[0].T)
            # Vraie asymétrie (signe inversé) : refusée, quelle que soit l'unité.
            flipped = base * scale
            flipped[0, 1] *= -1
            with self.assertRaises(ValueError):
                validate_covariances(flipped[None])


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array(['l', 'r'] * 6)
        self.metadata = pd.DataFrame({
            'subject': [1] * 8 + [2] * 4,
            'session': ['0train'] * 4 + ['1test'] * 4 + ['0train'] * 4,
        })

    def test_split_by_session_selects_requested_subject_and_sessions(self):
        train_idx, test_idx = split_by_session(
            self.metadata, self.labels, 1, '0train', '1test',
        )
        np.testing.assert_array_equal(train_idx, [0, 1, 2, 3])
        np.testing.assert_array_equal(test_idx, [4, 5, 6, 7])

    def test_split_by_session_accepts_non_string_session_names(self):
        metadata = self.metadata.assign(session=[0] * 4 + [1] * 4 + [0] * 4)
        train_idx, test_idx = split_by_session(metadata, self.labels, 1, 0, 1)
        np.testing.assert_array_equal(test_idx, [4, 5, 6, 7])
        with self.assertRaises(ValueError):
            split_by_session(metadata, self.labels, 1, 0, '0')

    def test_split_by_session_rejects_unknown_subject(self):
        with self.assertRaises(ValueError):
            split_by_session(self.metadata, self.labels, 3, '0train', '1test')

    def test_split_by_group_keeps_groups_disjoint(self):
        labels = np.array(['l', 'r'] * 9)
        groups = np.repeat([1, 2, 3], 6)
        train_idx, test_idx = split_by_group(labels, groups, random_state=0)
        self.assertFalse(set(groups[train_idx]) & set(groups[test_idx]))


class StratifiedSplitTests(unittest.TestCase):
    def test_split_is_stratified_reproducible_and_disjoint(self):
        labels = np.array(['l', 'r'] * 50)
        train_idx, test_idx = split_stratified(labels, test_size=0.2, random_state=3)
        self.assertEqual(len(test_idx), 20)
        self.assertFalse(set(train_idx) & set(test_idx))
        self.assertEqual(sorted((labels[test_idx] == 'l').tolist()).count(True), 10)
        again = split_stratified(labels, test_size=0.2, random_state=3)
        np.testing.assert_array_equal(train_idx, again[0])
        other = split_stratified(labels, test_size=0.2, random_state=4)
        self.assertFalse(np.array_equal(test_idx, other[1]))

    def test_rejects_invalid_test_size(self):
        with self.assertRaises(ValueError):
            split_stratified(np.array(['l', 'r'] * 5), test_size=1.0)


class StratifiedFoldsTests(unittest.TestCase):
    def test_each_trial_is_tested_exactly_once(self):
        labels = np.array(['l', 'r'] * 15)
        folds = split_stratified_folds(labels, n_splits=3, random_state=42)
        self.assertEqual(len(folds), 3)
        all_test = np.concatenate([test_idx for _, test_idx in folds])
        np.testing.assert_array_equal(np.sort(all_test), np.arange(30))
        for train_idx, test_idx in folds:
            self.assertFalse(set(train_idx) & set(test_idx))
            self.assertEqual(len(train_idx) + len(test_idx), 30)
            self.assertEqual((labels[test_idx] == 'l').sum(), 5)

    def test_matches_dimitri_stratified_kfold(self):
        from sklearn.model_selection import StratifiedKFold

        labels = np.array(['l'] * 12 + ['r'] * 12)
        folds = split_stratified_folds(labels, n_splits=3, random_state=42)
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        expected = list(splitter.split(np.zeros(len(labels)), labels))
        for (train_idx, test_idx), (expected_train, expected_test) in zip(folds, expected):
            np.testing.assert_array_equal(train_idx, np.sort(expected_train))
            np.testing.assert_array_equal(test_idx, np.sort(expected_test))

    def test_rejects_too_few_folds(self):
        with self.assertRaises(ValueError):
            split_stratified_folds(np.array(['l', 'r'] * 5), n_splits=1)


class SpdnetArchitectureTests(unittest.TestCase):
    def test_dimitri_architecture_for_22_channels(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch extra not installed')
        model = build_spdnet(22, seed=0)
        self.assertEqual(model.bimap.weight.shape[-2:], (22, 16))
        self.assertEqual(model.classifier.in_features, 256)
        self.assertIsNone(model.classifier.bias)
        model.eval()
        with torch.no_grad():
            logits = model(torch.eye(22).repeat(3, 1, 1))
        self.assertEqual(tuple(logits.shape), (3, 2))


class SpdnetSeedTests(unittest.TestCase):
    def test_same_seeds_give_same_training(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest('PyTorch extra not installed')
        rng = np.random.default_rng(0)
        A = rng.standard_normal((20, 5, 40))
        X = np.einsum('nct,ndt->ncd', A, A) / 40 + 0.1 * np.eye(5)
        y = np.array([0, 1] * 10)
        losses = []
        for _ in range(2):
            model = build_spdnet(5, seed=7)
            _, run_losses, _ = train_spdnet(model, X, y, epochs=3, seed=7, device='cpu')
            losses.append(run_losses)
        self.assertEqual(losses[0], losses[1])


class MetricTests(unittest.TestCase):
    def test_metrics_use_stable_class_order(self):
        metrics = classification_metrics(['a', 'a', 'b', 'b'], ['a', 'b', 'b', 'b'])
        self.assertEqual(metrics['accuracy'], 0.75)
        np.testing.assert_array_equal(metrics['confusion_matrix'], [[1, 1], [0, 2]])


if __name__ == '__main__':
    unittest.main()
