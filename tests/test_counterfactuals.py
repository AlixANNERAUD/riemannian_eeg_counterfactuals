"""Synthetic checks for the fixed-ray MDM counterfactual helpers (no EEG data)."""

import unittest
from unittest import mock

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.base import sqrtm
from pyriemann.geometry.distance import distance_riemann

from utilities.counterfactuals import (
    compare_rank_one_directions,
    dominant_rank_one,
    evaluate_mdm_counterfactuals,
    mdm_margin,
    mdm_margin_gradient,
    pattern_and_filter,
    random_rank_one,
    search_target_on_ray,
    tangent_ray,
    whitened_log,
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
    class_2 = [np.diag(gain) @ random_spd(rng, n_channels) @ np.diag(gain)
               for _ in range(n_per_class)]
    X = np.stack(class_1 + class_2)
    y = np.array(['a'] * n_per_class + ['b'] * n_per_class)
    return X, y


class GeometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.C = random_spd(rng, 4)
        self.T = random_spd(rng, 4, scale=2.0)

    def test_whitened_log_norm_is_airm_distance(self):
        S = whitened_log(self.C, self.T)
        self.assertAlmostEqual(
            np.linalg.norm(S, 'fro'), distance_riemann(self.C, self.T), places=10,
        )

    def test_tangent_ray_parameter_is_airm_distance(self):
        S = whitened_log(self.C, self.T)
        for r in (0.0, 0.3, 1.7):
            self.assertAlmostEqual(
                distance_riemann(self.C, tangent_ray(self.C, S, r)), r, places=8,
            )
        np.testing.assert_allclose(
            tangent_ray(self.C, S, np.linalg.norm(S, 'fro')), self.T, rtol=1e-8, atol=1e-10,
        )

    def test_dominant_rank_one_keeps_sign_of_largest_magnitude(self):
        S = np.diag([0.5, -2.0, 1.0])
        eigenvalue, u, S1 = dominant_rank_one(S)
        self.assertEqual(eigenvalue, -2.0)
        self.assertAlmostEqual(abs(u[1]), 1.0)
        np.testing.assert_allclose(S1, np.diag([0.0, -2.0, 0.0]), atol=1e-12)

    def test_rank_one_ray_has_closed_form_sensor_change(self):
        S = whitened_log(self.C, self.T)
        eigenvalue, u, S1 = dominant_rank_one(S)
        r = 0.8
        v = sqrtm(self.C) @ u
        expected = np.expm1(np.sign(eigenvalue) * r) * np.outer(v, v)
        delta = tangent_ray(self.C, S1, r) - self.C
        np.testing.assert_allclose(delta, expected, rtol=1e-7, atol=1e-10)
        self.assertEqual(np.linalg.matrix_rank(delta, tol=1e-8), 1)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            tangent_ray(self.C, np.zeros((4, 4)), 1.0)
        with self.assertRaises(ValueError):
            tangent_ray(self.C, np.eye(4), -1.0)
        with self.assertRaises(ValueError):
            dominant_rank_one(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            whitened_log(-self.C, self.T)


class MdmSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = two_class_dataset()
        cls.model = MDM(metric='riemann').fit(cls.X, cls.y)
        predictions = cls.model.predict(cls.X)
        cls.index = int(np.flatnonzero((predictions == cls.y) & (cls.y == 'a'))[0])

    def test_margin_follows_model_class_order(self):
        C = self.X[self.index]
        distances = self.model.transform(C[None])[0]
        self.assertAlmostEqual(mdm_margin(self.model, C, 'b'), distances[0] - distances[1])
        self.assertAlmostEqual(mdm_margin(self.model, C, 'a'), distances[1] - distances[0])
        self.assertLess(mdm_margin(self.model, C, 'b'), 0)
        with self.assertRaises(ValueError):
            mdm_margin(self.model, C, 'missing')

    def test_reference_search_reaches_target_near_boundary(self):
        C = self.X[self.index]
        S = whitened_log(C, self.model.covmeans_[1])
        budget = float(np.linalg.norm(S, 'fro'))
        result = search_target_on_ray(self.model, C, S, 'b', budget, tolerance=1e-8)
        self.assertTrue(result['success'])
        self.assertLessEqual(result['distance'], budget)
        self.assertEqual(self.model.predict(result['covariance'][None])[0], 'b')
        self.assertGreater(result['margin'], 0)
        self.assertLessEqual(result['bracket_width'], 1e-8)
        # Just before the returned distance, the prediction is still the initial class.
        before = tangent_ray(C, S, result['distance'] - result['bracket_width'])
        self.assertEqual(self.model.predict(before[None])[0], 'a')

    def test_counterfactual_tangent_is_scaled_reference_direction(self):
        C = self.X[self.index]
        S = whitened_log(C, self.model.covmeans_[1])
        result = search_target_on_ray(
            self.model, C, S, 'b', float(np.linalg.norm(S, 'fro')),
        )
        S_cf = whitened_log(C, result['covariance'])
        np.testing.assert_allclose(
            S_cf, S * result['distance'] / np.linalg.norm(S, 'fro'), atol=1e-8,
        )

    def test_search_rejects_initial_class_as_target(self):
        C = self.X[self.index]
        with self.assertRaises(ValueError):
            search_target_on_ray(self.model, C, np.eye(len(C)), 'a', 1.0)

    def test_search_reports_failure_without_inventing_a_distance(self):
        C = self.X[self.index]
        S = whitened_log(C, self.model.covmeans_[1])
        result = search_target_on_ray(self.model, C, -S, 'b', 0.5)
        self.assertFalse(result['success'])
        self.assertIsNone(result['distance'])
        self.assertIsNone(result['covariance'])

    def test_batch_evaluation_keeps_one_record_per_correct_trial(self):
        records = evaluate_mdm_counterfactuals(self.model, self.X, self.y, grid_size=17)
        n_correct = int(np.sum(self.model.predict(self.X) == self.y))
        self.assertEqual(len(records), n_correct)
        for row in records:
            self.assertNotEqual(row['initial_class'], row['target_class'])
            self.assertTrue(row['reference_success'])
            self.assertIn(row['status'], {'ok', 'rank1_not_found'})
            self.assertAlmostEqual(row['sensor_profile'].sum(), 1.0)
            if row['status'] == 'ok':
                self.assertAlmostEqual(
                    row['ratio'], row['rank1_distance'] / row['reference_distance'],
                )
            else:
                self.assertTrue(np.isnan(row['rank1_distance']))
                self.assertTrue(np.isnan(row['ratio']))

    def test_margin_gradient_matches_finite_differences(self):
        C = self.X[self.index]
        gradient = mdm_margin_gradient(self.model, C, 'b')
        rng = np.random.default_rng(3)
        for _ in range(3):
            X = rng.standard_normal(C.shape)
            X = (X + X.T) / 2
            X /= np.linalg.norm(X, 'fro')
            h = 1e-5
            numeric = (
                mdm_margin(self.model, tangent_ray(C, X, h), 'b')
                - mdm_margin(self.model, tangent_ray(C, -X, h), 'b')
            ) / (2 * h)
            self.assertAlmostEqual(numeric, float(np.sum(gradient * X)), places=6)

    def test_gradient_rank_one_is_steepest_signed_rank_one_direction(self):
        C = self.X[self.index]
        gradient = mdm_margin_gradient(self.model, C, 'b')
        _, _, best = dominant_rank_one(gradient)
        best_slope = np.sum(gradient * best) / np.linalg.norm(best, 'fro')
        rng = np.random.default_rng(4)
        for _ in range(200):
            self.assertLessEqual(
                np.sum(gradient * random_rank_one(rng, len(C))), best_slope + 1e-12,
            )

    def test_random_rank_one_is_signed_unit_rank_one(self):
        S = random_rank_one(np.random.default_rng(5), 4)
        self.assertAlmostEqual(np.linalg.norm(S, 'fro'), 1.0)
        self.assertEqual(np.linalg.matrix_rank(S), 1)
        np.testing.assert_allclose(S, S.T)

    def test_direction_comparison_keeps_every_correct_trial(self):
        records = compare_rank_one_directions(
            self.model, self.X, self.y, n_random=3, grid_size=17,
        )
        n_correct = int(np.sum(self.model.predict(self.X) == self.y))
        self.assertEqual(len(records), n_correct)
        for row in records:
            self.assertTrue(row['reference_success'])
            self.assertLessEqual(row['dominant_gradient_cosine'], 1.0 + 1e-12)
            for name in ('dominant', 'dominant_flipped', 'gradient', 'gradient_rank1'):
                self.assertEqual(row[f'{name}_success'], not np.isnan(row[f'{name}_distance']))
            self.assertIn(row['random_success_fraction'], {0.0, 1 / 3, 2 / 3, 1.0})
        # Same seed, same random directions.
        again = compare_rank_one_directions(
            self.model, self.X, self.y, n_random=3, grid_size=17,
        )
        self.assertEqual(
            [r['random_success_fraction'] for r in records],
            [r['random_success_fraction'] for r in again],
        )

    def test_pattern_and_filter_meaning(self):
        # Le filtre w voit sa puissance multipliée par e^{±r} ; la covariance change de (e^{±r}-1)·v·vᵀ.
        C = self.X[self.index]
        S = whitened_log(C, self.model.covmeans_[1])
        eigenvalue, u, S1 = dominant_rank_one(S)
        v, w = pattern_and_filter(C, u)
        r = 0.7
        C_r = tangent_ray(C, S1, r)
        factor = np.exp(np.sign(eigenvalue) * r)
        self.assertAlmostEqual((w @ C_r @ w) / (w @ C @ w), factor, places=8)
        self.assertAlmostEqual(w @ C @ w, 1.0, places=8)
        np.testing.assert_allclose(v, C @ w, atol=1e-10)
        np.testing.assert_allclose(C_r - C, (factor - 1) * np.outer(v, v), atol=1e-9)

    def test_batch_evaluation_reports_both_shares_and_profiles(self):
        records = evaluate_mdm_counterfactuals(self.model, self.X, self.y, grid_size=17)
        for row in records:
            self.assertAlmostEqual(row['retained_length'] ** 2, row['retained_energy'])
            self.assertGreaterEqual(row['retained_length'], row['retained_energy'])
            self.assertAlmostEqual(row['filter_profile'].sum(), 1.0)

    def test_direction_comparison_keeps_going_after_an_error(self):
        calls = {'n': 0}
        real_gradient = mdm_margin_gradient

        def failing_once(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 1:
                raise FloatingPointError('simulated numerical failure')
            return real_gradient(*args, **kwargs)

        with mock.patch('utilities.counterfactuals.mdm_margin_gradient', side_effect=failing_once):
            records = compare_rank_one_directions(self.model, self.X, self.y, n_random=1, grid_size=9)
        n_correct = int(np.sum(self.model.predict(self.X) == self.y))
        self.assertEqual(len(records), n_correct)
        self.assertEqual(records[0]['status'], 'error')
        self.assertIn('simulated', records[0]['error'])
        # Une ligne en erreur a les mêmes colonnes qu'une ligne réussie.
        self.assertEqual(set(records[0]), set(records[1]))
        self.assertFalse(records[0]['dominant_success'])
        self.assertTrue(np.isnan(records[0]['dominant_distance']))
        self.assertTrue(all(row['status'] == 'ok' for row in records[1:]))

    def test_random_directions_do_not_depend_on_other_trials(self):
        full = compare_rank_one_directions(self.model, self.X, self.y, n_random=4, grid_size=9)
        # Fausser l'étiquette du premier essai sélectionné le retire de l'analyse.
        y_changed = self.y.copy()
        first = full[0]['trial_index']
        y_changed[first] = 'b' if self.y[first] == 'a' else 'a'
        reduced = compare_rank_one_directions(self.model, self.X, y_changed, n_random=4, grid_size=9)
        by_index = {row['trial_index']: row for row in full}
        self.assertEqual(len(reduced), len(full) - 1)
        for row in reduced:
            self.assertEqual(row['random_success_fraction'], by_index[row['trial_index']]['random_success_fraction'])
            np.testing.assert_equal(row['random_median_distance'], by_index[row['trial_index']]['random_median_distance'])

    def test_direction_comparison_rejects_invalid_seed(self):
        for seed in (-1, 1.5, None):
            with self.assertRaises(ValueError):
                compare_rank_one_directions(self.model, self.X, self.y, n_random=1, seed=seed)

    def test_batch_evaluation_rejects_misaligned_labels(self):
        with self.assertRaises(ValueError):
            evaluate_mdm_counterfactuals(self.model, self.X, self.y[:-1])


if __name__ == '__main__':
    unittest.main()
