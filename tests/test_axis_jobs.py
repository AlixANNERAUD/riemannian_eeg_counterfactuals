"""Synthetic checks of the sweep jobs on axes, of batches 2 and 3 (no EEG data).

Batch 2: the SPDNet rank-two axes and the axis optimisation. Batch 3: the axes of the cross-subject and
within-subject models, and the reference of random axes.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results
from tests.helpers import requires_torch, shifted_subjects, synthetic_spdnet_task


CHANNELS = np.array(["C3", "C4", "Cz", "Fz"])


def with_channels(data):
    return dict(data, channel_names=CHANNELS)


class RankTwoHelperTests(unittest.TestCase):
    def test_axes_are_sorted_by_magnitude_with_their_sign(self):
        from scripts.sweeps.spdnet_rank_two import rank_two_directions
        rng = np.random.default_rng(0)
        Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        gradient = Q @ np.diag([0.5, -3.0, 2.0, 0.1]) @ Q.T
        directions, axes = rank_two_directions(gradient)
        np.testing.assert_allclose(axes["eigenvalues"][:2], [-3.0, 2.0])
        self.assertAlmostEqual(abs(axes["first_axis"] @ Q[:, 1]), 1.0)
        expected = -3.0 * np.outer(Q[:, 1], Q[:, 1]) + 2.0 * np.outer(Q[:, 2], Q[:, 2])
        np.testing.assert_allclose(directions["rank_two"], expected, atol=1e-12)
        # First-order slope of the rank-two direction: sqrt(3^2 + 2^2).
        unit = directions["rank_two"] / np.linalg.norm(directions["rank_two"])
        self.assertAlmostEqual(float(np.sum(gradient * unit)), np.hypot(3.0, 2.0))

    def test_axis_match_and_sign(self):
        from scripts.sweeps.spdnet_rank_two import axis_match
        first, second = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        mdm_axis = np.array([0.1, -0.9, 0.0])
        mdm_axis /= np.linalg.norm(mdm_axis)
        match = axis_match(first, second, np.array([2.0, -1.5, 0.1]), mdm_axis, mdm_eigenvalue=-0.3)
        self.assertEqual(match["matching_axis"], 2)
        self.assertTrue(match["matching_axis_same_sign"])
        self.assertFalse(match["first_axis_same_sign"])
        self.assertAlmostEqual(match["cosine_plane"], 1.0)


@requires_torch
class SpdnetBatchTwoJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = synthetic_spdnet_task()

    def test_rank_two_rows(self):
        from scripts.sweeps import spdnet_rank_two as job
        with patch.object(job, "prepare_spdnet_task", return_value=self.task):
            rows = pd.DataFrame(job.compute({}, subject=1, split_seed=0, network_seed=42))
        self.assertEqual(len(rows), len(self.task["X_test"]))
        self.assertTrue(rows["status"].eq("ok").all())
        self.assertTrue((rows["first_eigenvalue"].abs() >= rows["second_eigenvalue"].abs()).all())
        self.assertEqual(len(rows.loc[0, "first_axis"].split()), 5)
        # The rank-two slope is never smaller than the slope of the first axis.
        self.assertTrue((rows["rank_two_slope"] >= rows["first_axis_slope"]).all())
        # A failed search keeps an empty distance, never an invented one.
        self.assertTrue(rows.loc[~rows["rank_two_success"], "rank_two_distance"].isna().all())

    def test_axis_optimisation_rows(self):
        from scripts.sweeps import spdnet_axis_optimisation as job
        with patch.object(job, "prepare_spdnet_task", return_value=self.task), \
                patch.object(job, "MAX_ITERATIONS", 3):
            rows = pd.DataFrame(job.compute({}, subject=1, split_seed=0, network_seed=42))
        self.assertTrue(rows["status"].eq("ok").all())
        flipped = np.isfinite(rows["gradient_initial_distance"])
        self.assertTrue((rows.loc[flipped, "gradient_distance"] <= rows.loc[flipped, "gradient_initial_distance"]).all())
        self.assertTrue(rows.loc[~flipped, "gradient_distance"].map(np.isinf).all())
        self.assertTrue(rows.loc[flipped, "gradient_verified"].all())
        verified = rows["gradient_verified"]
        np.testing.assert_allclose(rows.loc[verified, "gradient_verified_distance"],
                                   rows.loc[verified, "gradient_distance"], atol=2e-6)


class RecentringMappingTests(unittest.TestCase):
    def setUp(self):
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        data = shifted_subjects()
        self.matrices = data["covariances"][data["subjects"] == 2]
        self.mean = riemannian_mean(self.matrices)
        self.C = self.matrices[3]
        self.C_whitened = whiten(self.C[None], self.mean)[0]

    def test_rotation_is_orthogonal_and_maps_the_ray(self):
        from pyriemann.geometry.base import sqrtm

        from scripts.sweeps.cross_subject_axes_mdm import pattern, recentring_rotation
        from utilities.rank_one_optimization import rank_one_counterfactual
        Q = recentring_rotation(self.C, self.mean)
        np.testing.assert_allclose(Q @ Q.T, np.eye(4), atol=1e-10)
        u_whitened = np.array([0.5, -0.5, 0.5, 0.5])
        root = sqrtm(self.mean)
        moved = root @ rank_one_counterfactual(self.C_whitened, u_whitened, -1, 0.7) @ root
        np.testing.assert_allclose(moved, rank_one_counterfactual(self.C, Q.T @ u_whitened, -1, 0.7), atol=1e-10)
        # Pattern of the original trial: v = M^1/2 C~^1/2 u~ = C^1/2 Qᵀ u~.
        np.testing.assert_allclose(root @ pattern(self.C_whitened, u_whitened), pattern(self.C, Q.T @ u_whitened),
                                   atol=1e-10)

    def test_mapped_gradient_is_the_gradient_on_the_original_trial(self):
        from pyriemann.classification import MDM
        from pyriemann.geometry.base import sqrtm

        from scripts.sweeps.cross_subject_axes_mdm import recentring_rotation
        from scripts.sweeps.leave_one_subject_out_recentred import whiten
        from utilities.counterfactuals import mdm_margin_gradient
        data = shifted_subjects()
        labels = data["labels"][data["subjects"] == 2]
        cross = MDM(metric="riemann").fit(whiten(self.matrices, self.mean), labels)
        # The same classifier on the original trials: centres moved back by the congruence M^1/2.
        original = MDM(metric="riemann").fit(self.matrices, labels)
        root = sqrtm(self.mean)
        original.covmeans_ = root @ cross.covmeans_ @ root
        Q = recentring_rotation(self.C, self.mean)
        mapped = Q.T @ mdm_margin_gradient(cross, self.C_whitened, "right_hand") @ Q
        np.testing.assert_allclose(mapped, mdm_margin_gradient(original, self.C, "right_hand"), atol=1e-9)

    def test_pattern_columns(self):
        from scripts.sweeps.cross_subject_axes_mdm import pattern_columns
        columns = pattern_columns("cross", np.array([1.0, 2.0, 0.0, 1.0]), CHANNELS)
        self.assertEqual(columns["cross_top_electrode"], "C4")
        self.assertAlmostEqual(columns["cross_share_c3"], 1 / 6)
        self.assertAlmostEqual(columns["cross_share_c4"], 4 / 6)
        self.assertAlmostEqual(sum(columns[f"cross_share_{region}"] for region in merge_results.REGION_NAMES), 1.0)


class MdmAxesJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import cross_subject_axes_mdm as job
        cls.rows = pd.DataFrame(job.compute(with_channels(shifted_subjects(trials_per_session=20)), test_subject=3))

    def test_rows_and_ranges(self):
        rows = self.rows
        self.assertFalse(rows.empty)
        self.assertTrue(rows["status"].eq("ok").all())
        self.assertEqual(set(rows["protocol"]), {"other_session", "split_0"})
        for column in ("cosine_axis", "cosine_pattern", "cosine_axis_without_mapping"):
            self.assertTrue(rows[column].between(0, 1 + 1e-12).all())
        self.assertLess(rows["rotation_orthogonality_error"].max(), 1e-8)
        # The gradient axis can fail inside the budget: most trials flip, not all.
        self.assertGreater(np.isfinite(rows["within_own_distance"]).mean(), 0.5)
        other = rows[rows["protocol"] == "other_session"]
        self.assertTrue((other["protocol_trials"] == 20).all())
        self.assertEqual(len(rows.loc[0, "cross_pattern"].split()), 4)

    def test_summary_and_merge(self):
        trials = self.rows.assign(test_subject=3)
        tables = merge_results.merge_mdm_axes(trials)
        summary = tables["cross_subject_axes_mdm_summary.csv"]
        self.assertEqual(set(summary["scope"]), {"all", "3"})
        row = summary[(summary["scope"] == "all") & (summary["protocol"] == "other_session")].iloc[0]
        self.assertEqual(row["trials"], int((trials["protocol"] == "other_session").sum()))
        self.assertTrue(0 <= row["cosine_pattern_shuffled_median"] <= 1)
        self.assertNotIn("cross_pattern", tables["cross_subject_axes_mdm_trials.csv.gz"].columns)
        self.assertEqual(len(tables["cross_subject_axes_mdm_patterns.csv.gz"]), len(trials))
        # One accuracy row per within-subject model: two session models and the split model.
        accuracy = tables["cross_subject_axes_mdm_accuracy.csv"]
        self.assertEqual(sorted(accuracy["within_model"]), ["split_0", "trained_on_0train", "trained_on_1test"])
        self.assertEqual(accuracy["both_correct_trials"].sum(), len(trials))


class ShuffledCosineTests(unittest.TestCase):
    def test_each_trial_is_paired_with_the_next_trial_of_its_group(self):
        trials = pd.DataFrame({"protocol": ["a", "a", "a"], "target_class": ["x", "x", "x"],
                               "first": ["1 0", "0 1", "1 1"], "second": ["1 0", "0 1", "1 0"]})
        values = merge_results.shuffled_cosine(trials, "first", "second")
        # Rolled second patterns: (1 0), (1 0), (0 1).
        np.testing.assert_allclose(values, [1.0, 0.0, 1 / np.sqrt(2)])
        single = pd.DataFrame({"protocol": ["a"], "target_class": ["x"], "first": ["1 0"], "second": ["0 1"]})
        self.assertTrue(merge_results.shuffled_cosine(single, "first", "second").isna().all())

    def test_paired_baseline(self):
        trials = pd.DataFrame({"protocol": ["a", "a", "a"], "target_class": ["x", "x", "x"],
                               "cosine": [1.0, 0.5, 0.9], "first": ["1 0", "0 1", "1 1"],
                               "second": ["1 0", "0 1", "1 0"]})
        columns = merge_results.baseline_columns(trials, "cosine", "first", "second", "pattern")
        self.assertEqual(columns["pattern_paired_trials"], 3)
        # Differences: 1 - 1, 0.5 - 0, 0.9 - 0.707.
        self.assertAlmostEqual(columns["pattern_above_shuffled_share"], 2 / 3)
        self.assertAlmostEqual(columns["pattern_minus_shuffled_median"], 0.9 - 1 / np.sqrt(2))


@requires_torch
class SpdnetAxesJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import cross_subject_axes_spdnet as job
        from utilities.classification.spdnet import build_spdnet
        from utilities.spdnet_counterfactuals import freeze_spdnet_float64

        def untrained(X, y_int, network_seed):
            return freeze_spdnet_float64(build_spdnet(X.shape[1], seed=network_seed).eval())

        data = with_channels(shifted_subjects(trials_per_session=20))
        with patch.object(job, "train_frozen", untrained):
            cls.rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=4))

    def test_named_axes(self):
        from scripts.sweeps.cross_subject_axes_spdnet import named_axes
        Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((4, 4)))
        axes, values, _ = named_axes(Q @ np.diag([0.5, -3.0, 2.0, 0.1]) @ Q.T)
        np.testing.assert_allclose(values, [-3.0, 2.0, 0.5, 0.1])
        self.assertAlmostEqual(abs(axes["first"] @ Q[:, 1]), 1.0)
        self.assertAlmostEqual(abs(axes["positive"] @ Q[:, 2]), 1.0)
        self.assertAlmostEqual(abs(axes["negative"] @ Q[:, 1]), 1.0)

    def test_rows_and_summary(self):
        rows = self.rows
        if rows.empty:
            self.skipTest("the untrained networks classify no trial correctly")
        self.assertTrue(rows["status"].eq("ok").all())
        for axis in ("first", "positive", "negative"):
            self.assertTrue(rows[f"cosine_{axis}_pattern"].between(0, 1 + 1e-12).all())
        self.assertTrue((rows["cosine_plane"] >= rows["cosine_first_axis"] - 1e-12).all())
        self.assertLess(rows["rotation_orthogonality_error"].max(), 1e-8)
        trials = rows.assign(test_subject=3, network_seed=4)
        tables = merge_results.merge_spdnet_axes(trials)
        summary = tables["cross_subject_axes_spdnet_summary.csv"]
        self.assertIn("cosine_negative_pattern_above_shuffled_share", summary.columns)
        self.assertEqual(len(tables["cross_subject_axes_spdnet_patterns.csv.gz"].columns), 4 + 6)
        self.assertFalse(any(column.endswith("_pattern") and column.startswith(("cross", "within"))
                             for column in tables["cross_subject_axes_spdnet_trials.csv.gz"].columns))


class RandomAxisReferenceTests(unittest.TestCase):
    def test_medians_follow_the_beta_distributions(self):
        from scipy.stats import beta

        from scripts.sweeps.random_axis_reference import random_axis_reference
        result = random_axis_reference(dimension=22, samples=200000, seed=0)
        # cos^2 of two random unit axes ~ Beta(1/2, (d - 1) / 2); squared projection on a plane ~ Beta(1, (d - 2) / 2).
        self.assertAlmostEqual(result["median_cosine"], float(np.sqrt(beta.median(0.5, 10.5))), places=2)
        self.assertAlmostEqual(result["median_plane_projection"], float(np.sqrt(beta.median(1.0, 10.0))), places=2)

    def test_the_seed_fixes_the_result(self):
        from scripts.sweeps.random_axis_reference import random_axis_reference
        self.assertEqual(random_axis_reference(5, 1000, 3), random_axis_reference(5, 1000, 3))


if __name__ == "__main__":
    unittest.main()
