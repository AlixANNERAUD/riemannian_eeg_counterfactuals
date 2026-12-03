"""Synthetic checks of the batch 3 sweep jobs and of their merge summaries (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, tasks
from tests.test_sweeps import shifted_subjects


def fake_train_and_predict(calls=None):
    """Replacement of `train_and_predict` that fits an MDM instead of a network."""
    from utilities.classification.mdm import evaluate_mdm

    def train_and_predict(X_train, y_train, X_test, network_seed):
        if calls is not None:
            calls.append({"X_train": X_train, "X_test": X_test})
        _, predictions, _ = evaluate_mdm(X_train, y_train, X_test)
        return predictions, [1.0, 0.5], 0.1

    return train_and_predict


# ---------------------------------------------------------------------------
# Job 9: unbalanced test classes
# ---------------------------------------------------------------------------

class UnbalancedDrawTests(unittest.TestCase):
    def test_draw_has_the_requested_class_counts(self):
        from scripts.sweeps.unbalanced_recentring import draw_unbalanced
        labels = np.array(["right_hand"] * 10 + ["left_hand"] * 10)
        candidates = np.arange(2, 20)
        chosen = draw_unbalanced(labels, candidates, 10, 0.3, np.random.default_rng(0))
        self.assertEqual(len(np.unique(chosen)), 10)
        self.assertTrue(np.all(np.diff(chosen) > 0))
        self.assertTrue(np.isin(chosen, candidates).all())
        self.assertEqual(int(np.sum(labels[chosen] == "right_hand")), 3)

    def test_draw_rejects_an_impossible_share(self):
        from scripts.sweeps.unbalanced_recentring import draw_unbalanced
        labels = np.array(["right_hand"] * 4 + ["left_hand"] * 10)
        with self.assertRaises(ValueError):
            draw_unbalanced(labels, np.arange(14), 10, 0.9, np.random.default_rng(0))

    def test_real_sizes_give_exact_counts(self):
        from scripts.sweeps import unbalanced_recentring as job
        for share in job.SHARES:
            for size, limit in ((job.ALL_SESSIONS_SIZE, 144), (job.SECOND_SESSION_SIZE, 72)):
                right = int(round(size * share))
                self.assertAlmostEqual(right, size * share)
                self.assertLessEqual(max(right, size - right), limit)


class UnbalancedJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import unbalanced_recentring as job
        cls.job = job
        cls.data = shifted_subjects()
        cls.calls = []
        with patch.object(job, "train_and_predict", fake_train_and_predict(cls.calls)), \
                patch.object(job, "ALL_SESSIONS_SIZE", 10), patch.object(job, "SECOND_SESSION_SIZE", 6), \
                patch.object(job, "DRAWS", 2):
            cls.rows = pd.DataFrame(job.compute(cls.data, test_subject=3, network_seed=42))
            cls.other_seed = pd.DataFrame(job.compute(cls.data, test_subject=3, network_seed=0))

    def test_rows_cover_every_variant_share_and_draw(self):
        self.assertEqual(len(self.rows), 3 + len(self.job.SHARES) * 2 * 5)
        self.assertEqual(set(self.rows["variant"]), set(merge_results.UNBALANCED_VARIANTS))
        complete = self.rows[self.rows["draw"] == -1]
        self.assertEqual(list(complete["test_trials"]), [24, 24, 12])
        self.assertTrue(complete["requested_share"].isna().all())

    def test_true_share_follows_the_requested_share(self):
        drawn = self.rows[self.rows["draw"] >= 0]
        expected = (drawn["test_trials"] * drawn["requested_share"]).round() / drawn["test_trials"]
        np.testing.assert_allclose(drawn["test_right_hand_share"], expected)
        self.assertEqual(set(drawn.loc[drawn["variant"].str.endswith("second_session"), "test_trials"]), {6})

    def test_test_sets_do_not_depend_on_the_network_seed(self):
        np.testing.assert_allclose(self.rows["test_right_hand_share"], self.other_seed["test_right_hand_share"])
        np.testing.assert_allclose(self.rows["mdm_accuracy"], self.other_seed["mdm_accuracy"])

    def test_one_training_per_model(self):
        # Two models per task (raw and recentred), two tasks.
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(len(self.calls[0]["X_test"]), 24 + len(self.job.SHARES) * 2 * (10 + 6))

    def test_recentring_mean_distance(self):
        rows = self.rows.set_index("variant")
        self.assertAlmostEqual(rows.loc["unsupervised_all_trials", "recentring_mean_distance"], 0.0, places=8)
        self.assertTrue(np.isnan(rows.loc["raw_all_trials", "recentring_mean_distance"]))
        calibration = self.rows[self.rows["variant"] == "calibration_second_session"]
        self.assertEqual(calibration["recentring_mean_distance"].nunique(), 1)
        self.assertTrue((calibration["mean_trials"] == 12).all())


class UnbalancedSummaryTests(unittest.TestCase):
    def rows(self):
        rows = []
        for subject in (1, 2):
            for seed in (42, 0):
                for variant, original in merge_results.UNBALANCED_REPEATS.items():
                    rows.append({"test_subject": subject, "network_seed": seed, "variant": variant,
                                 "requested_share": np.nan, "draw": -1, "test_trials": 24,
                                 "test_right_hand_share": 0.5, "recentring_mean_distance": 0.0,
                                 **{column: 0.6 for column in merge_results.LOSO_COLUMNS}})
                for draw in (0, 1):
                    rows.append({"test_subject": subject, "network_seed": seed, "variant": "unsupervised_all_sessions",
                                 "requested_share": 0.1, "draw": draw, "test_trials": 10,
                                 "test_right_hand_share": 0.1, "recentring_mean_distance": 0.3,
                                 "spdnet_accuracy": 0.8, "spdnet_balanced_accuracy": 0.7,
                                 "spdnet_right_hand_share": 0.3, "mdm_accuracy": 0.9,
                                 "mdm_balanced_accuracy": 0.5, "mdm_right_hand_share": 0.0})
        return pd.DataFrame(rows)

    def test_summary_means_and_share_error(self):
        summary = pd.DataFrame(merge_results.summarise_unbalanced(self.rows()))
        row = summary[(summary["variant"] == "unsupervised_all_sessions")].iloc[0]
        self.assertEqual(row["requested_share"], "0.1")
        self.assertEqual(row["runs"], 8)
        self.assertAlmostEqual(row["spdnet_share_error"], 0.2)
        self.assertAlmostEqual(row["mdm_absolute_share_error"], 0.1)
        complete = summary[summary["variant"] == "raw_all_trials"].iloc[0]
        self.assertEqual(complete["requested_share"], "all")

    def test_complete_sets_are_compared_with_job_five(self):
        rows = self.rows()
        job_five = rows[rows["draw"] == -1].copy()
        job_five["variant"] = job_five["variant"].map(merge_results.UNBALANCED_REPEATS)
        self.assertEqual(merge_results.compare_unbalanced_with_job_five(rows, job_five), 0.0)
        job_five.loc[job_five.index[0], "mdm_accuracy"] += 0.05
        self.assertAlmostEqual(merge_results.compare_unbalanced_with_job_five(rows, job_five), 0.05)


# ---------------------------------------------------------------------------
# Job 10: Riemannian Procrustes analysis
# ---------------------------------------------------------------------------

class ProcrustesHelperTests(unittest.TestCase):
    def test_stretching_gives_a_dispersion_of_one_and_keeps_the_mean(self):
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import dispersion, stretch, stretch_power
        data = shifted_subjects()
        matrices = data["covariances"][data["subjects"] == 1]
        recentred = whiten(matrices, riemannian_mean(matrices))
        stretched = stretch(recentred, stretch_power(recentred))
        self.assertAlmostEqual(dispersion(stretched), 1.0, places=8)
        np.testing.assert_allclose(riemannian_mean(stretched), np.eye(4), atol=1e-6)

    def test_dispersion_is_the_mean_squared_distance_to_the_identity(self):
        from pyriemann.geometry.distance import distance_riemann

        from scripts.sweeps.procrustes_alignment import dispersion
        matrices = shifted_subjects()["covariances"][:5]
        expected = np.mean([distance_riemann(matrix, np.eye(4)) ** 2 for matrix in matrices])
        self.assertAlmostEqual(dispersion(matrices), expected, places=8)

    def test_rotation_recovers_a_known_rotation(self):
        from pyriemann.geometry.distance import distance_riemann
        from pyriemann.geometry.mean import mean_riemann

        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import rotate_sources
        data = shifted_subjects()
        mask = data["subjects"] == 1
        target = whiten(data["covariances"][mask], riemannian_mean(data["covariances"][mask]))
        labels = data["labels"][mask]
        rotation, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((4, 4)))
        source = rotation @ target @ rotation.T
        rotated, rotations = rotate_sources(source, labels, np.full(len(source), 2), target, labels)
        for label in np.unique(labels):
            before = distance_riemann(mean_riemann(source[labels == label]), mean_riemann(target[labels == label]))
            after = distance_riemann(mean_riemann(rotated[labels == label]), mean_riemann(target[labels == label]))
            self.assertGreater(before, 0.1)
            self.assertLess(after, 1e-3)
        np.testing.assert_allclose(rotations[2] @ rotations[2].T, np.eye(4), atol=1e-8)


class ProcrustesJobTests(unittest.TestCase):
    def test_rows_variants_and_calibration_statistics(self):
        from scripts.sweeps import procrustes_alignment as job
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        calls = []
        data = shifted_subjects()
        with patch.object(job, "train_and_predict", fake_train_and_predict(calls)):
            rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))
        self.assertEqual(list(rows["variant"]), list(merge_results.PROCRUSTES_VARIANTS))
        self.assertTrue((rows["test_trials"] == 12).all())
        self.assertEqual(len(calls), 5)
        # Recentred models: second session whitened by the first-session mean, then by its own mean.
        subject = data["subjects"] == 3
        covariances, sessions = data["covariances"][subject], data["sessions"][subject]
        second = covariances[sessions == "1test"]
        np.testing.assert_allclose(calls[1]["X_test"][:12],
                                   whiten(second, riemannian_mean(covariances[sessions == "0train"])))
        np.testing.assert_allclose(calls[1]["X_test"][12:], whiten(second, riemannian_mean(second)))
        # The within-subject models train on the first session only.
        self.assertEqual(len(calls[4]["X_train"]), 12)
        self.assertTrue((rows["rotation_determinant_min"].abs() > 0.99).all())
        self.assertTrue((rows["rotation_orthogonality_error"] < 1e-8).all())


class ProcrustesSummaryTests(unittest.TestCase):
    def test_summary_has_one_block_per_variant_and_the_bias(self):
        rows = []
        for variant in merge_results.PROCRUSTES_VARIANTS:
            for subject in (1, 2):
                for seed, share in ((42, 0.6), (0, 0.2)):
                    rows.append({"variant": variant, "test_subject": subject, "network_seed": seed,
                                 **{column: 0.7 for column in merge_results.LOSO_COLUMNS},
                                 "spdnet_right_hand_share": share, "mdm_right_hand_share": 0.5})
        table = merge_results.summarise_procrustes(pd.DataFrame(rows))
        self.assertEqual(len(table), len(merge_results.PROCRUSTES_VARIANTS) * 3)
        overall = table[(table["variant"] == "within_subject") & (table["test_subject"] == "all")].iloc[0]
        self.assertAlmostEqual(overall["spdnet_bias"], 0.2)
        self.assertAlmostEqual(overall["mdm_bias"], 0.0)


# ---------------------------------------------------------------------------
# Job 11: larger budgets
# ---------------------------------------------------------------------------

class BudgetJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_minimum_margin as job
        from tests.test_counterfactuals import two_class_dataset

        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        data = {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}
        cls.rows = {}
        with patch.object(job, "MAX_ITERATIONS", 5):
            for multiplier in (1, 3):
                cls.rows[multiplier] = pd.DataFrame(job.compute(data, subject=1, split_seed=0, minimum_margin=0.5,
                                                                budget_multiplier=multiplier))

    def test_grid_keeps_the_step_of_the_one_budget(self):
        self.assertTrue((self.rows[1]["grid_size"] == 65).all())
        self.assertTrue((self.rows[3]["grid_size"] == 193).all())
        np.testing.assert_allclose(self.rows[3]["search_budget"], 3 * self.rows[3]["budget"])
        np.testing.assert_allclose(self.rows[3]["budget"], self.rows[1]["budget"])

    def test_a_larger_budget_keeps_the_flips_and_finds_more(self):
        one, three = self.rows[1], self.rows[3]
        flipped = np.isfinite(one["gradient_distance"])
        self.assertTrue(np.isfinite(three.loc[flipped, "gradient_distance"]).all())
        np.testing.assert_allclose(three.loc[flipped, "gradient_distance"], one.loc[flipped, "gradient_distance"],
                                   atol=1e-8)
        self.assertGreater(np.isfinite(three["gradient_distance"]).sum(), flipped.sum())
        found = np.isfinite(three["optimised_distance"])
        self.assertTrue(three.loc[found, "optimised_verified"].all())
        self.assertTrue((three.loc[found, "optimised_distance"] <= three.loc[found, "search_budget"]).all())

    def test_a_multiplier_below_one_is_rejected(self):
        from scripts.sweeps import mdm_minimum_margin as job
        from tests.test_counterfactuals import two_class_dataset
        X, y = two_class_dataset(seed=2, n_per_class=5, n_channels=3)
        data = {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}
        with self.assertRaises(ValueError):
            job.compute(data, subject=1, split_seed=0, minimum_margin=0.1, budget_multiplier=0)

    def test_summary_and_comparison_with_job_eight(self):
        merged = pd.concat([rows.assign(subject=1, split_seed=0, minimum_margin=0.5, budget_multiplier=multiplier)
                            for multiplier, rows in self.rows.items()], ignore_index=True)
        check = merge_results.compare_budget_with_job_eight(merged, self.rows[1].assign(
            subject=1, split_seed=0, minimum_margin=0.5))
        self.assertTrue(check["gradient_same_failures"])
        self.assertEqual(check["gradient_largest_difference"], 0.0)
        merged = merge_results.add_one_budget_distance(merged)
        summary = pd.DataFrame(merge_results.summarise_budget(merged)).set_index("budget_multiplier")
        self.assertEqual(summary.loc[1, "new_flips"], 0)
        self.assertGreater(summary.loc[3, "new_flips"], 0)
        self.assertGreaterEqual(summary.loc[3, "optimised_flip_rate"], summary.loc[1, "optimised_flip_rate"])
        self.assertLess(summary.loc[3, "gradient_largest_difference_with_one_budget"], 1e-8)


if __name__ == "__main__":
    unittest.main()
