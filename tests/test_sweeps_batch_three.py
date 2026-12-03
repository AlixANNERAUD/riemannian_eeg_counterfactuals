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


if __name__ == "__main__":
    unittest.main()
