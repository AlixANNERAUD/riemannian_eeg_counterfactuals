"""Synthetic checks of the recentring and Procrustes jobs of batches 2 and 3 (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results
from scripts.sweeps.summary_statistics import bootstrap_interval
from tests.helpers import run_with_fake_network, shifted_subjects, shuffle_second_session_labels


class RecentringTests(unittest.TestCase):
    def test_whitening_moves_the_riemannian_mean_to_the_identity(self):
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        data = shifted_subjects()
        matrices = data["covariances"][data["subjects"] == 2]
        whitened = whiten(matrices, riemannian_mean(matrices))
        np.testing.assert_allclose(riemannian_mean(whitened), np.eye(4), atol=1e-6)

    def test_each_group_is_recentred_by_its_own_mean(self):
        from scripts.sweeps.leave_one_subject_out_recentred import recentre_by_group, riemannian_mean
        data = shifted_subjects()
        recentred = recentre_by_group(data["covariances"], data["subjects"])
        for subject in (1, 2, 3):
            mean = riemannian_mean(recentred[data["subjects"] == subject])
            np.testing.assert_allclose(mean, np.eye(4), atol=1e-6)

    def test_task_rows_and_label_free_test_recentring(self):
        from scripts.sweeps import leave_one_subject_out_recentred as job

        calls = []
        data = shifted_subjects()
        rows = run_with_fake_network(job, data, calls)
        shuffled = dict(data, labels=data["labels"].copy())
        test = shuffled["subjects"] == 3
        shuffled["labels"][test] = shuffled["labels"][test][::-1]
        run_with_fake_network(job, shuffled, calls)
        self.assertEqual(list(rows["variant"]), list(merge_results.LOSO_VARIANTS))
        self.assertEqual(list(rows["test_trials"]), [24, 12, 24, 12])
        # The fake network equals the MDM, so both models agree on every variant.
        np.testing.assert_allclose(rows["spdnet_accuracy"], rows["mdm_accuracy"])
        # The test labels do not change the recentred test matrices.
        np.testing.assert_allclose(calls[1]["X_test"], calls[3]["X_test"])
        # Calibration: the second session is whitened by the mean of the first session.
        covariances = data["covariances"][data["subjects"] == 3]
        sessions = data["sessions"][data["subjects"] == 3]
        expected = job.whiten(covariances[sessions == "1test"],
                              job.riemannian_mean(covariances[sessions == "0train"]))
        np.testing.assert_allclose(calls[1]["X_test"][24:], expected)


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
        with patch.object(job, "ALL_SESSIONS_SIZE", 10), patch.object(job, "SECOND_SESSION_SIZE", 6), \
                patch.object(job, "DRAWS", 2):
            cls.rows = run_with_fake_network(job, cls.data, cls.calls)
            cls.other_seed = run_with_fake_network(job, cls.data, cls.calls, network_seed=0)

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

    def test_mdm_standard_deviation_counts_each_distinct_result_once(self):
        rows = self.rows()
        drawn = rows["variant"] == "unsupervised_all_sessions"
        # The MDM result of a draw is the same for every network seed. The SPDNet result is not.
        rows.loc[drawn, "mdm_balanced_accuracy"] = rows.loc[drawn, "draw"] * 0.1 + rows.loc[drawn, "test_subject"] * 0.01
        rows.loc[drawn, "spdnet_balanced_accuracy"] = rows.loc[drawn, "network_seed"] * 0.001 + rows.loc[drawn, "draw"]
        summary = pd.DataFrame(merge_results.summarise_unbalanced(rows))
        row = summary[summary["variant"] == "unsupervised_all_sessions"].iloc[0]
        distinct = rows[drawn].drop_duplicates(["test_subject", "draw"])
        self.assertEqual(len(distinct), 4)
        self.assertEqual(row["mdm_distinct_runs"], 4)
        self.assertAlmostEqual(row["mdm_balanced_accuracy_std"], distinct["mdm_balanced_accuracy"].std())
        self.assertAlmostEqual(row["spdnet_balanced_accuracy_std"], rows[drawn]["spdnet_balanced_accuracy"].std())
        self.assertNotAlmostEqual(row["mdm_balanced_accuracy_std"], rows[drawn]["mdm_balanced_accuracy"].std())

    def test_complete_sets_are_compared_with_job_five(self):
        rows = self.rows()
        job_five = rows[rows["draw"] == -1].copy()
        job_five["variant"] = job_five["variant"].map(merge_results.UNBALANCED_REPEATS)
        repeats = merge_results.UNBALANCED_REPEATS
        self.assertEqual(merge_results.largest_repeat_difference(rows, job_five, repeats), 0.0)
        job_five.loc[job_five.index[0], "mdm_accuracy"] += 0.05
        self.assertAlmostEqual(merge_results.largest_repeat_difference(rows, job_five, repeats), 0.05)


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


class WithinSubjectRecentredTests(unittest.TestCase):
    def test_each_session_uses_its_own_statistics(self):
        from scripts.sweeps import within_subject_recentred as job
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import align_domain, stretch_power
        calls = []
        data = shifted_subjects()
        rows = run_with_fake_network(job, data, calls)
        self.assertEqual(list(rows["variant"]), list(merge_results.WITHIN_VARIANTS))
        self.assertTrue((rows["train_trials"] == 12).all())
        self.assertTrue((rows["test_trials"] == 12).all())
        subject = data["subjects"] == 3
        covariances, sessions = data["covariances"][subject], data["sessions"][subject]
        first, second = covariances[sessions == "0train"], covariances[sessions == "1test"]
        first_mean, second_mean = riemannian_mean(first), riemannian_mean(second)
        # Raw models: no alignment.
        np.testing.assert_allclose(calls[0]["X_train"], first)
        np.testing.assert_allclose(calls[0]["X_test"], second)
        # Recentred models: each session whitened by its own mean. No other subject is used.
        np.testing.assert_allclose(calls[1]["X_train"], whiten(first, first_mean))
        np.testing.assert_allclose(calls[1]["X_test"], whiten(second, second_mean))
        np.testing.assert_allclose(riemannian_mean(calls[1]["X_train"]), np.eye(4), atol=1e-6)
        np.testing.assert_allclose(riemannian_mean(calls[1]["X_test"]), np.eye(4), atol=1e-6)
        # Stretched models: each session also stretched with its own dispersion.
        first_power = stretch_power(whiten(first, first_mean))
        second_power = stretch_power(whiten(second, second_mean))
        np.testing.assert_allclose(calls[2]["X_train"], align_domain(first, first_mean, first_power))
        np.testing.assert_allclose(calls[2]["X_test"], align_domain(second, second_mean, second_power))

    def test_labels_of_the_second_session_do_not_change_alignment_or_predictions(self):
        from scripts.sweeps import within_subject_recentred as job
        data = shifted_subjects()
        shuffled = dict(data, labels=shuffle_second_session_labels(data, test_subject=3))
        self.assertTrue(np.any(shuffled["labels"] != data["labels"]))
        calls, shuffled_calls = [], []
        rows = run_with_fake_network(job, data, calls)
        shuffled_rows = run_with_fake_network(job, shuffled, shuffled_calls)
        for call, shuffled_call in zip(calls, shuffled_calls):
            np.testing.assert_array_equal(call["X_train"], shuffled_call["X_train"])
            np.testing.assert_array_equal(call["X_test"], shuffled_call["X_test"])
        np.testing.assert_array_equal(rows["mdm_right_hand_share"], shuffled_rows["mdm_right_hand_share"])

    def test_summary_and_comparison_with_job_ten(self):
        rows = []
        for variant in merge_results.WITHIN_VARIANTS:
            for subject in (1, 2):
                for seed in (42, 0):
                    rows.append({"variant": variant, "test_subject": subject, "network_seed": seed,
                                 **{column: 0.7 for column in merge_results.LOSO_COLUMNS}})
        rows = pd.DataFrame(rows)
        table = merge_results.summarise_procrustes(rows, merge_results.WITHIN_VARIANTS)
        self.assertEqual(len(table), len(merge_results.WITHIN_VARIANTS) * 3)
        job_ten = rows[rows["variant"] == "within_subject"].copy()
        repeats = {"within_subject": "within_subject"}
        self.assertEqual(merge_results.largest_repeat_difference(rows, job_ten, repeats), 0.0)
        job_ten["mdm_accuracy"] += 0.25
        self.assertAlmostEqual(merge_results.largest_repeat_difference(rows, job_ten, repeats), 0.25)
        self.assertTrue(np.isnan(merge_results.largest_repeat_difference(rows, None, repeats)))


class ProcrustesJobTests(unittest.TestCase):
    def test_rows_variants_and_calibration_statistics(self):
        from scripts.sweeps import procrustes_alignment as job
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        calls = []
        data = shifted_subjects()
        rows = run_with_fake_network(job, data, calls)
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


class LabelLeakageTests(unittest.TestCase):
    """The labels of the second session of the test subject must not change any alignment or prediction."""

    def run_procrustes(self, data):
        from scripts.sweeps import procrustes_alignment as job
        calls = []
        rows = run_with_fake_network(job, data, calls)
        return calls, rows

    def test_procrustes_alignment_and_predictions_do_not_use_second_session_labels(self):
        data = shifted_subjects()
        shuffled = dict(data, labels=shuffle_second_session_labels(data, test_subject=3))
        self.assertTrue(np.any(shuffled["labels"] != data["labels"]))
        calls, rows = self.run_procrustes(data)
        shuffled_calls, shuffled_rows = self.run_procrustes(shuffled)
        self.assertEqual(len(calls), len(shuffled_calls))
        for call, shuffled_call in zip(calls, shuffled_calls):
            np.testing.assert_array_equal(call["X_train"], shuffled_call["X_train"])
            np.testing.assert_array_equal(call["X_test"], shuffled_call["X_test"])
        # The rotation matrices (summarised in these columns) and the predictions are the same.
        for column in ("rotation_distance_mean", "rotation_determinant_min", "rotation_orthogonality_error",
                       "session_mean_distance", "target_first_dispersion", "target_second_dispersion",
                       "mdm_right_hand_share", "spdnet_right_hand_share"):
            np.testing.assert_array_equal(rows[column], shuffled_rows[column], err_msg=column)
        # Only the scores change, because they compare the predictions with the labels.
        self.assertTrue(np.any(rows["mdm_accuracy"] != shuffled_rows["mdm_accuracy"]))

    def test_the_check_detects_the_labels_that_the_rotation_does_use(self):
        data = shifted_subjects()
        labels = data["labels"].copy()
        first = np.flatnonzero((data["subjects"] == 3) & (data["sessions"] == "0train"))
        labels[first] = np.where(labels[first] == "left_hand", "right_hand", "left_hand")
        _, rows = self.run_procrustes(data)
        _, flipped_rows = self.run_procrustes(dict(data, labels=labels))
        rotated = rows["variant"].str.startswith("rotated")
        self.assertFalse(np.allclose(rows.loc[rotated, "rotation_distance_mean"],
                                     flipped_rows.loc[rotated, "rotation_distance_mean"]))

    def test_unbalanced_recentring_does_not_use_second_session_labels_after_the_draw(self):
        from scripts.sweeps import unbalanced_recentring as job

        def draw_without_labels(labels, candidates, size, share, rng):
            return np.sort(rng.choice(np.asarray(candidates), size, replace=False))

        def run(data):
            calls = []
            with patch.object(job, "draw_unbalanced", draw_without_labels), \
                    patch.object(job, "ALL_SESSIONS_SIZE", 10), patch.object(job, "SECOND_SESSION_SIZE", 6), \
                    patch.object(job, "DRAWS", 2):
                return calls, run_with_fake_network(job, data, calls)

        data = shifted_subjects()
        shuffled = dict(data, labels=shuffle_second_session_labels(data, test_subject=3))
        calls, rows = run(data)
        shuffled_calls, shuffled_rows = run(shuffled)
        for call, shuffled_call in zip(calls, shuffled_calls):
            np.testing.assert_array_equal(call["X_train"], shuffled_call["X_train"])
            np.testing.assert_array_equal(call["X_test"], shuffled_call["X_test"])
        for column in ("recentring_mean_distance", "mdm_right_hand_share", "spdnet_right_hand_share"):
            np.testing.assert_array_equal(rows[column].to_numpy(), shuffled_rows[column].to_numpy(),
                                          err_msg=column)
        self.assertTrue(np.any(rows["mdm_accuracy"] != shuffled_rows["mdm_accuracy"]))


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


class SubjectComparisonTests(unittest.TestCase):
    def runs(self):
        rows = []
        gains = {1: 0.10, 2: 0.04, 3: -0.02, 4: 0.08}
        for subject, gain in gains.items():
            for seed, noise in ((42, -0.01), (0, 0.0), (1, 0.01)):
                for variant, offset in (("variant_a", gain), ("variant_b", 0.0)):
                    rows.append({"variant": variant, "test_subject": subject, "network_seed": seed,
                                 "spdnet_balanced_accuracy": 0.6 + offset + noise,
                                 "mdm_balanced_accuracy": 0.5 + offset})
        return pd.DataFrame(rows)

    def test_subjects_are_the_unit_of_the_comparison(self):
        from scripts.sweeps import subject_comparison
        result = subject_comparison.compare(self.runs(), "spdnet", "variant_a", "variant_b", excluded_subject=1)
        self.assertEqual(result["subjects"], 4)
        self.assertEqual(result["subjects_better"], 3)
        self.assertEqual(result["subjects_worse"], 1)
        self.assertAlmostEqual(result["mean_difference"], 5.0)
        self.assertAlmostEqual(result["mean_difference_without_subject"], 10.0 / 3)
        self.assertEqual(result["runs"], 12)
        self.assertLess(result["interval_low"], result["mean_difference"])
        self.assertGreater(result["interval_high"], result["mean_difference"])

    def test_the_mdm_counts_each_subject_once(self):
        from scripts.sweeps import subject_comparison
        result = subject_comparison.compare(self.runs(), "mdm", "variant_a", "variant_b")
        self.assertEqual(result["runs"], 4)
        self.assertAlmostEqual(result["mean_difference"], 5.0)

    def test_the_bootstrap_interval_is_reproducible_and_collapses_for_equal_values(self):
        self.assertEqual(bootstrap_interval([1.0, 2.0, 5.0]), bootstrap_interval([1.0, 2.0, 5.0]))
        self.assertEqual(bootstrap_interval([2.0, 2.0, 2.0]), (2.0, 2.0))

    def test_an_unknown_variant_is_rejected(self):
        from scripts.sweeps import subject_comparison
        with self.assertRaises(ValueError):
            subject_comparison.compare(self.runs(), "mdm", "variant_a", "missing")


if __name__ == "__main__":
    unittest.main()
