"""Synthetic checks of the batch 3 sweep jobs and of their merge summaries (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, tasks
from tests.test_sweeps import shifted_subjects

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

CHANNELS = np.array(["C3", "C4", "Cz", "Fz"])


def fake_train_and_predict(calls=None):
    """Replacement of `train_and_predict` that fits an MDM instead of a network."""
    from utilities.classification.mdm import evaluate_mdm

    def train_and_predict(X_train, y_train, X_test, network_seed):
        if calls is not None:
            calls.append({"X_train": X_train, "X_test": X_test})
        _, predictions, _ = evaluate_mdm(X_train, y_train, X_test)
        return predictions, [1.0, 0.5], 0.1

    return train_and_predict


def with_channels(data):
    return dict(data, channel_names=CHANNELS)


def shuffle_second_session_labels(data, test_subject: int, seed: int = 7) -> np.ndarray:
    """Labels with a random permutation of the second-session labels of one subject (others unchanged)."""
    labels = data["labels"].copy()
    second = np.flatnonzero((data["subjects"] == test_subject) & (data["sessions"] == "1test"))
    labels[second] = np.random.default_rng(seed).permutation(labels[second])
    return labels


class BatchThreeTaskGridTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(tasks.task_count("unbalanced-recentring"), 9 * 3)
        self.assertEqual(tasks.task_count("procrustes-alignment"), 9 * 3)
        self.assertEqual(tasks.task_count("cross-subject-axes-mdm"), 9)
        self.assertEqual(tasks.task_count("cross-subject-axes-spdnet"), 9 * 3)
        self.assertEqual(tasks.task_count("mdm-minimum-margin-budget"), 9 * 10 * 3 * 4)
        self.assertEqual(tasks.task_count("within-subject-recentred"), 9 * 3)

    def test_file_name_of_a_budget_multiplier(self):
        parameters = {"subject": 2, "split_seed": 7, "minimum_margin": 0.25, "budget_multiplier": 5}
        self.assertEqual(tasks.result_file_name("mdm-minimum-margin-budget", parameters),
                         "subject-02_split-07_minimum-margin-0.25_budget-multiplier-05.csv")

    def test_output_tables_belong_to_their_jobs(self):
        self.assertEqual(merge_results._output_job("mdm_minimum_margin_budget_summary.csv"),
                         "mdm-minimum-margin-budget")
        self.assertEqual(merge_results._output_job("mdm_minimum_margin_summary.csv"), "mdm-minimum-margin")
        self.assertEqual(merge_results._output_job("unbalanced_recentring_runs.csv.gz"), "unbalanced-recentring")
        self.assertEqual(merge_results._output_job("procrustes_alignment_summary.csv"), "procrustes-alignment")
        self.assertEqual(merge_results._output_job("cross_subject_axes_spdnet_trials.csv.gz"),
                         "cross-subject-axes-spdnet")
        self.assertEqual(merge_results._output_job("within_subject_recentred_summary.csv"),
                         "within-subject-recentred")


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


class WithinSubjectRecentredTests(unittest.TestCase):
    def test_each_session_uses_its_own_statistics(self):
        from scripts.sweeps import within_subject_recentred as job
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import align_domain, stretch_power
        calls = []
        data = shifted_subjects()
        with patch.object(job, "train_and_predict", fake_train_and_predict(calls)):
            rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))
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
        with patch.object(job, "train_and_predict", fake_train_and_predict(calls)):
            rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))
        with patch.object(job, "train_and_predict", fake_train_and_predict(shuffled_calls)):
            shuffled_rows = pd.DataFrame(job.compute(shuffled, test_subject=3, network_seed=42))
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
        self.assertEqual(merge_results.compare_within_with_job_ten(rows, job_ten), 0.0)
        job_ten["mdm_accuracy"] += 0.25
        self.assertAlmostEqual(merge_results.compare_within_with_job_ten(rows, job_ten), 0.25)
        self.assertTrue(np.isnan(merge_results.compare_within_with_job_ten(rows, None)))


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


class LabelLeakageTests(unittest.TestCase):
    """The labels of the second session of the test subject must not change any alignment or prediction."""

    def run_procrustes(self, data):
        from scripts.sweeps import procrustes_alignment as job
        calls = []
        with patch.object(job, "train_and_predict", fake_train_and_predict(calls)):
            rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))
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
            with patch.object(job, "train_and_predict", fake_train_and_predict(calls)), \
                    patch.object(job, "draw_unbalanced", draw_without_labels), \
                    patch.object(job, "ALL_SESSIONS_SIZE", 10), patch.object(job, "SECOND_SESSION_SIZE", 6), \
                    patch.object(job, "DRAWS", 2):
                return calls, pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))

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


# ---------------------------------------------------------------------------
# Jobs 12 and 13: axes of the cross-subject and within-subject models
# ---------------------------------------------------------------------------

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
        self.assertEqual(set(rows["protocol"]), set(merge_results.AXIS_PROTOCOLS))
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


@unittest.skipUnless(HAS_TORCH, "PyTorch extra not installed")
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


if __name__ == "__main__":
    unittest.main()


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
        from scripts.sweeps import subject_comparison
        self.assertEqual(subject_comparison.bootstrap_interval([1.0, 2.0, 5.0]),
                         subject_comparison.bootstrap_interval([1.0, 2.0, 5.0]))
        self.assertEqual(subject_comparison.bootstrap_interval([2.0, 2.0, 2.0]), (2.0, 2.0))

    def test_an_unknown_variant_is_rejected(self):
        from scripts.sweeps import subject_comparison
        with self.assertRaises(ValueError):
            subject_comparison.compare(self.runs(), "mdm", "variant_a", "missing")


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
