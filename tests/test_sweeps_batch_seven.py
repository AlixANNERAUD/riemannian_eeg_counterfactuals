"""Synthetic checks of the causal alignment job of batch 7 and of its merge (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import causal_alignment as job
from scripts.sweeps import causal_alignment_summary as summary
from scripts.sweeps import merge_results, tasks
from tests.test_sweeps import shifted_subjects
from tests.test_sweeps_batch_three import fake_train_and_predict, shuffle_second_session_labels

TEST_SUBJECT = 3
# 48 trials per session, so that the largest block (40 trials) leaves trials to evaluate.
TRIALS_PER_SESSION = 48


def synthetic_data():
    """Three subjects; each session has 4 runs of 12 trials, in increasing run order."""
    data = shifted_subjects(trials_per_session=TRIALS_PER_SESSION)
    runs = np.empty(len(data["labels"]), dtype=object)
    for subject in np.unique(data["subjects"]):
        for session in np.unique(data["sessions"]):
            positions = np.flatnonzero((data["subjects"] == subject) & (data["sessions"] == session))
            runs[positions] = [str(number * 4 // len(positions)) for number in range(len(positions))]
    return dict(data, runs=runs.astype(str))


def run_job(data, calls=None):
    with patch.object(job, "train_and_predict", fake_train_and_predict(calls)):
        return pd.DataFrame(job.compute(data, test_subject=TEST_SUBJECT, network_seed=42))


def second_session_positions(data):
    return np.flatnonzero((data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "1test"))


class CausalAlignmentGridTests(unittest.TestCase):
    def test_count_and_output_tables(self):
        self.assertEqual(tasks.task_count("causal-alignment"), 9 * 3)
        self.assertEqual(merge_results._output_job("causal_alignment_summary.csv"), "causal-alignment")
        self.assertEqual(merge_results._output_job("causal_alignment_trials.csv.gz"), "causal-alignment")

    def test_alignment_names_are_unique(self):
        names = [alignment.name for alignment in job.alignments()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[:2], ["session_one_mean", "offline_session_two"])

    def test_step_sizes(self):
        alignments = {alignment.name: alignment for alignment in job.alignments()}
        np.testing.assert_allclose(job.step_sizes(alignments["incremental_identity"], 4), [1, 1 / 2, 1 / 3, 1 / 4])
        np.testing.assert_allclose(job.step_sizes(alignments["incremental_session_one_weight_10"], 2),
                                   [1 / 11, 1 / 12])
        np.testing.assert_allclose(job.step_sizes(alignments["forgetting_0.1_identity"], 12),
                                   [1, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 7, 1 / 8, 1 / 9, 0.1, 0.1, 0.1])
        np.testing.assert_allclose(job.step_sizes(alignments["forgetting_0.05_session_one"], 3), [0.05] * 3)


class CausalStatisticsTests(unittest.TestCase):
    def test_incremental_mean_of_diagonal_matrices_is_the_running_geometric_mean(self):
        rng = np.random.default_rng(0)
        logs = rng.standard_normal((6, 3))
        matrices = np.stack([np.diag(np.exp(row)) for row in logs])
        steps = 1.0 / np.arange(1, 7)
        means, powers = job.causal_statistics(matrices, steps, np.eye(3))
        np.testing.assert_allclose(means[0], np.eye(3))
        for index in range(1, 6):
            expected = np.diag(np.exp(logs[:index].mean(axis=0)))
            np.testing.assert_allclose(means[index], expected, atol=1e-10)
        np.testing.assert_array_equal(powers, np.ones(6))

    def test_causal_power_equals_the_power_of_the_earlier_trials(self):
        from scripts.sweeps.leave_one_subject_out_recentred import whiten
        from scripts.sweeps.procrustes_alignment import stretch_power

        rng = np.random.default_rng(1)
        logs = rng.standard_normal((8, 3))
        matrices = np.stack([np.diag(np.exp(row)) for row in logs])
        means, powers = job.causal_statistics(matrices, 1.0 / np.arange(1, 9), np.eye(3), with_power=True)
        self.assertEqual(powers[0], 1.0)
        self.assertEqual(powers[1], 1.0)  # one earlier trial: no dispersion
        for index in range(2, 8):
            expected = stretch_power(whiten(matrices[:index], means[index]))
            self.assertAlmostEqual(powers[index], expected, places=10)

    def test_prior_weight_of_the_first_session(self):
        rng = np.random.default_rng(2)
        prior = np.stack([np.diag(np.exp(row)) for row in rng.standard_normal((5, 3))])
        matrices = np.stack([np.diag(np.exp(row)) for row in rng.standard_normal((3, 3))])
        start = np.eye(3)
        means, powers = job.causal_statistics(matrices, 1.0 / (np.arange(1, 4) + 10), start, prior, with_power=True)
        # Before the first trial: only the first session, around the start.
        expected = np.sqrt(1.0 / np.mean(job.squared_distances(start, prior)))
        self.assertAlmostEqual(powers[0], expected, places=10)
        # Before the second trial: weights 10/11 for the start and 1/11 for the first trial.
        weighted = (10 / 11 * np.mean(job.squared_distances(means[1], prior))
                    + 1 / 11 * job.squared_distances(means[1], matrices[:1])[0])
        self.assertAlmostEqual(powers[1], np.sqrt(1.0 / weighted), places=10)

    def test_aligned_trials_use_the_mean_and_power_of_their_own_index(self):
        from scripts.sweeps.leave_one_subject_out_recentred import whiten
        from scripts.sweeps.procrustes_alignment import stretch

        data = synthetic_data()
        matrices = data["covariances"][:6]
        means = data["covariances"][10:16]
        powers = np.linspace(0.5, 1.5, 6)
        aligned = job.align_each(matrices, means, powers)
        for index in range(6):
            expected = stretch(whiten(matrices[index:index + 1], means[index]), powers[index])[0]
            np.testing.assert_allclose(aligned[index], expected, atol=1e-10)


class CausalAlignmentTaskTests(unittest.TestCase):
    def test_rows_cover_every_model_alignment_and_trial(self):
        rows = run_job(synthetic_data())
        aligned = len(job.alignments())
        self.assertEqual(len(rows), TRIALS_PER_SESSION * (2 + 3 * aligned))
        counts = rows.groupby(["model_training", "alignment"]).size()
        self.assertTrue((counts == TRIALS_PER_SESSION).all())
        block = rows[(rows["model_training"] == "recentred") & (rows["alignment"] == "block_20")]
        np.testing.assert_array_equal(block["evaluated"], np.arange(TRIALS_PER_SESSION) >= 20)
        stretched = rows[rows["model_training"] == "rotated"]["stretch_power"]
        self.assertTrue(np.isfinite(stretched).all())
        self.assertTrue(rows[rows["model_training"] == "recentred"]["stretch_power"].isna().all())

    def test_one_training_per_model(self):
        calls = []
        run_job(synthetic_data(), calls)
        self.assertEqual(len(calls), len(job.MODEL_TRAININGS))

    def test_block_alignment_uses_the_mean_of_the_first_trials(self):
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten

        data = synthetic_data()
        calls = []
        run_job(data, calls)
        second = data["covariances"][second_session_positions(data)]
        recentred_call = calls[job.MODEL_TRAININGS.index("recentred")]
        names = [alignment.name for alignment in job.alignments()]
        position = names.index("block_10")
        part = recentred_call["X_test"][position * TRIALS_PER_SESSION:(position + 1) * TRIALS_PER_SESSION]
        np.testing.assert_allclose(part, whiten(second, riemannian_mean(second[:10])), atol=1e-12)

    def test_later_trials_do_not_change_earlier_alignments_or_predictions(self):
        data = synthetic_data()
        positions = second_session_positions(data)
        cut = 30
        changed = data["covariances"].copy()
        changed[positions[cut:]] = 5.0 * changed[positions[cut:]] + np.eye(changed.shape[1])
        calls, changed_calls = [], []
        rows = run_job(data, calls)
        changed_rows = run_job(dict(data, covariances=changed), changed_calls)
        names = [alignment.name for alignment in job.alignments()]
        for model in job.ALIGNED_MODELS:
            index = job.MODEL_TRAININGS.index(model)
            test, changed_test = calls[index]["X_test"], changed_calls[index]["X_test"]
            for position, alignment in enumerate(job.alignments()):
                part = slice(position * TRIALS_PER_SESSION, position * TRIALS_PER_SESSION + cut)
                if alignment.is_causal() and alignment.block_size <= cut:
                    np.testing.assert_array_equal(test[part], changed_test[part],
                                                  err_msg=f"{model} {alignment.name}")
            offline = names.index("offline_session_two")
            part = slice(offline * TRIALS_PER_SESSION, offline * TRIALS_PER_SESSION + cut)
            self.assertFalse(np.allclose(test[part], changed_test[part]))
        # Evaluated trials only: a block of 40 trials calibrates on trials 1 to 40, before its evaluation.
        early = rows["causal"] & rows["evaluated"] & (rows["trial_index"] < cut)
        self.assertTrue(early.any())
        for column in ("spdnet_prediction", "mdm_prediction", "stretch_power"):
            np.testing.assert_array_equal(rows.loc[early, column], changed_rows.loc[early, column], err_msg=column)

    def test_statistics_of_trial_n_ignore_trial_n_and_the_later_trials(self):
        """The mean and power used for trial n must not depend on trial n itself (no lookahead of one step)."""
        from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
        from scripts.sweeps.procrustes_alignment import stretch_power

        data = synthetic_data()
        covariances = data["covariances"]
        first_trials = covariances[(data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "0train")]
        second = covariances[second_session_positions(data)]
        first_mean = riemannian_mean(first_trials)
        first_power = stretch_power(whiten(first_trials, first_mean))
        for trial in (20, 21, 47):
            changed = second.copy()
            changed[trial:] = 5.0 * changed[trial:] + np.eye(changed.shape[1])
            for alignment in job.alignments():
                if not alignment.is_causal() or alignment.block_size > trial:
                    continue
                for stretching in (False, True):
                    label = f"{alignment.name} trial {trial} stretching {stretching}"
                    _, means, powers = job.aligned_second_session(
                        alignment, first_trials, second, first_mean, first_power, stretching)
                    _, changed_means, changed_powers = job.aligned_second_session(
                        alignment, first_trials, changed, first_mean, first_power, stretching)
                    np.testing.assert_array_equal(means[:trial + 1], changed_means[:trial + 1], err_msg=label)
                    np.testing.assert_array_equal(powers[:trial + 1], changed_powers[:trial + 1], err_msg=label)
        # The check has power: the offline alignment uses all trials, so it changes.
        offline = next(alignment for alignment in job.alignments() if not alignment.is_causal())
        _, means, _ = job.aligned_second_session(offline, first_trials, second, first_mean, first_power, False)
        _, changed_means, _ = job.aligned_second_session(offline, first_trials, changed, first_mean, first_power, False)
        self.assertFalse(np.allclose(means[:trial + 1], changed_means[:trial + 1]))

    def test_labels_of_the_second_session_do_not_change_alignments_or_predictions(self):
        data = synthetic_data()
        shuffled = dict(data, labels=shuffle_second_session_labels(data, TEST_SUBJECT))
        calls, shuffled_calls = [], []
        rows = run_job(data, calls)
        shuffled_rows = run_job(shuffled, shuffled_calls)
        for call, shuffled_call in zip(calls, shuffled_calls):
            np.testing.assert_array_equal(call["X_train"], shuffled_call["X_train"])
            np.testing.assert_array_equal(call["X_test"], shuffled_call["X_test"])
        for column in ("spdnet_prediction", "mdm_prediction", "stretch_power", "mean_distance_to_session_mean"):
            np.testing.assert_array_equal(rows[column], shuffled_rows[column], err_msg=column)
        self.assertTrue(np.any(rows["label"] != shuffled_rows["label"]))

    def test_runs_out_of_order_are_rejected(self):
        data = synthetic_data()
        runs = np.full(len(data["labels"]), "0")
        positions = second_session_positions(data)
        runs[positions[:10]] = "1"
        with self.assertRaises(ValueError):
            run_job(dict(data, runs=runs))

    def test_missing_runs_are_rejected(self):
        data = synthetic_data()
        del data["runs"]
        with self.assertRaisesRegex(ValueError, "runs"):
            run_job(data)

    def test_session_names_must_be_exactly_the_two_expected_names(self):
        data = synthetic_data()
        renamed = np.where(data["sessions"] == "1test", "2test", data["sessions"])
        with self.assertRaisesRegex(ValueError, "expected the sessions"):
            run_job(dict(data, sessions=renamed))
        three = data["sessions"].copy()
        three[second_session_positions(data)[:5]] = "2extra"
        with self.assertRaisesRegex(ValueError, "expected the sessions"):
            run_job(dict(data, sessions=three))

    def test_session_masks_and_names(self):
        sessions = np.array(["0train", "0train", "1test", "1test"])
        first, names = job.first_session_mask_and_names(sessions, np.array(["0", "1", "0", "1"]))
        np.testing.assert_array_equal(first, [True, True, False, False])
        self.assertEqual(list(names), ["0train", "1test"])

    def test_reference_alignments_repeat_jobs_ten_and_fourteen(self):
        from scripts.sweeps import procrustes_alignment, within_subject_recentred

        data = synthetic_data()
        trials = summary.trial_table(run_job(data).assign(test_subject=TEST_SUBJECT, network_seed=42,
                                                          job="causal-alignment", commit="test"))
        runs = summary.all_run_metrics(trials)
        with patch.object(procrustes_alignment, "train_and_predict", fake_train_and_predict()):
            procrustes = pd.DataFrame(procrustes_alignment.compute(data, test_subject=TEST_SUBJECT, network_seed=42))
        with patch.object(within_subject_recentred, "train_and_predict", fake_train_and_predict()):
            within = pd.DataFrame(within_subject_recentred.compute(data, test_subject=TEST_SUBJECT, network_seed=42))
        for frame in (procrustes, within):
            frame["test_subject"] = TEST_SUBJECT
            frame["network_seed"] = 42
        reproduction = summary.reproduction_table(
            runs, {"procrustes-alignment": procrustes, "within-subject-recentred": within})
        self.assertTrue((reproduction["runs_compared"] == 1).all())
        largest = reproduction.filter(like="_largest_difference").to_numpy()
        np.testing.assert_allclose(largest, 0.0, atol=1e-12)


class CausalAlignmentSummaryTests(unittest.TestCase):
    def trials(self):
        """Two subjects, one seed, two alignments, 50 trials; predictions chosen by hand."""
        rows = []
        for subject in (1, 2):
            for alignment, block_size in (("offline_session_two", 0), ("block_20", 20)):
                for index in range(50):
                    label = "right_hand" if index % 2 else "left_hand"
                    correct = index < 25 if alignment == "offline_session_two" else subject == 1
                    prediction = label if correct else ("left_hand" if index % 2 else "right_hand")
                    rows.append({"test_subject": subject, "network_seed": 42, "model_training": "recentred",
                                 "alignment": alignment, "alignment_kind": alignment.split("_")[0],
                                 "causal": alignment != "offline_session_two", "block_size": block_size,
                                 "start": "", "prior_weight": 0.0, "forgetting_step": 0.0, "trial_index": index,
                                 "run": "0", "label": label, "evaluated": index >= block_size,
                                 "spdnet_prediction": prediction, "mdm_prediction": "right_hand",
                                 "mean_distance_to_session_mean": 0.0, "stretch_power": np.nan,
                                 "job": "causal-alignment", "commit": "test"})
        return pd.DataFrame(rows)

    def test_block_rows_score_only_their_evaluated_trials(self):
        runs = summary.all_run_metrics(self.trials())
        block = runs[runs["alignment"] == "block_20"]
        self.assertEqual(sorted(block["first_evaluated_trial"].unique()), [20, 40])
        offline = runs[(runs["alignment"] == "offline_session_two") & (runs["first_evaluated_trial"] == 20)]
        # Trials 21 to 50: trials 21 to 25 are correct.
        np.testing.assert_allclose(offline["spdnet_accuracy"], 5 / 30)
        np.testing.assert_allclose(offline["mdm_balanced_accuracy"], 0.5)
        np.testing.assert_allclose(offline["mdm_right_hand_share"], 1.0)

    def test_summary_spread_and_difference_with_offline(self):
        table = summary.summarise_runs(summary.all_run_metrics(self.trials()))
        row = table[(table["alignment"] == "block_20") & (table["first_evaluated_trial"] == 20)].iloc[0]
        self.assertAlmostEqual(row["spdnet_balanced_accuracy"], 0.5)
        self.assertAlmostEqual(row["spdnet_balanced_accuracy_subject_min"], 0.0)
        self.assertAlmostEqual(row["spdnet_balanced_accuracy_subject_max"], 1.0)
        self.assertAlmostEqual(row["spdnet_difference_with_offline"], 0.5 - 5 / 30)
        self.assertEqual(row["spdnet_subjects_above_offline"], 1)
        # Paired differences with offline of the two subjects: 1 - 5/30 and 0 - 5/30.
        differences = np.array([1.0 - 5 / 30, 0.0 - 5 / 30])
        self.assertAlmostEqual(row["spdnet_difference_with_offline_standard_error"],
                               differences.std(ddof=1) / np.sqrt(2))
        reference = table[(table["alignment"] == "offline_session_two") & (table["first_evaluated_trial"] == 20)]
        self.assertTrue(reference["spdnet_difference_with_offline_standard_error"].isna().all())
        self.assertEqual(row["evaluated_trials"], 30)

    def test_trial_bins(self):
        bins = summary.summarise_trial_bins(self.trials())
        offline = bins[bins["alignment"] == "offline_session_two"].set_index("bin")
        self.assertEqual(list(offline.index), ["1-10", "11-20", "21-40", "41-50"])
        self.assertAlmostEqual(offline.loc["1-10", "spdnet_accuracy"], 1.0)
        self.assertAlmostEqual(offline.loc["21-40", "spdnet_accuracy"], 5 / 20)
        block = bins[bins["alignment"] == "block_20"]
        self.assertEqual(list(block["bin"]), ["21-40", "41-50"])

    def test_balanced_accuracy_uses_the_classes_present(self):
        self.assertEqual(summary.balanced_accuracy(["a", "a", "b"], ["a", "b", "b"]), 0.75)
        self.assertEqual(summary.balanced_accuracy(["a", "a"], ["a", "b"]), 0.5)


if __name__ == "__main__":
    unittest.main()
