"""Synthetic checks of the sliding window alignment of batch 9 and of its merge (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import causal_alignment as base_job
from scripts.sweeps import causal_alignment_window as job
from scripts.sweeps import causal_alignment_summary as base_summary
from scripts.sweeps import causal_alignment_window_figure as figure_script
from scripts.sweeps import causal_alignment_window_summary as summary
from scripts.sweeps import merge_results, tasks
from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
from scripts.sweeps.procrustes_alignment import stretch_power
from tests.test_sweeps_batch_seven import TEST_SUBJECT, TRIALS_PER_SESSION
from tests.test_sweeps_batch_seven import second_session_positions, synthetic_data
from tests.test_sweeps_batch_three import fake_train_and_predict, shuffle_second_session_labels

WINDOW_NAMES = [f"window_{size}" for size in base_job.WINDOW_SIZES]


def run_job(data, calls=None):
    with patch.object(base_job, "train_and_predict", fake_train_and_predict(calls)):
        return pd.DataFrame(job.compute(data, test_subject=TEST_SUBJECT, network_seed=42))


def diagonal_matrices(count, seed=0, size=3):
    logs = np.random.default_rng(seed).standard_normal((count, size))
    return logs, np.stack([np.diag(np.exp(row)) for row in logs])


def lookahead_window_means(matrices, window_size):
    """Deliberately wrong window: it ends with trial n itself (a lookahead of one step)."""
    means = np.empty_like(matrices)
    for index in range(len(matrices)):
        means[index] = riemannian_mean(matrices[max(0, index - window_size + 1):index + 1])
    return means


class WindowGridTests(unittest.TestCase):
    def test_count_and_output_tables(self):
        self.assertEqual(tasks.task_count("causal-alignment-window"), 9 * 3)
        module = tasks.JOBS["causal-alignment-window"]["module"]
        self.assertEqual(module, "scripts.sweeps.causal_alignment_window")
        for name in ("trials.csv.gz", "runs.csv", "summary.csv", "trial_bins.csv", "comparisons.csv",
                     "reproduction.csv"):
            self.assertEqual(merge_results._output_job(f"causal_alignment_window_{name}"),
                             "causal-alignment-window", name)
        self.assertEqual(merge_results._output_job("causal_alignment_summary.csv"), "causal-alignment")

    def test_window_alignments_come_after_the_batch_seven_alignments(self):
        names = [alignment.name for alignment in job.job_alignments()]
        earlier_names = [alignment.name for alignment in base_job.alignments()]
        self.assertEqual(names[:len(earlier_names)], earlier_names)
        self.assertEqual(names[len(earlier_names):], WINDOW_NAMES)
        self.assertEqual(len(names), len(set(names)))
        for alignment in base_job.window_alignments():
            self.assertTrue(alignment.is_causal())
            self.assertEqual(alignment.block_size, 0)


class WindowStatisticsTests(unittest.TestCase):
    def test_window_mean_of_diagonal_matrices_is_the_geometric_mean_of_the_window(self):
        logs, matrices = diagonal_matrices(9)
        means, powers = base_job.window_statistics(matrices, 3)
        np.testing.assert_allclose(means[0], np.eye(3))
        np.testing.assert_allclose(means[1], matrices[0], atol=1e-12)
        for index in range(2, 9):
            expected = np.diag(np.exp(logs[max(0, index - 3):index].mean(axis=0)))
            np.testing.assert_allclose(means[index], expected, atol=1e-10)
        np.testing.assert_array_equal(powers, np.ones(9))

    def test_window_longer_than_the_past_gives_the_incremental_mean(self):
        _, matrices = diagonal_matrices(9, seed=1)
        window_means, _ = base_job.window_statistics(matrices, 5)
        steps = 1.0 / np.arange(1, 10)
        incremental_means, _ = base_job.causal_statistics(matrices, steps, np.eye(3))
        np.testing.assert_allclose(window_means[:6], incremental_means[:6], atol=1e-10)
        self.assertFalse(np.allclose(window_means[8], incremental_means[8]))

    def test_power_is_the_power_of_the_window_trials(self):
        _, matrices = diagonal_matrices(10, seed=2)
        means, powers = base_job.window_statistics(matrices, 4, with_power=True)
        self.assertEqual(powers[0], 1.0)
        self.assertEqual(powers[1], 1.0)  # one trial in the window: no dispersion
        for index in range(2, 10):
            window = matrices[max(0, index - 4):index]
            self.assertAlmostEqual(powers[index], stretch_power(whiten(window, means[index])), places=10)

    def test_window_forgets_the_trials_older_than_its_size(self):
        data = synthetic_data()
        matrices = data["covariances"][second_session_positions(data)]
        window_size = 10
        changed = matrices.copy()
        changed[:5] = 5.0 * changed[:5] + np.eye(changed.shape[1])
        means, powers = base_job.window_statistics(matrices, window_size, with_power=True)
        changed_means, changed_powers = base_job.window_statistics(changed, window_size, with_power=True)
        # Trial n (0-based) uses the trials n - 10 to n - 1: the first 5 trials leave the window at n = 15.
        np.testing.assert_array_equal(means[15:], changed_means[15:])
        np.testing.assert_array_equal(powers[15:], changed_powers[15:])
        self.assertFalse(np.allclose(means[14], changed_means[14]))
        self.assertFalse(np.allclose(means[5], changed_means[5]))

    def test_window_size_must_be_positive(self):
        _, matrices = diagonal_matrices(4)
        with self.assertRaises(ValueError):
            base_job.window_statistics(matrices, 0)

    def test_window_of_40_before_trial_41_is_the_block_of_40(self):
        data = synthetic_data()
        covariances = data["covariances"]
        first_trials = covariances[(data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "0train")]
        second = covariances[second_session_positions(data)]
        first_mean = riemannian_mean(first_trials)
        first_power = stretch_power(whiten(first_trials, first_mean))
        all_alignments = base_job.alignments() + base_job.window_alignments()
        alignments = {alignment.name: alignment for alignment in all_alignments}
        for stretching in (False, True):
            aligned_block, means_block, powers_block = base_job.aligned_second_session(
                alignments["block_40"], first_trials, second, first_mean, first_power, stretching)
            aligned_window, means_window, powers_window = base_job.aligned_second_session(
                alignments["window_40"], first_trials, second, first_mean, first_power, stretching)
            np.testing.assert_allclose(means_window[40], means_block[40], atol=1e-12)
            np.testing.assert_allclose(aligned_window[40], aligned_block[40], atol=1e-10)
            np.testing.assert_allclose(powers_window[40], powers_block[40], atol=1e-12)
            # After trial 41 the window moves and the block does not.
            self.assertFalse(np.allclose(means_window[41], means_block[41]))


class WindowLeakageTests(unittest.TestCase):
    def test_statistics_of_trial_n_ignore_trial_n_and_the_later_trials(self):
        """The mean and power of trial n must not depend on trial n itself (no lookahead of one step)."""
        data = synthetic_data()
        covariances = data["covariances"]
        first_trials = covariances[(data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "0train")]
        second = covariances[second_session_positions(data)]
        first_mean = riemannian_mean(first_trials)
        first_power = stretch_power(whiten(first_trials, first_mean))
        for trial in (1, 20, 21, 47):
            changed = second.copy()
            changed[trial:] = 5.0 * changed[trial:] + np.eye(changed.shape[1])
            for alignment in base_job.window_alignments():
                for stretching in (False, True):
                    label = f"{alignment.name} trial {trial} stretching {stretching}"
                    aligned, means, powers = base_job.aligned_second_session(
                        alignment, first_trials, second, first_mean, first_power, stretching)
                    changed_aligned, changed_means, changed_powers = base_job.aligned_second_session(
                        alignment, first_trials, changed, first_mean, first_power, stretching)
                    upto = trial + 1
                    np.testing.assert_array_equal(means[:upto], changed_means[:upto], err_msg=label)
                    np.testing.assert_array_equal(powers[:upto], changed_powers[:upto], err_msg=label)
                    # The aligned trial n itself changes (it is trial n), but trial n - 1 does not.
                    np.testing.assert_array_equal(aligned[:trial], changed_aligned[:trial], err_msg=label)

    def test_the_check_catches_a_window_that_ends_with_trial_n(self):
        """Control of the test above: a window with a lookahead of one step must fail it."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        trial = 21
        changed = second.copy()
        changed[trial:] = 5.0 * changed[trial:] + np.eye(changed.shape[1])
        for size in base_job.WINDOW_SIZES:
            means = lookahead_window_means(second, size)
            changed_means = lookahead_window_means(changed, size)
            self.assertFalse(np.allclose(means[trial], changed_means[trial]), f"window {size}")
            correct, _ = base_job.window_statistics(second, size)
            changed_correct, _ = base_job.window_statistics(changed, size)
            np.testing.assert_array_equal(correct[:trial + 1], changed_correct[:trial + 1])

    def test_the_previous_trial_is_in_the_window(self):
        """Control of the test above: trial n - 1 changes the statistics of trial n."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        changed = second.copy()
        changed[20] = 5.0 * changed[20] + np.eye(changed.shape[1])
        for size in base_job.WINDOW_SIZES:
            means, _ = base_job.window_statistics(second, size)
            changed_means, _ = base_job.window_statistics(changed, size)
            np.testing.assert_array_equal(means[:21], changed_means[:21])
            self.assertFalse(np.allclose(means[21], changed_means[21]), f"window {size}")


class WindowTaskTests(unittest.TestCase):
    def test_rows_cover_every_model_alignment_and_trial(self):
        rows = run_job(synthetic_data())
        aligned = len(job.job_alignments())
        self.assertEqual(len(rows), TRIALS_PER_SESSION * (2 + 3 * aligned))
        counts = rows.groupby(["model_training", "alignment"]).size()
        self.assertTrue((counts == TRIALS_PER_SESSION).all())
        windows = rows[rows["alignment"].isin(WINDOW_NAMES)]
        self.assertTrue(windows["evaluated"].all())
        self.assertTrue(windows["causal"].all())
        self.assertEqual(sorted(windows["window_size"].unique()), list(base_job.WINDOW_SIZES))
        self.assertTrue((windows["block_size"] == 0).all())
        stretched = windows[windows["model_training"] == "rotated"]["stretch_power"]
        self.assertTrue(np.isfinite(stretched).all())
        self.assertTrue(windows[windows["model_training"] == "recentred"]["stretch_power"].isna().all())

    def test_one_training_per_model(self):
        calls = []
        run_job(synthetic_data(), calls)
        self.assertEqual(len(calls), len(base_job.MODEL_TRAININGS))

    def test_batch_seven_rows_do_not_change(self):
        data = synthetic_data()
        with patch.object(base_job, "train_and_predict", fake_train_and_predict()):
            earlier = pd.DataFrame(base_job.compute(data, test_subject=TEST_SUBJECT, network_seed=42))
        rows = run_job(data)
        kept = rows[rows["alignment"].isin(earlier["alignment"].unique())].reset_index(drop=True)
        for column in ("model_training", "alignment", "trial_index", "label", "spdnet_prediction",
                       "mdm_prediction", "evaluated"):
            np.testing.assert_array_equal(kept[column], earlier[column], err_msg=column)
        for column in ("stretch_power", "mean_distance_to_session_mean"):
            np.testing.assert_array_equal(kept[column], earlier[column], err_msg=column)

    def test_later_trials_do_not_change_earlier_window_predictions(self):
        data = synthetic_data()
        positions = second_session_positions(data)
        cut = 30
        changed = data["covariances"].copy()
        changed[positions[cut:]] = 5.0 * changed[positions[cut:]] + np.eye(changed.shape[1])
        rows = run_job(data)
        changed_rows = run_job(dict(data, covariances=changed))
        early = rows["alignment"].isin(WINDOW_NAMES) & (rows["trial_index"] < cut)
        self.assertTrue(early.any())
        for column in ("spdnet_prediction", "mdm_prediction", "stretch_power"):
            np.testing.assert_array_equal(rows.loc[early, column], changed_rows.loc[early, column],
                                          err_msg=column)
        # Control: the window of trial 31 and later trials does change.
        late = rows["alignment"].isin(WINDOW_NAMES) & (rows["trial_index"] >= cut)
        self.assertFalse(np.allclose(rows.loc[late, "mean_distance_to_session_mean"],
                                     changed_rows.loc[late, "mean_distance_to_session_mean"]))

    def test_labels_of_the_second_session_do_not_change_window_rows(self):
        data = synthetic_data()
        shuffled = dict(data, labels=shuffle_second_session_labels(data, TEST_SUBJECT))
        rows = run_job(data)
        shuffled_rows = run_job(shuffled)
        columns = ("spdnet_prediction", "mdm_prediction", "stretch_power", "mean_distance_to_session_mean")
        for column in columns:
            np.testing.assert_array_equal(rows[column], shuffled_rows[column], err_msg=column)
        self.assertTrue(np.any(rows["label"] != shuffled_rows["label"]))


SUBJECTS = (1, 2, 3)


class WindowSummaryTests(unittest.TestCase):
    """Merge of the task rows of three left-out subjects (one network seed)."""

    @classmethod
    def setUpClass(cls):
        data = synthetic_data()
        window_rows = []
        earlier_rows = []
        for subject in SUBJECTS:
            with patch.object(base_job, "train_and_predict", fake_train_and_predict()):
                window = pd.DataFrame(job.compute(data, test_subject=subject, network_seed=42))
                earlier = pd.DataFrame(base_job.compute(data, test_subject=subject, network_seed=42))
            for frame, provenance in ((window, "causal-alignment-window"), (earlier, "causal-alignment")):
                frame["test_subject"] = subject
                frame["network_seed"] = 42
                frame["job"] = provenance
                frame["commit"] = "test"
            window_rows.append(window)
            earlier_rows.append(earlier)
        cls.rows = pd.concat(window_rows, ignore_index=True)
        cls.earlier = pd.concat(earlier_rows, ignore_index=True)
        cls.tables = summary.merge_causal_alignment_window(cls.rows, cls.earlier)

    def test_tables_and_trial_rows(self):
        self.assertEqual(sorted(self.tables), [
            "causal_alignment_window_comparisons.csv", "causal_alignment_window_reproduction.csv",
            "causal_alignment_window_runs.csv", "causal_alignment_window_summary.csv",
            "causal_alignment_window_trial_bins.csv", "causal_alignment_window_trials.csv.gz"])
        for name in self.tables:
            self.assertEqual(merge_results._output_job(name), "causal-alignment-window", name)
        trials = self.tables["causal_alignment_window_trials.csv.gz"]
        self.assertEqual(len(trials), len(SUBJECTS) * 3 * len(WINDOW_NAMES) * TRIALS_PER_SESSION)
        self.assertEqual(sorted(trials["alignment"].unique()), sorted(WINDOW_NAMES))
        self.assertIn("window_size", trials.columns)

    def test_batch_seven_rows_are_reproduced(self):
        reproduction = self.tables["causal_alignment_window_reproduction.csv"]
        self.assertEqual(len(reproduction), len(self.earlier.groupby(["model_training", "alignment"])))
        self.assertTrue((reproduction["runs_compared"] == len(SUBJECTS)).all())
        self.assertTrue((reproduction["rows_missing"] == 0).all())
        self.assertTrue((reproduction["rows_batch_seven"] == len(SUBJECTS) * TRIALS_PER_SESSION).all())
        for column in reproduction.columns:
            if column.endswith(("_differences", "_one_missing", "_largest_difference")):
                self.assertTrue((reproduction[column] == 0).all(), column)

    def test_reproduction_reports_a_changed_row(self):
        changed = self.earlier.copy()
        selection = (changed["alignment"] == "block_10") & (changed["model_training"] == "rotated")
        position = changed.index[selection][3]
        changed.loc[position, "mdm_prediction"] = "other"
        changed.loc[position, "stretch_power"] += 0.25
        reproduction = summary.reproduction_table(self.rows, changed)
        selection = (reproduction["alignment"] == "block_10") & (reproduction["model_training"] == "rotated")
        row = reproduction[selection]
        self.assertEqual(row["mdm_prediction_differences"].iloc[0], 1)
        self.assertAlmostEqual(row["stretch_power_largest_difference"].iloc[0], 0.25)
        self.assertEqual(reproduction["mdm_prediction_differences"].sum(), 1)
        missing = summary.reproduction_table(self.rows.iloc[1:], self.earlier)
        self.assertEqual(missing["rows_missing"].sum(), 1)

    def test_paired_difference(self):
        index = pd.Index([1, 2, 3, 4])
        first = pd.Series([0.5, 0.6, 0.9, 0.5], index=index)
        second = pd.Series([0.4, 0.4, 0.5, 0.5], index=index)
        result = summary.paired_difference(first, second)
        differences = np.array([0.1, 0.2, 0.4, 0.0])
        standard_error = differences.std(ddof=1) / 2
        self.assertEqual(result["subjects"], 4)
        self.assertAlmostEqual(result["difference"], differences.mean())
        self.assertAlmostEqual(result["standard_error"], standard_error)
        self.assertAlmostEqual(result["t_statistic"], differences.mean() / standard_error)
        # Student quantile of 0.975 with 3 degrees of freedom: 3.182446.
        half_width = 3.182446305 * standard_error
        self.assertAlmostEqual(result["upper_95"], differences.mean() + half_width, places=6)
        self.assertAlmostEqual(result["lower_95"], differences.mean() - half_width, places=6)
        self.assertEqual(result["subjects_above"], 3)
        self.assertEqual(result["subjects_below"], 0)

    def test_comparisons_use_the_trials_after_the_block(self):
        comparisons = self.tables["causal_alignment_window_comparisons.csv"]
        self.assertTrue((comparisons["first_evaluated_trial"] == summary.COMPARISON_START).all())
        evaluated = TRIALS_PER_SESSION - summary.COMPARISON_START
        self.assertTrue((comparisons["evaluated_trials"] == evaluated).all())
        pairs = comparisons[["alignment", "reference"]].drop_duplicates().itertuples(index=False)
        self.assertEqual(sorted(tuple(pair) for pair in pairs), sorted(summary.COMPARISON_PAIRS))
        self.assertEqual(sorted(comparisons["model_training"].unique()), sorted(base_job.ALIGNED_MODELS))
        runs = self.tables["causal_alignment_window_runs.csv"]
        at_start = runs[(runs["first_evaluated_trial"] == summary.COMPARISON_START)
                        & (runs["model_training"] == "rotated")]
        column = "mdm_balanced_accuracy"
        means = at_start.groupby(["alignment", "test_subject"])[column].mean()
        expected = means["window_40"] - means["block_40"]
        selection = ((comparisons["model_training"] == "rotated") & (comparisons["classifier"] == "mdm")
                     & (comparisons["alignment"] == "window_40") & (comparisons["reference"] == "block_40"))
        row = comparisons[selection]
        self.assertAlmostEqual(row["difference"].iloc[0], expected.mean())
        self.assertAlmostEqual(row["standard_error"].iloc[0], expected.std() / np.sqrt(len(SUBJECTS)))
        self.assertEqual(row["subjects_above"].iloc[0], int((expected > 0).sum()))

    def test_reference_scores_equal_the_scores_of_the_complete_table(self):
        """Keeping a subset of the alignments must not change the score of a kept alignment."""
        every_row = pd.concat([self.rows, self.earlier.assign(job="causal-alignment-window")])
        every_row = every_row.drop_duplicates(
            ["test_subject", "network_seed", "model_training", "alignment", "trial_index"])
        columns = summary.WINDOW_ALIGNMENT_COLUMNS
        trials = base_summary.trial_table(every_row, summary.WINDOW_TRIAL_COLUMNS)
        complete = base_summary.summarise_runs(base_summary.all_run_metrics(trials, columns), columns)
        kept = self.tables["causal_alignment_window_summary.csv"]
        keys = ["model_training", "alignment", "first_evaluated_trial"]
        joined = kept.merge(complete, on=keys, suffixes=("", "_complete"))
        self.assertEqual(len(joined), len(kept))
        for column in ("spdnet_balanced_accuracy", "mdm_balanced_accuracy", "mdm_difference_with_offline",
                       "spdnet_difference_with_offline_standard_error", "mdm_subjects_above_session_one"):
            np.testing.assert_allclose(joined[column], joined[f"{column}_complete"], err_msg=column)

    def test_trial_bins_include_the_windows(self):
        bins = self.tables["causal_alignment_window_trial_bins.csv"]
        self.assertTrue(set(WINDOW_NAMES) <= set(bins["alignment"]))
        window = bins[(bins["alignment"] == "window_20") & (bins["model_training"] == "recentred")]
        self.assertEqual(list(window["bin"]), ["1-10", "11-20", "21-40", "41-48"])


class WindowFigureTests(unittest.TestCase):
    def comparisons(self):
        rows = []
        for model in base_job.ALIGNED_MODELS:
            for classifier in summary.base.CLASSIFIERS:
                for alignment, reference in summary.COMPARISON_PAIRS:
                    rows.append({"model_training": model, "classifier": classifier, "alignment": alignment,
                                 "reference": reference, "difference": 0.01, "lower_95": -0.01,
                                 "upper_95": 0.03})
        return pd.DataFrame(rows)

    def test_four_panels_with_one_dot_per_series_and_row(self):
        import matplotlib.pyplot as plt

        figure = figure_script.draw_figure(self.comparisons())
        try:
            axes = [axis for axis in figure.axes if axis.get_title(loc="left")]
            self.assertEqual(len(axes), 4)
            counts = []
            for axis in axes:
                dots = [line for line in axis.lines if line.get_marker() == "o"]
                counts.append(sum(len(line.get_xdata()) for line in dots))
                for line in dots:
                    self.assertTrue(np.isfinite(np.asarray(line.get_xdata(), dtype=float)).all())
            # Top panels: 3 windows. Bottom panels: 3 windows and the block. 3 series each.
            self.assertEqual(counts, [9, 9, 12, 12])
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
