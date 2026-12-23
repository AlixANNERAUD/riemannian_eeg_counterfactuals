"""Synthetic checks of the late block alignment of batch 10 and of its merge (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import causal_alignment as base_job
from scripts.sweeps import causal_alignment_late_block as job
from scripts.sweeps import causal_alignment_late_block_figure as figure_script
from scripts.sweeps import causal_alignment_late_block_summary as summary
from scripts.sweeps import causal_alignment_summary as base_summary
from scripts.sweeps import causal_alignment_window as window_job
from scripts.sweeps import merge_results, tasks
from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
from scripts.sweeps.procrustes_alignment import align_domain, stretch_power
from tests.test_sweeps import cached_copy, shifted_subjects
from tests.test_sweeps_batch_three import fake_train_and_predict, shuffle_second_session_labels

TEST_SUBJECT = 3
# 144 trials per session as in the real data: the late block of 40 trials from trial 40 leaves 64 trials.
TRIALS_PER_SESSION = 144
LATE_NAME = "block_40_from_40"


def synthetic_data():
    """Three subjects; each session has 4 runs of 36 trials, in increasing run order."""
    data = shifted_subjects(trials_per_session=TRIALS_PER_SESSION)
    runs = np.empty(len(data["labels"]), dtype=object)
    for subject in np.unique(data["subjects"]):
        for session in np.unique(data["sessions"]):
            positions = np.flatnonzero((data["subjects"] == subject) & (data["sessions"] == session))
            runs[positions] = [str(number * 4 // len(positions)) for number in range(len(positions))]
    return dict(data, runs=runs.astype(str))


def second_session_positions(data, subject=TEST_SUBJECT):
    return np.flatnonzero((data["subjects"] == subject) & (data["sessions"] == "1test"))


def first_session(data, subject=TEST_SUBJECT):
    selection = (data["subjects"] == subject) & (data["sessions"] == "0train")
    return data["covariances"][selection]


def run_job(module, data, subject=TEST_SUBJECT, calls=None):
    with patch.object(base_job, "train_and_predict", fake_train_and_predict(calls)):
        return pd.DataFrame(module.compute(data, test_subject=subject, network_seed=42))


@cached_copy
def unchanged_rows(module, subject: int) -> pd.DataFrame:
    """Rows of one job on the unchanged synthetic data."""
    return run_job(module, synthetic_data(), subject)


def late_block():
    return base_job.late_block_alignments()[0]


def aligned_late_block(data, second, stretching):
    first_trials = first_session(data)
    first_mean = riemannian_mean(first_trials)
    first_power = stretch_power(whiten(first_trials, first_mean))
    return base_job.aligned_second_session(late_block(), first_trials, second, first_mean, first_power,
                                           stretching)


def lookahead_block_mean(matrices):
    """Deliberately wrong block: the trials 42 to 81 (a lookahead of one trial after the late block)."""
    return riemannian_mean(matrices[41:81])


class LateBlockGridTests(unittest.TestCase):
    def test_count_and_output_tables(self):
        self.assertEqual(tasks.task_count("causal-alignment-late-block"), 9 * 3)
        module = tasks.JOBS["causal-alignment-late-block"]["module"]
        self.assertEqual(module, "scripts.sweeps.causal_alignment_late_block")
        for name in ("trials.csv.gz", "runs.csv", "summary.csv", "comparisons.csv", "halves.csv", "drift.csv",
                     "reproduction.csv"):
            self.assertEqual(merge_results._output_job(f"causal_alignment_late_block_{name}"),
                             "causal-alignment-late-block", name)
        window_table = merge_results._output_job("causal_alignment_window_runs.csv")
        self.assertEqual(window_table, "causal-alignment-window")
        self.assertEqual(merge_results._output_job("causal_alignment_runs.csv"), "causal-alignment")

    def test_late_block_comes_after_the_batch_seven_alignments_and_the_windows(self):
        names = [alignment.name for alignment in job.job_alignments()]
        earlier_names = [alignment.name for alignment in window_job.job_alignments()]
        self.assertEqual(names[:len(earlier_names)], earlier_names)
        self.assertEqual(names[len(earlier_names):], [LATE_NAME])
        self.assertEqual(len(names), len(set(names)))

    def test_late_block_alignment(self):
        alignment = late_block()
        self.assertEqual(alignment.name, LATE_NAME)
        self.assertEqual(alignment.kind, "block")
        self.assertEqual((alignment.block_size, alignment.block_start), (40, 40))
        self.assertTrue(alignment.is_causal())

    def test_earlier_alignments_start_at_trial_zero(self):
        for alignment in window_job.job_alignments():
            self.assertEqual(alignment.block_start, 0, alignment.name)


class LateBlockStatisticsTests(unittest.TestCase):
    def test_every_trial_uses_the_mean_of_the_trials_41_to_80(self):
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        expected = riemannian_mean(second[40:80])
        for stretching in (False, True):
            aligned, means, powers = aligned_late_block(data, second, stretching)
            np.testing.assert_array_equal(means, np.repeat(expected[None], len(second), axis=0))
            if stretching:
                block_power = stretch_power(whiten(second[40:80], expected))
                np.testing.assert_array_equal(powers, np.full(len(second), block_power))
                np.testing.assert_allclose(aligned, align_domain(second, expected, block_power))
            else:
                self.assertTrue(np.isnan(powers).all())
                np.testing.assert_allclose(aligned, whiten(second, expected))

    def test_late_block_is_the_block_of_the_shifted_session(self):
        """The late block of 40 trials is the block of 40 trials of the session that starts at trial 41."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        first_trials = first_session(data)
        first_mean = riemannian_mean(first_trials)
        first_power = stretch_power(whiten(first_trials, first_mean))
        block = {alignment.name: alignment for alignment in base_job.alignments()}["block_40"]
        for stretching in (False, True):
            aligned, means, powers = aligned_late_block(data, second, stretching)
            shifted_aligned, shifted_means, shifted_powers = base_job.aligned_second_session(
                block, first_trials, second[40:], first_mean, first_power, stretching)
            np.testing.assert_array_equal(means[40:], shifted_means)
            np.testing.assert_array_equal(aligned[40:], shifted_aligned)
            np.testing.assert_array_equal(powers[40:], shifted_powers)

    def test_block_that_does_not_fit_in_the_session_is_an_error(self):
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        first_trials = first_session(data)
        first_mean = riemannian_mean(first_trials)
        first_power = stretch_power(whiten(first_trials, first_mean))
        for start, size in ((105, 40), (-1, 40), (40, 0), (104, 40)):
            alignment = base_job.Alignment("bad", "block", block_size=size, block_start=start)
            with self.assertRaises(ValueError, msg=f"start {start} size {size}"):
                base_job.aligned_second_session(alignment, first_trials, second, first_mean, first_power,
                                                False)
        fits = base_job.Alignment("fits", "block", block_size=40, block_start=103)
        base_job.aligned_second_session(fits, first_trials, second, first_mean, first_power, False)


class LateBlockLeakageTests(unittest.TestCase):
    def test_statistics_of_the_trials_from_81_ignore_the_trials_from_81(self):
        """The mean and power of every trial must not depend on the trials 81 and later."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        for trial in (80, 81, 100, 143):
            changed = second.copy()
            changed[trial:] = 5.0 * changed[trial:] + np.eye(changed.shape[1])
            for stretching in (False, True):
                label = f"change from index {trial}, stretching {stretching}"
                aligned, means, powers = aligned_late_block(data, second, stretching)
                changed_aligned, changed_means, changed_powers = aligned_late_block(data, changed, stretching)
                np.testing.assert_array_equal(means, changed_means, err_msg=label)
                np.testing.assert_array_equal(powers, changed_powers, err_msg=label)
                np.testing.assert_array_equal(aligned[:trial], changed_aligned[:trial], err_msg=label)

    def test_statistics_depend_on_the_trials_41_to_80_only(self):
        """Control of the test above: a change inside the block moves the mean, a change outside does not."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        _, means, _ = aligned_late_block(data, second, False)
        for trial, moves in ((39, False), (40, True), (79, True), (80, False)):
            changed = second.copy()
            changed[trial] = 5.0 * changed[trial] + np.eye(changed.shape[1])
            _, changed_means, _ = aligned_late_block(data, changed, False)
            self.assertEqual(not np.allclose(means[0], changed_means[0]), moves, f"trial index {trial}")

    def test_the_check_catches_a_block_that_reaches_trial_81(self):
        """Control of the test above: a block of the trials 42 to 81 must fail it."""
        data = synthetic_data()
        second = data["covariances"][second_session_positions(data)]
        changed = second.copy()
        changed[80:] = 5.0 * changed[80:] + np.eye(changed.shape[1])
        self.assertFalse(np.allclose(lookahead_block_mean(second), lookahead_block_mean(changed)))
        np.testing.assert_array_equal(riemannian_mean(second[40:80]), riemannian_mean(changed[40:80]))

    def test_the_trials_before_81_are_not_evaluated(self):
        rows = unchanged_rows(job, TEST_SUBJECT)
        block = rows[(rows["alignment"] == LATE_NAME) & (rows["model_training"] == "recentred")]
        self.assertEqual(len(block), TRIALS_PER_SESSION)
        np.testing.assert_array_equal(block["evaluated"], np.arange(TRIALS_PER_SESSION) >= 80)
        self.assertTrue((block["block_start"] == 40).all())
        self.assertTrue((block["block_size"] == 40).all())


class LateBlockTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_data()
        cls.rows = unchanged_rows(job, TEST_SUBJECT)

    def test_rows_cover_every_model_alignment_and_trial(self):
        aligned = len(job.job_alignments())
        self.assertEqual(len(self.rows), TRIALS_PER_SESSION * (2 + 3 * aligned))
        counts = self.rows.groupby(["model_training", "alignment"]).size()
        self.assertTrue((counts == TRIALS_PER_SESSION).all())
        late = self.rows[self.rows["alignment"] == LATE_NAME]
        self.assertEqual(sorted(late["model_training"].unique()), sorted(base_job.ALIGNED_MODELS))
        stretched = late[late["model_training"] == "rotated"]["stretch_power"]
        self.assertTrue(np.isfinite(stretched).all())
        self.assertTrue(late[late["model_training"] == "recentred"]["stretch_power"].isna().all())

    def test_batch_seven_and_batch_nine_rows_do_not_change(self):
        earlier_seven = unchanged_rows(base_job, TEST_SUBJECT)
        earlier_nine = unchanged_rows(window_job, TEST_SUBJECT)
        for earlier in (earlier_seven, earlier_nine):
            earlier_names = earlier["alignment"].unique()
            kept = self.rows[self.rows["alignment"].isin(earlier_names)].reset_index(drop=True)
            self.assertEqual(len(kept), len(earlier))
            for column in ("model_training", "alignment", "trial_index", "label", "spdnet_prediction",
                           "mdm_prediction", "evaluated", "stretch_power", "mean_distance_to_session_mean"):
                np.testing.assert_array_equal(kept[column], earlier[column], err_msg=column)

    def test_one_training_per_model(self):
        calls = []
        run_job(job, self.data, calls=calls)
        self.assertEqual(len(calls), len(base_job.MODEL_TRAININGS))

    def test_later_trials_do_not_change_the_late_block_predictions_before_them(self):
        data = self.data
        positions = second_session_positions(data)
        cut = 100
        changed = data["covariances"].copy()
        changed[positions[cut:]] = 5.0 * changed[positions[cut:]] + np.eye(changed.shape[1])
        changed_rows = run_job(job, dict(data, covariances=changed))
        early = (self.rows["alignment"] == LATE_NAME) & (self.rows["trial_index"] < cut)
        evaluated = early & self.rows["evaluated"]
        self.assertTrue(evaluated.any())
        # The column mean_distance_to_session_mean is a diagnostic of the complete session: not compared.
        for column in ("spdnet_prediction", "mdm_prediction", "stretch_power"):
            np.testing.assert_array_equal(self.rows.loc[early, column], changed_rows.loc[early, column],
                                          err_msg=column)

    def test_labels_of_the_second_session_do_not_change_late_block_rows(self):
        shuffled = dict(self.data, labels=shuffle_second_session_labels(self.data, TEST_SUBJECT))
        shuffled_rows = run_job(job, shuffled)
        columns = ("spdnet_prediction", "mdm_prediction", "stretch_power", "mean_distance_to_session_mean")
        for column in columns:
            np.testing.assert_array_equal(self.rows[column], shuffled_rows[column], err_msg=column)
        self.assertTrue(np.any(self.rows["label"] != shuffled_rows["label"]))


class StatisticTests(unittest.TestCase):
    def test_holm_adjustment(self):
        adjusted = summary.holm_adjust([0.01, 0.04, 0.03, 0.005])
        # Sorted: 0.005 x 4, 0.01 x 3, 0.03 x 2, 0.04 x 1, then the running maximum.
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_allclose(summary.holm_adjust([0.5, 0.9]), [1.0, 1.0])
        with_missing = summary.holm_adjust([0.01, np.nan, 0.04])
        np.testing.assert_allclose(with_missing[[0, 2]], [0.02, 0.04])
        self.assertTrue(np.isnan(with_missing[1]))

    def test_paired_test_p_value(self):
        index = pd.Index(range(9))
        rng = np.random.default_rng(3)
        first = pd.Series(0.7 + 0.05 * rng.standard_normal(9), index=index)
        second = pd.Series(0.65 + 0.05 * rng.standard_normal(9), index=index)
        result = summary.paired_test(first, second)
        expected = stats.ttest_rel(first, second)
        self.assertAlmostEqual(result["t_statistic"], expected.statistic)
        self.assertAlmostEqual(result["p_value"], expected.pvalue)
        self.assertEqual(result["subjects"], 9)

    def test_holm_is_applied_inside_each_group(self):
        table = pd.DataFrame({"family": ["a", "a", "b"], "p_value": [0.01, 0.02, 0.03]})
        result = summary.add_holm(table, "family")
        np.testing.assert_allclose(result["p_value_holm"], [0.02, 0.02, 0.03])


SUBJECTS = (1, 2, 3)


class LateBlockSummaryTests(unittest.TestCase):
    """Merge of the task rows of three left-out subjects (one network seed)."""

    @classmethod
    def setUpClass(cls):
        frames = {"late": [], "seven": [], "nine": []}
        for subject in SUBJECTS:
            for key, module, provenance in (("late", job, "causal-alignment-late-block"),
                                            ("seven", base_job, "causal-alignment"),
                                            ("nine", window_job, "causal-alignment-window")):
                frame = unchanged_rows(module, subject)
                frame["test_subject"] = subject
                frame["network_seed"] = 42
                frame["job"] = provenance
                frame["commit"] = "test"
                frames[key].append(frame)
        cls.rows = pd.concat(frames["late"], ignore_index=True)
        cls.batch_seven = pd.concat(frames["seven"], ignore_index=True)
        cls.batch_nine = pd.concat(frames["nine"], ignore_index=True)
        cls.tables = summary.merge_causal_alignment_late_block(cls.rows, cls.batch_seven, cls.batch_nine)

    def runs_at_start(self, model, start=80):
        runs = self.tables["causal_alignment_late_block_runs.csv"]
        return runs[(runs["first_evaluated_trial"] == start) & (runs["model_training"] == model)]

    def assert_holm_is_consistent(self, table):
        """The corrected p-value is missing when the p-value is missing, and is not smaller than it."""
        np.testing.assert_array_equal(table["p_value_holm"].isna(), table["p_value"].isna())
        valid = table[table["p_value"].notna()]
        self.assertTrue((valid["p_value_holm"] >= valid["p_value"] - 1e-12).all())
        self.assertTrue((valid["p_value_holm"] <= 1).all())
        self.assertGreater(len(valid), 0)

    def test_tables_and_trial_rows(self):
        self.assertEqual(sorted(self.tables), [
            "causal_alignment_late_block_comparisons.csv", "causal_alignment_late_block_drift.csv",
            "causal_alignment_late_block_halves.csv", "causal_alignment_late_block_reproduction.csv",
            "causal_alignment_late_block_runs.csv", "causal_alignment_late_block_summary.csv",
            "causal_alignment_late_block_trials.csv.gz"])
        for name in self.tables:
            self.assertEqual(merge_results._output_job(name), "causal-alignment-late-block", name)
        trials = self.tables["causal_alignment_late_block_trials.csv.gz"]
        self.assertEqual(len(trials), len(SUBJECTS) * 3 * TRIALS_PER_SESSION)
        self.assertEqual(list(trials["alignment"].unique()), [LATE_NAME])
        self.assertTrue((trials["block_start"] == 40).all())

    def test_late_block_is_scored_only_from_trial_81(self):
        runs = self.tables["causal_alignment_late_block_runs.csv"]
        late = runs[runs["alignment"] == LATE_NAME]
        self.assertEqual(sorted(late["first_evaluated_trial"].unique()), [80])
        self.assertTrue((late["evaluated_trials"] == TRIALS_PER_SESSION - 80).all())
        first_block = runs[runs["alignment"] == "block_40"]
        self.assertEqual(sorted(first_block["first_evaluated_trial"].unique()), [40, 80])
        summary_table = self.tables["causal_alignment_late_block_summary.csv"]
        self.assertEqual(sorted(summary_table[summary_table["alignment"] == LATE_NAME]
                                ["first_evaluated_trial"].unique()), [80])

    def test_scores_ignore_the_predictions_before_trial_81(self):
        """The late block is not applied before trial 81: its earlier predictions change no score."""
        changed = self.rows.copy()
        selection = (changed["alignment"] == LATE_NAME) & (changed["trial_index"] < 80)
        changed.loc[selection, "mdm_prediction"] = "other"
        changed.loc[selection, "spdnet_prediction"] = "other"
        tables = summary.merge_causal_alignment_late_block(changed, self.batch_seven, self.batch_nine)
        for name in ("causal_alignment_late_block_runs.csv", "causal_alignment_late_block_comparisons.csv",
                     "causal_alignment_late_block_halves.csv", "causal_alignment_late_block_drift.csv"):
            pd.testing.assert_frame_equal(tables[name], self.tables[name], obj=name)

    def test_batch_seven_and_batch_nine_rows_are_reproduced(self):
        reproduction = self.tables["causal_alignment_late_block_reproduction.csv"]
        self.assertEqual(sorted(reproduction["reference_batch"].unique()), [7, 9])
        seven = reproduction[reproduction["reference_batch"] == 7]
        nine = reproduction[reproduction["reference_batch"] == 9]
        self.assertEqual(len(seven), len(self.batch_seven.groupby(["model_training", "alignment"])))
        self.assertEqual(sorted(nine["alignment"].unique()), sorted(
            f"window_{size}" for size in base_job.WINDOW_SIZES))
        self.assertTrue((reproduction["runs_compared"] == len(SUBJECTS)).all())
        self.assertTrue((reproduction["rows_missing"] == 0).all())
        self.assertTrue((seven["rows_batch_seven"] == len(SUBJECTS) * TRIALS_PER_SESSION).all())
        for column in reproduction.columns:
            if column.endswith(("_differences", "_one_missing", "_largest_difference")):
                self.assertTrue((reproduction[column] == 0).all(), column)

    def test_reproduction_reports_a_changed_batch_nine_row(self):
        changed = self.batch_nine.copy()
        selection = (changed["alignment"] == "window_40") & (changed["model_training"] == "rotated")
        position = changed.index[selection][100]
        changed.loc[position, "mdm_prediction"] = "other"
        tables = summary.merge_causal_alignment_late_block(self.rows, self.batch_seven, changed)
        reproduction = tables["causal_alignment_late_block_reproduction.csv"]
        self.assertEqual(reproduction["mdm_prediction_differences"].sum(), 1)
        row = reproduction[(reproduction["reference_batch"] == 9) & (reproduction["alignment"] == "window_40")
                           & (reproduction["model_training"] == "rotated")]
        self.assertEqual(row["mdm_prediction_differences"].iloc[0], 1)

    def test_comparisons(self):
        comparisons = self.tables["causal_alignment_late_block_comparisons.csv"]
        self.assertTrue((comparisons["first_evaluated_trial"] == 80).all())
        self.assertTrue((comparisons["evaluated_trials"] == TRIALS_PER_SESSION - 80).all())
        pairs = comparisons[["alignment", "reference", "holm_family"]].drop_duplicates()
        self.assertEqual(sorted(tuple(pair) for pair in pairs.itertuples(index=False)),
                         sorted(summary.COMPARISON_PAIRS))
        self.assertEqual(len(comparisons), 3 * 2 * len(summary.COMPARISON_PAIRS))
        family_sizes = comparisons.groupby("holm_family").size().to_dict()
        self.assertEqual(family_sizes, {"incremental": 18, "primary": 18})
        self.assert_holm_is_consistent(comparisons)
        at_start = self.runs_at_start("rotated")
        means = at_start.groupby(["alignment", "test_subject"])["mdm_balanced_accuracy"].mean()
        expected = means[LATE_NAME] - means["window_40"]
        selection = ((comparisons["model_training"] == "rotated") & (comparisons["classifier"] == "mdm")
                     & (comparisons["alignment"] == LATE_NAME) & (comparisons["reference"] == "window_40"))
        row = comparisons[selection]
        self.assertAlmostEqual(row["difference"].iloc[0], expected.mean())
        self.assertAlmostEqual(row["standard_error"].iloc[0], expected.std() / np.sqrt(len(SUBJECTS)))
        self.assertEqual(row["subjects_above"].iloc[0], int((expected > 0).sum()))
        self.assertAlmostEqual(row["p_value"].iloc[0], stats.ttest_1samp(expected, 0).pvalue)

    def test_halves(self):
        halves = self.tables["causal_alignment_late_block_halves.csv"]
        self.assertEqual(sorted(halves["half"].unique()), sorted([summary.FIRST_HALF, summary.SECOND_HALF]))
        self.assertEqual((summary.FIRST_HALF, summary.SECOND_HALF), ("81-112", "113-144"))
        self.assertTrue((halves["trials_per_run"] == 32).all())
        late = halves[(halves["alignment"] == LATE_NAME) & (halves["model_training"] == "rotated")]
        self.assertEqual(len(late), 2)
        trials = self.rows[(self.rows["alignment"] == LATE_NAME) & (self.rows["model_training"] == "rotated")]
        for half, (first, last) in zip((summary.FIRST_HALF, summary.SECOND_HALF), summary.HALVES):
            last = TRIALS_PER_SESSION if last is None else last
            scores = []
            for subject in SUBJECTS:
                part = trials[(trials["test_subject"] == subject) & (trials["trial_index"] >= first)
                              & (trials["trial_index"] < last)]
                scores.append(base_summary.balanced_accuracy(part["label"], part["mdm_prediction"]))
            value = late[late["half"] == half]["mdm_balanced_accuracy"].iloc[0]
            self.assertAlmostEqual(value, float(np.mean(scores)))

    def test_drift(self):
        drift = self.tables["causal_alignment_late_block_drift.csv"]
        self.assertEqual(drift.groupby("statistic").size().to_dict(), {"gap_change": 12, "half_change": 24})
        halves = self.tables["causal_alignment_late_block_halves.csv"]
        for model in base_job.ALIGNED_MODELS:
            def value(alignment, half):
                selection = ((halves["model_training"] == model) & (halves["alignment"] == alignment)
                             & (halves["half"] == half))
                return halves[selection]["mdm_balanced_accuracy"].iloc[0]

            change = drift[(drift["model_training"] == model) & (drift["classifier"] == "mdm")
                           & (drift["statistic"] == "half_change") & (drift["alignment"] == "window_40")]
            self.assertAlmostEqual(change["first_half_value"].iloc[0], value("window_40", "81-112"))
            self.assertAlmostEqual(change["second_half_value"].iloc[0], value("window_40", "113-144"))
            self.assertAlmostEqual(change["difference"].iloc[0],
                                   value("window_40", "113-144") - value("window_40", "81-112"))
            gap = drift[(drift["model_training"] == model) & (drift["classifier"] == "mdm")
                        & (drift["statistic"] == "gap_change") & (drift["alignment"] == LATE_NAME)]
            first_gap = value(LATE_NAME, "81-112") - value("window_40", "81-112")
            second_gap = value(LATE_NAME, "113-144") - value("window_40", "113-144")
            self.assertAlmostEqual(gap["difference"].iloc[0], second_gap - first_gap)
        self.assert_holm_is_consistent(drift)

    def test_default_evaluation_starts_of_batch_seven_do_not_change(self):
        self.assertEqual(base_summary.EVALUATION_STARTS, (0, 5, 10, 20, 40))
        self.assertEqual(summary.EVALUATION_STARTS, (0, 5, 10, 20, 40, 80))
        trials = base_summary.trial_table(self.batch_seven.assign(test_subject=1, network_seed=42))
        runs = base_summary.all_run_metrics(trials)
        self.assertEqual(sorted(runs["first_evaluated_trial"].unique()), [0, 5, 10, 20, 40])
        self.assertNotIn("block_start", runs.columns)


class LateBlockFigureTests(unittest.TestCase):
    def tables(self):
        comparison_rows = []
        drift_rows = []
        for model in base_job.ALIGNED_MODELS:
            for classifier in base_summary.CLASSIFIERS:
                for alignment, reference, _ in summary.COMPARISON_PAIRS:
                    comparison_rows.append({"model_training": model, "classifier": classifier,
                                            "alignment": alignment, "reference": reference,
                                            "difference": 0.01, "lower_95": -0.01, "upper_95": 0.03})
                for alignment in summary.CHANGE_ALIGNMENTS:
                    drift_rows.append({"model_training": model, "classifier": classifier,
                                       "statistic": "half_change", "alignment": alignment,
                                       "difference": -0.01, "lower_95": -0.03, "upper_95": 0.01})
                for alignment in summary.GAP_ALIGNMENTS:
                    drift_rows.append({"model_training": model, "classifier": classifier,
                                       "statistic": "gap_change", "alignment": alignment,
                                       "difference": -0.02, "lower_95": -0.05, "upper_95": 0.01})
        return pd.DataFrame(comparison_rows), pd.DataFrame(drift_rows)

    def test_six_panels_with_one_dot_per_series_and_row(self):
        import matplotlib.pyplot as plt

        figure = figure_script.draw_figure(*self.tables())
        try:
            axes = [axis for axis in figure.axes if axis.get_title(loc="left")]
            self.assertEqual(len(axes), 6)
            counts = []
            for axis in axes:
                dots = [line for line in axis.lines if line.get_marker() == "o"]
                counts.append(sum(len(line.get_xdata()) for line in dots))
                for line in dots:
                    self.assertTrue(np.isfinite(np.asarray(line.get_xdata(), dtype=float)).all())
            # Rows of panels: 3 comparisons, 4 changes, 2 changes of the gap. 3 series each.
            self.assertEqual(counts, [9, 9, 12, 12, 6, 6])
        finally:
            plt.close(figure)

    def test_figure_keys_match_the_merged_tables(self):
        for source, _, rows in figure_script.PANELS:
            for key, _ in rows:
                if source == "comparisons":
                    self.assertIn(key, [pair[:2] for pair in summary.COMPARISON_PAIRS])
                else:
                    statistic, alignment = key
                    allowed = summary.GAP_ALIGNMENTS
                    if statistic == "half_change":
                        allowed = summary.CHANGE_ALIGNMENTS
                    self.assertIn(alignment, allowed)


if __name__ == "__main__":
    unittest.main()
