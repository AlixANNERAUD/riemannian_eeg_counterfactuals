"""Synthetic checks of the dataset parameter of the sweeps (batch 11, Lee2019_MI), without EEG data."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import causal_alignment, common, datasets, lee2019_mi_figure, lee2019_mi_summary
from scripts.sweeps import merge_results
from scripts.sweeps import prepare_covariances, tasks
from tests.test_sweeps import cached_copy
from tests.test_sweeps_batch_seven import TEST_SUBJECT, synthetic_data
from tests.test_sweeps_batch_three import fake_train_and_predict


def scratch_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))


def lee_style_data():
    """The synthetic data of batch 7 with the session, run and dataset names of Lee2019_MI.

    Each session has an offline run (``1train``) and then an online run
    (``4test``), and each trial has an event sample that increases inside a run.
    """
    data = synthetic_data()
    sessions = np.where(data["sessions"] == "0train", "1", "2")
    runs = np.empty(len(sessions), dtype=object)
    samples = np.zeros(len(sessions), dtype=np.int64)
    for subject in np.unique(data["subjects"]):
        for session in ("1", "2"):
            positions = np.flatnonzero((data["subjects"] == subject) & (sessions == session))
            half = len(positions) // 2
            runs[positions[:half]] = "1train"
            runs[positions[half:]] = "4test"
            samples[positions[:half]] = 1000 + 500 * np.arange(half)
            samples[positions[half:]] = 1000 + 500 * np.arange(len(positions) - half)
    return dict(data, sessions=sessions, runs=runs.astype(str), event_samples=samples,
                dataset=np.asarray("Lee2019_MI"))


def run_causal_task(data, model_training=None):
    with patch.object(causal_alignment, "train_and_predict", fake_train_and_predict()):
        rows = causal_alignment.compute(data, test_subject=TEST_SUBJECT, network_seed=42,
                                        model_training=model_training)
    return pd.DataFrame(rows)


@cached_copy
def causal_rows() -> pd.DataFrame:
    """Causal alignment rows of three subjects and two network seeds."""
    data = lee_style_data()
    frames = []
    for seed in (42, 0):
        for subject in (1, 2, 3):
            with patch.object(causal_alignment, "train_and_predict", fake_train_and_predict()):
                rows = causal_alignment.compute(data, test_subject=subject, network_seed=seed)
            frame = pd.DataFrame(rows).assign(test_subject=subject, network_seed=seed,
                                              job="lee2019-mi-causal-alignment", commit="test")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


class DatasetSettingsTests(unittest.TestCase):
    def test_settings_of_the_two_datasets(self):
        bnci = datasets.settings("BNCI2014_001")
        lee = datasets.settings("Lee2019_MI")
        self.assertEqual(bnci.subjects, tuple(range(1, 10)))
        self.assertEqual(bnci.sessions, ("0train", "1test"))
        self.assertEqual(lee.all_subjects, tuple(range(1, 55)))
        self.assertEqual(sorted(lee.excluded_subjects), [12, 27, 30, 48, 50, 51])
        self.assertEqual(len(lee.subjects), 48)
        self.assertNotIn(27, lee.subjects)
        self.assertEqual(lee.sessions, ("1", "2"))
        self.assertEqual(lee.moabb_options, {"test_run": True})
        with self.assertRaises(ValueError):
            datasets.settings("unknown")

    def test_default_covariance_paths(self):
        environment = {"SWEEP_COVARIANCES": "a/bnci.npz", "SWEEP_DATA": "data"}
        with patch.dict(os.environ, environment):
            self.assertEqual(datasets.default_covariance_path("BNCI2014_001"), "a/bnci.npz")
            self.assertEqual(datasets.default_covariance_path("Lee2019_MI"),
                             os.path.join("data", "lee2019-mi-covariances.npz"))
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(datasets.default_covariance_path("BNCI2014_001"),
                             os.path.join("sweep-data", "covariances.npz"))

    def test_a_file_without_dataset_holds_bnci(self):
        self.assertEqual(datasets.dataset_of({}), "BNCI2014_001")
        self.assertEqual(datasets.dataset_of({"dataset": np.asarray("Lee2019_MI")}), "Lee2019_MI")
        datasets.check_dataset({}, "BNCI2014_001")
        with self.assertRaisesRegex(ValueError, "holds BNCI2014_001"):
            datasets.check_dataset({}, "Lee2019_MI")

    def test_flat_electrode_trials(self):
        covariances = np.stack([np.eye(3), np.diag([1.0, 1e-9, 2.0]), np.diag([3.0, 2.0, 1e-6])])
        np.testing.assert_array_equal(datasets.flat_electrode_trials(covariances), [False, True, False])

    def test_leading_number_of_session_and_run_names(self):
        self.assertEqual(datasets.leading_number("4test"), 4)
        self.assertEqual(datasets.leading_number("0"), 0)
        self.assertEqual(datasets.leading_number("12train"), 12)
        with self.assertRaises(ValueError):
            datasets.leading_number("train")


class DatasetJobTests(unittest.TestCase):
    def test_grids_of_the_lee2019_jobs(self):
        self.assertEqual(tasks.task_count("lee2019-mi-spdnet-cross-validation"), 48 * 3 * 5)
        self.assertEqual(tasks.task_count("lee2019-mi-causal-alignment"), 5 * 48 * 3)
        self.assertEqual(tasks.job_dataset("lee2019-mi-causal-alignment"), "Lee2019_MI")
        self.assertEqual(tasks.job_dataset("causal-alignment"), "BNCI2014_001")
        first = tasks.task_parameters("lee2019-mi-causal-alignment", 0)
        self.assertEqual(first, {"model_training": "raw", "test_subject": 1, "network_seed": 42})

    def test_file_name_of_a_model_training(self):
        parameters = {"model_training": "within_recentred", "test_subject": 3, "network_seed": 42}
        self.assertEqual(tasks.result_file_name("lee2019-mi-causal-alignment", parameters),
                         "model-within-recentred_test-subject-03_network-seed-42.csv")

    def test_job_option_selects_a_job_of_the_same_module(self):
        with patch.dict(os.environ, {"SWEEP_DATA": "data"}):
            options, parameters = common.parse_task_arguments(
                "causal-alignment", "test", ["--job", "lee2019-mi-causal-alignment", "--task-index", "1"])
        self.assertEqual(options.job, "lee2019-mi-causal-alignment")
        self.assertEqual(options.dataset, "Lee2019_MI")
        self.assertEqual(options.covariances, os.path.join("data", "lee2019-mi-covariances.npz"))
        self.assertEqual(parameters, {"model_training": "raw", "test_subject": 1, "network_seed": 0})
        self.assertEqual(options.output.parent.name, "lee2019-mi-causal-alignment")
        with self.assertRaisesRegex(ValueError, "does not use the module"):
            common.parse_task_arguments("causal-alignment", "test",
                                        ["--job", "lee2019-mi-spdnet-cross-validation", "--task-index", "0"])

    def test_a_task_stops_on_a_covariance_file_of_another_dataset(self):
        with scratch_directory() as directory, patch.object(common, "load_covariances", return_value={}):
            with patch.object(common, "limit_threads"), \
                    self.assertRaisesRegex(ValueError, "holds BNCI2014_001"):
                common.run_task("spdnet-cross-validation", "test", lambda data, **parameters: [],
                                ["--job", "lee2019-mi-spdnet-cross-validation", "--task-index", "0",
                                 "--results-directory", directory])


class LeeStyleCausalAlignmentTests(unittest.TestCase):
    def test_sessions_and_runs_of_lee2019_are_accepted(self):
        rows = run_causal_task(lee_style_data())
        self.assertEqual(set(rows["first_session"]), {"1"})
        self.assertEqual(set(rows["second_session"]), {"2"})
        self.assertEqual(list(rows["run"].unique()), ["1train", "4test"])

    def test_bnci_session_names_are_rejected_for_lee2019(self):
        data = lee_style_data()
        renamed = np.where(data["sessions"] == "1", "0train", "1test")
        with self.assertRaisesRegex(ValueError, "expected the sessions"):
            run_causal_task(dict(data, sessions=renamed))

    def test_runs_out_of_order_are_rejected(self):
        data = lee_style_data()
        positions = np.flatnonzero((data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "2"))
        runs = data["runs"].copy()
        runs[positions[0]] = "4test"
        with self.assertRaisesRegex(ValueError, "not in run order"):
            run_causal_task(dict(data, runs=runs))

    def test_events_out_of_order_inside_a_run_are_rejected(self):
        data = lee_style_data()
        positions = np.flatnonzero((data["subjects"] == TEST_SUBJECT) & (data["sessions"] == "2"))
        samples = data["event_samples"].copy()
        samples[positions[[1, 2]]] = samples[positions[[2, 1]]]
        with self.assertRaisesRegex(ValueError, "not in time order"):
            run_causal_task(dict(data, event_samples=samples))

    def test_one_model_gives_the_same_rows_alone_and_with_the_other_models(self):
        data = lee_style_data()
        complete = run_causal_task(data)
        for model in causal_alignment.MODEL_TRAININGS:
            alone = run_causal_task(data, model_training=model)
            expected = complete[complete["model_training"] == model].reset_index(drop=True)
            pd.testing.assert_frame_equal(alone, expected)

    def test_unknown_model_training_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown model training"):
            run_causal_task(lee_style_data(), model_training="unknown")

    def test_session_check_without_event_samples_keeps_the_batch_seven_behaviour(self):
        sessions = np.array(["0train", "0train", "1test", "1test"])
        first, names = causal_alignment.first_session_mask_and_names(sessions, np.array(["0", "1", "0", "1"]))
        np.testing.assert_array_equal(first, [True, True, False, False])
        self.assertEqual(list(names), ["0train", "1test"])


class SubjectFileTests(unittest.TestCase):
    def subject_block(self, subject, channels):
        arrays = {
            "covariances": np.stack([np.eye(len(channels)) * (index + 1) for index in range(4)]),
            "labels": np.array(["left_hand", "right_hand", "left_hand", "right_hand"]),
            "subjects": np.full(4, subject),
            "sessions": np.array(["1", "1", "2", "2"]),
            "runs": np.array(["1train", "4test", "1train", "4test"]),
            "event_samples": np.array([10, 20, 10, 20], dtype=np.int64),
        }
        return arrays, list(channels)

    def test_subject_files_are_merged_in_subject_order(self):
        with scratch_directory() as directory:
            for subject in (2, 1):
                arrays, channels = self.subject_block(subject, ["C3", "Cz", "C4"])
                path = prepare_covariances.subject_file(directory, subject)
                prepare_covariances.write_arrays(path, {**arrays, "channel_names": np.asarray(channels)})
            self.assertEqual(sorted(os.listdir(directory)), ["subject-01.npz", "subject-02.npz"])
            output = os.path.join(directory, "merged.npz")
            prepare_covariances.main(["--dataset", "Lee2019_MI", "--subjects", "1", "2",
                                      "--merge-subject-files", directory, "--output", output])
            data = common.load_covariances(output)
        self.assertEqual(list(data["subjects"]), [1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual(datasets.dataset_of(data), "Lee2019_MI")
        self.assertEqual(list(data["channel_names"]), ["C3", "Cz", "C4"])
        self.assertEqual(data["covariances"].shape, (8, 3, 3))
        self.assertEqual(list(data["event_samples"][:2]), [10, 20])

    def test_different_channels_stop_the_merge(self):
        first = self.subject_block(1, ["C3", "C4"])
        second = self.subject_block(2, ["C4", "C3"])
        with self.assertRaisesRegex(RuntimeError, "subject 2 has different channels"):
            prepare_covariances.merge_blocks([first[0], second[0]], [first[1], second[1]], "Lee2019_MI")

    def test_trial_counts_for_the_log(self):
        arrays, _ = self.subject_block(1, ["C3", "C4"])
        text = prepare_covariances.trial_count_text(arrays)
        expected = "1/1train/left_hand=1 1/4test/right_hand=1 2/1train/left_hand=1 2/4test/right_hand=1"
        self.assertEqual(text, expected)


class LeeSummaryTests(unittest.TestCase):
    def test_causal_tables_and_paired_differences(self):
        rows = causal_rows()
        tables = lee2019_mi_summary.merge_causal_alignment(rows, rows)
        for name in tables:
            self.assertEqual(merge_results._output_job(name), "lee2019-mi-causal-alignment")
        trials = tables["lee2019_mi_causal_alignment_trials.csv.gz"]
        self.assertEqual(set(trials["alignment"]), set(lee2019_mi_summary.TRIAL_ALIGNMENTS))
        comparisons = tables["lee2019_mi_causal_alignment_comparisons.csv"]
        self.assertEqual(set(comparisons["dataset"]), {"Lee2019_MI", "BNCI2014_001"})
        runs = tables["lee2019_mi_causal_alignment_runs.csv.gz"]
        row = comparisons[(comparisons["dataset"] == "Lee2019_MI") & (comparisons["classifier"] == "mdm")
                          & (comparisons["model_training"] == "recentred")
                          & (comparisons["reference_alignment"] == "offline_session_two")].iloc[0]
        complete = runs[runs["first_evaluated_trial"] == 0]
        selected = complete[complete["model_training"] == "recentred"]
        means = selected.groupby(["alignment", "test_subject"])["mdm_balanced_accuracy"].mean()
        difference = means["incremental_identity"] - means["offline_session_two"]
        self.assertAlmostEqual(row["difference"], difference.mean())
        self.assertEqual(row["subjects"], 3)
        self.assertLessEqual(row["lower_95"], row["difference"])
        self.assertEqual(row["holm_family"], lee2019_mi_summary.PRIMARY_FAMILY)
        self.assertAlmostEqual(row["non_inferiority_margin"], lee2019_mi_summary.NON_INFERIORITY_MARGIN)

    def test_tests_of_the_comparisons(self):
        rows = causal_rows()
        tables = lee2019_mi_summary.merge_causal_alignment(rows, None)
        comparisons = tables["lee2019_mi_causal_alignment_comparisons.csv"]
        primary = comparisons[comparisons["holm_family"] == lee2019_mi_summary.PRIMARY_FAMILY]
        other = comparisons[comparisons["holm_family"] == lee2019_mi_summary.OTHER_FAMILY]
        self.assertEqual(len(primary), 6)
        self.assertTrue(other["non_inferiority_p_value"].isna().all())
        self.assertTrue(other["non_inferiority_p_value_holm"].isna().all())
        tested = comparisons.dropna(subset=["p_value"])
        self.assertTrue((tested["p_value_holm"] >= tested["p_value"]).all())
        tested = primary.dropna(subset=["non_inferiority_p_value"])
        corrected = tested["non_inferiority_p_value_holm"]
        self.assertTrue((corrected >= tested["non_inferiority_p_value"]).all())

    def test_non_inferiority_p_value(self):
        result = {"difference": -0.005, "standard_error": 0.002, "subjects": 10, "t_statistic": -2.5}
        p_value = lee2019_mi_summary.non_inferiority_p_value(result, 0.01)
        expected = stats.t.sf(2.5, 9)
        self.assertAlmostEqual(p_value, expected)
        two_sided = lee2019_mi_summary.two_sided_p_value(result)
        expected_two_sided = 2 * stats.t.sf(2.5, 9)
        self.assertAlmostEqual(two_sided, expected_two_sided)
        constant = {"difference": 0.0, "standard_error": 0.0, "subjects": 10, "t_statistic": np.nan}
        self.assertTrue(np.isnan(lee2019_mi_summary.non_inferiority_p_value(constant, 0.01)))

    def test_cross_validation_summary(self):
        folds = pd.DataFrame({
            "subject": [1, 1, 2, 2], "fold": [0, 0, 0, 0], "network_seed": [42, 0, 42, 0],
            "spdnet_accuracy": [0.8, 0.9, 0.6, 0.7], "mdm_accuracy": [0.75, 0.75, 0.55, 0.55],
        })
        tables = lee2019_mi_summary.merge_cross_validation(folds)
        summary = tables["lee2019_mi_spdnet_cross_validation_summary.csv"].set_index("classifier")
        self.assertAlmostEqual(summary.loc["spdnet", "mean"], 0.75)
        self.assertAlmostEqual(summary.loc["mdm", "mean"], 0.65)
        self.assertAlmostEqual(summary.loc["spdnet_minus_mdm", "difference"], 0.1)
        self.assertEqual(summary.loc["mdm", "subjects_below_60_percent"], 1)
        for name in tables:
            self.assertEqual(merge_results._output_job(name), "lee2019-mi-spdnet-cross-validation")

    def test_trial_counts(self):
        data = lee_style_data()
        counts = lee2019_mi_summary.trial_counts(data)
        self.assertEqual(int(counts["trials"].sum()), len(data["labels"]))
        self.assertEqual(set(counts["run"]), {"1train", "4test"})
        self.assertEqual(int(counts["flat_electrode_trials"].sum()), 0)


class LeeFigureTests(unittest.TestCase):
    def test_figure_is_written(self):
        rows = causal_rows()
        tables = lee2019_mi_summary.merge_causal_alignment(rows, rows)
        subjects = pd.DataFrame({"subject": [1, 2, 3], "mdm_accuracy": [0.6, 0.7, 0.8],
                                 "spdnet_accuracy_mean": [0.65, 0.75, 0.85]})
        with scratch_directory() as directory:
            subjects.to_csv(os.path.join(directory, "spdnet_cross_validation_subjects.csv"), index=False)
            lee_subjects = os.path.join(directory, "lee2019_mi_spdnet_cross_validation_subjects.csv")
            subjects.to_csv(lee_subjects, index=False)
            comparisons = tables["lee2019_mi_causal_alignment_comparisons.csv"]
            comparisons.to_csv(os.path.join(directory, "lee2019_mi_causal_alignment_comparisons.csv"),
                               index=False)
            output = os.path.join(directory, "figure.png")
            lee2019_mi_figure.main(["--results-directory", directory, "--output", output])
            self.assertGreater(os.path.getsize(output), 0)


if __name__ == "__main__":
    unittest.main()
