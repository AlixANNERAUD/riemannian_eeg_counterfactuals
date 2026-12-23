"""Synthetic checks of the sweep task grids and of the merge summaries (no EEG data)."""

import functools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, tasks
from scripts.sweeps.summary_statistics import (both_success_ratio, failure_aware_ratio,
                                               summarise_cross_validation, with_scopes)


class TaskGridTests(unittest.TestCase):
    def test_counts_match_the_requested_grids(self):
        self.assertEqual(tasks.task_count("mdm-directions"), 9 * 10)
        self.assertEqual(tasks.task_count("spdnet-cross-validation"), 9 * 3 * 5)
        self.assertEqual(tasks.task_count("spdnet-directions"), 9 * 5 * 3)
        self.assertEqual(tasks.task_count("leave-one-subject-out"), 9 * 3)
        self.assertEqual(tasks.task_count("leave-one-subject-out-recentred"), 9 * 3)
        self.assertEqual(tasks.task_count("spdnet-rank-two"), 9 * 5 * 3)
        self.assertEqual(tasks.task_count("spdnet-axis-optimisation"), 9 * 5 * 3)
        self.assertEqual(tasks.task_count("mdm-minimum-margin"), 9 * 10 * 5)

    def test_every_task_is_unique_and_has_a_unique_file(self):
        for job in tasks.JOBS:
            parameters = tasks.all_tasks(job)
            self.assertEqual(len(parameters), tasks.task_count(job))
            names = {tasks.result_file_name(job, task) for task in parameters}
            self.assertEqual(len(names), len(parameters))

    def test_last_parameter_changes_fastest_and_first_task_is_the_notebook_case(self):
        self.assertEqual(tasks.task_parameters("mdm-directions", 0), {"subject": 1, "split_seed": 0})
        self.assertEqual(tasks.task_parameters("mdm-directions", 1), {"subject": 1, "split_seed": 1})
        self.assertEqual(tasks.task_parameters("mdm-directions", 10), {"subject": 2, "split_seed": 0})
        self.assertEqual(
            tasks.task_parameters("spdnet-cross-validation", 5),
            {"subject": 1, "fold": 1, "network_seed": 42},
        )
        self.assertEqual(
            tasks.task_parameters("spdnet-directions", 0),
            {"subject": 1, "split_seed": 0, "network_seed": 42},
        )

    def test_out_of_range_and_unknown_jobs_are_rejected(self):
        with self.assertRaises(ValueError):
            tasks.task_parameters("mdm-directions", 90)
        with self.assertRaises(ValueError):
            tasks.task_parameters("mdm-directions", -1)
        with self.assertRaises(ValueError):
            tasks.task_count("unknown")

    def test_file_name_spells_out_the_parameters(self):
        name = tasks.result_file_name("spdnet-directions", {"subject": 3, "split_seed": 4, "network_seed": 42})
        self.assertEqual(name, "subject-03_split-04_network-seed-42.csv")

    def test_file_name_of_a_minimum_margin(self):
        parameters = {"subject": 2, "split_seed": 7, "minimum_margin": 0.05}
        self.assertEqual(tasks.result_file_name("mdm-minimum-margin", parameters),
                         "subject-02_split-07_minimum-margin-0.05.csv")
        parameters["minimum_margin"] = 0.0
        self.assertEqual(tasks.result_file_name("mdm-minimum-margin", parameters),
                         "subject-02_split-07_minimum-margin-0.csv")

    def test_task_index_comes_from_the_argument_or_slurm(self):
        self.assertEqual(tasks.resolve_task_index(7), 7)
        with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "12"}):
            self.assertEqual(tasks.resolve_task_index(None), 12)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                tasks.resolve_task_index(None)

    def test_pending_tasks_skip_existing_results(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            path = tasks.result_path(directory, "leave-one-subject-out", 4)
            path.parent.mkdir(parents=True)
            path.write_text("done\n")
            pending = tasks.pending_tasks(directory, "leave-one-subject-out")
            self.assertEqual(len(pending), 26)
            self.assertNotIn(4, pending)


def mdm_trials():
    """Two splits of one subject; the second dominant search fails."""
    return pd.DataFrame({
        "subject": [1, 1, 1],
        "split_seed": [0, 0, 1],
        "reference_distance": [1.0, 2.0, 1.0],
        "margin_floor": [0.5, 0.5, 0.25],
        "initial_margin": [-1.0, -1.0, -0.5],
        "status": ["ok", "ok", "ok"],
        "reference_success": [True, True, True],
        "dominant_success": [True, False, True],
        "dominant_distance": [1.2, np.nan, 0.9],
        "dominant_flipped_success": [False, False, False],
        "dominant_flipped_distance": [np.nan, np.nan, np.nan],
        "gradient_success": [True, True, True],
        "gradient_distance": [0.6, 1.0, 0.3],
        "gradient_rank1_success": [True, True, True],
        "gradient_rank1_distance": [0.7, 1.5, 0.5],
        "random_success_fraction": [0.0, 0.1, 0.0],
        "random_median_distance": [np.nan, 1.9, np.nan],
    })


class MdmSummaryTests(unittest.TestCase):
    def setUp(self):
        rows = merge_results.summarise_mdm_directions(mdm_trials())
        self.summary = pd.DataFrame(rows).set_index("direction")

    def test_failures_count_as_infinite_distance(self):
        dominant = self.summary.loc["dominant"]
        self.assertAlmostEqual(dominant["flip_rate"], 2 / 3)
        # Ratios to the reference: 1.2, inf, 0.9 -> median 1.2.
        self.assertAlmostEqual(dominant["ratio_to_reference_median"], 1.2)
        self.assertTrue(np.isinf(self.summary.loc["dominant_flipped", "ratio_to_reference_median"]))

    def test_ratio_to_the_margin_floor(self):
        # 0.7 / 0.5, 1.5 / 0.5, 0.5 / 0.25 -> 1.4, 3.0, 2.0.
        self.assertAlmostEqual(self.summary.loc["gradient_rank1", "ratio_to_floor_median"], 2.0)

    def test_random_directions_use_the_fraction_and_the_median_distance(self):
        random = self.summary.loc["random"]
        self.assertAlmostEqual(random["flip_rate"], 0.1 / 3)
        self.assertTrue(np.isinf(random["ratio_to_reference_median"]))

    def test_split_rates(self):
        dominant = self.summary.loc["dominant"]
        self.assertEqual(dominant["splits"], 2)
        self.assertAlmostEqual(dominant["flip_rate_split_mean"], (0.5 + 1.0) / 2)

    def test_positive_margin_is_rejected(self):
        trials = mdm_trials()
        trials.loc[0, "initial_margin"] = 0.1
        with self.assertRaises(ValueError):
            merge_results.merge_mdm_directions(trials)

    def test_scopes_contain_all_and_each_subject(self):
        trials = pd.concat([mdm_trials(), mdm_trials().assign(subject=2)], ignore_index=True)
        table = with_scopes(trials, merge_results.summarise_mdm_directions)
        self.assertEqual(sorted(table["scope"].unique()), ["1", "2", "all"])


class CrossValidationSummaryTests(unittest.TestCase):
    def test_seed_means_and_wins(self):
        rows = []
        for fold, mdm in enumerate((0.70, 0.80, 0.90)):
            rows.append({"subject": 1, "fold": fold, "network_seed": 42, "spdnet_accuracy": mdm + 0.05,
                         "mdm_accuracy": mdm})
            rows.append({"subject": 1, "fold": fold, "network_seed": 0, "spdnet_accuracy": mdm - 0.05,
                         "mdm_accuracy": mdm})
            rows.append({"subject": 1, "fold": fold, "network_seed": 1, "spdnet_accuracy": mdm,
                         "mdm_accuracy": mdm})
        table = summarise_cross_validation(pd.DataFrame(rows)).set_index("subject")
        self.assertAlmostEqual(table.loc[1, "mdm_accuracy"], 0.80)
        self.assertAlmostEqual(table.loc[1, "spdnet_accuracy_mean"], 0.80)
        self.assertAlmostEqual(table.loc[1, "spdnet_accuracy_seed_42"], 0.85)
        # Seed 42 wins, seed 1 ties (counted), seed 0 loses.
        self.assertEqual(table.loc[1, "seeds_spdnet_at_least_mdm"], 2)


class SpdnetSummaryTests(unittest.TestCase):
    def test_budget_fraction_and_cosine(self):
        trials = pd.DataFrame({
            "subject": [1, 1, 1], "split_seed": [0, 0, 0], "network_seed": [42, 42, 42],
            "budget": [2.0, 2.0, 4.0], "status": ["ok"] * 3,
            "mdm_correct": [True, False, True],
            "cosine_first_axis": [0.8, np.nan, 0.6],
            "spdnet_accuracy": [0.9] * 3, "mdm_accuracy": [0.8] * 3,
            "reference_success": [True] * 3, "reference_distance": [1.0, 1.0, 2.0],
            "gradient_success": [True] * 3, "gradient_distance": [0.2, 0.2, 0.4],
            "gradient_rank1_success": [True, False, True], "gradient_rank1_distance": [0.5, np.nan, 1.0],
            "gradient_rank1_flipped_success": [False] * 3, "gradient_rank1_flipped_distance": [np.nan] * 3,
            "random_success_fraction": [0.0] * 3, "random_median_distance": [np.nan] * 3,
        })
        summary = pd.DataFrame(merge_results.summarise_spdnet_directions(trials)).set_index("direction")
        axis = summary.loc["gradient_rank1"]
        self.assertAlmostEqual(axis["flip_rate"], 2 / 3)
        self.assertAlmostEqual(axis["budget_fraction_median"], 0.25)  # 0.25, inf, 0.25
        self.assertEqual(axis["cosine_trials"], 2)
        self.assertAlmostEqual(axis["cosine_first_axis_median"], 0.7)
        per_task = merge_results.summarise_spdnet_tasks(trials)
        self.assertEqual(len(per_task), 1)
        self.assertAlmostEqual(per_task.loc[0, "gradient_rank1_flip_rate"], 2 / 3)


class ReadJobTests(unittest.TestCase):
    def test_missing_files_are_counted(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            for index in (0, 3):
                path = tasks.result_path(directory, "leave-one-subject-out", index)
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([{**tasks.task_parameters("leave-one-subject-out", index), "value": index}]).to_csv(
                    path, index=False)
            table, missing = merge_results.read_job(directory, "leave-one-subject-out")
            self.assertEqual(missing, 25)
            self.assertEqual(sorted(table["value"]), [0, 3])

    def test_empty_result_files_are_skipped(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as directory:
            full = tasks.result_path(directory, "leave-one-subject-out", 0)
            full.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"value": 1}]).to_csv(full, index=False)
            empty = tasks.result_path(directory, "leave-one-subject-out", 1)
            pd.DataFrame([]).to_csv(empty, index=False)
            table, missing = merge_results.read_job(directory, "leave-one-subject-out")
            self.assertEqual(missing, 25)
            self.assertEqual(list(table["value"]), [1])


class FailureAwareRatioTests(unittest.TestCase):
    def test_failures_stay_infinite_with_a_missing_denominator(self):
        distance = pd.Series([1.0, np.inf, np.inf, 2.0])
        denominator = pd.Series([2.0, 4.0, np.nan, np.nan])
        ratio = failure_aware_ratio(distance, denominator)
        self.assertEqual(ratio[0], 0.5)
        self.assertTrue(np.isinf(ratio[1]))
        self.assertTrue(np.isinf(ratio[2]))
        self.assertTrue(np.isnan(ratio[3]))

    def test_both_success_ratio_drops_failures_of_either_side(self):
        distance = pd.Series([1.0, np.inf, 3.0, np.inf])
        reference = pd.Series([2.0, 4.0, np.inf, np.inf])
        ratio = both_success_ratio(distance, reference)
        self.assertEqual(list(ratio), [0.5])


class StatusCheckTests(unittest.TestCase):
    def test_error_rows_stop_the_merge(self):
        trials = mdm_trials()
        trials.loc[1, "status"] = "error"
        with self.assertRaises(ValueError):
            merge_results.merge_mdm_directions(trials)


# ---------------------------------------------------------------------------
# Batch 2
# ---------------------------------------------------------------------------

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def scratch_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))


class ProvenanceTests(unittest.TestCase):
    def test_commit_comes_from_the_environment(self):
        from scripts.sweeps import common
        with patch.dict(os.environ, {"SWEEP_COMMIT": "abc123"}):
            self.assertEqual(common.code_commit(), "abc123")

    def test_commit_comes_from_the_file_outside_a_git_repository(self):
        from scripts.sweeps import common
        with scratch_directory() as directory, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SWEEP_COMMIT", None)
            with patch.object(common, "REPOSITORY_ROOT", common.Path(directory)):
                with patch("subprocess.run", side_effect=OSError("no git")):
                    self.assertEqual(common.code_commit(), "unknown")
                    (common.Path(directory) / common.COMMIT_FILE).write_text("def456\n")
                    self.assertEqual(common.code_commit(), "def456")

    def test_each_row_gets_the_job_and_the_commit(self):
        from scripts.sweeps import common
        with scratch_directory() as directory, patch.dict(os.environ, {"SWEEP_COMMIT": "abc123"}):
            with patch.object(common, "load_covariances", return_value={}), patch.object(common, "limit_threads"):
                common.run_task("leave-one-subject-out", "test", lambda data, **parameters: [{"value": 1}],
                                ["--task-index", "4", "--results-directory", directory])
            table = pd.read_csv(tasks.result_path(directory, "leave-one-subject-out", 4))
        self.assertEqual(table.loc[0, "job"], "leave-one-subject-out")
        self.assertEqual(table.loc[0, "commit"], "abc123")
        self.assertEqual(table.loc[0, "test_subject"], 2)

    def test_manifest_counts_tasks_rows_and_commits(self):
        table = pd.DataFrame({"commit": ["a", "a", "b"]})
        entry = merge_results.job_manifest("leave-one-subject-out", table, missing=25)
        self.assertEqual(entry["tasks_with_result"], 2)
        self.assertEqual(entry["rows"], 3)
        self.assertEqual(entry["commits"], {"a": 2, "b": 1})
        old = merge_results.job_manifest("leave-one-subject-out", pd.DataFrame({"value": [1]}), missing=0)
        self.assertEqual(old["commits"], {"not recorded": 1})

    def test_every_committed_table_belongs_to_its_job(self):
        manifest_path = Path(__file__).parents[1] / "results" / "sweeps" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for job, entry in manifest.items():
            for name in entry["outputs"]:
                self.assertEqual(merge_results._output_job(name), job, name)


def cached_copy(function):
    """Compute the table of each argument list once and give each caller a copy, which it can change."""
    cached = functools.cache(function)

    @functools.wraps(function)
    def copy_of_cached(*arguments):
        return cached(*arguments).copy()

    return copy_of_cached


def shifted_subjects(seed=0, subjects=(1, 2, 3), trials_per_session=12, n_channels=4):
    """Two-class covariances; each subject has its own congruence shift A C Aᵀ."""
    from tests.test_counterfactuals import two_class_dataset

    rng = np.random.default_rng(seed)
    blocks = {"covariances": [], "labels": [], "subjects": [], "sessions": []}
    for subject in subjects:
        X, y = two_class_dataset(seed=seed + subject, n_per_class=trials_per_session, n_channels=n_channels)
        shift = np.eye(n_channels) + 0.5 * rng.standard_normal((n_channels, n_channels))
        blocks["covariances"].append(shift @ X @ shift.T)
        blocks["labels"].append(np.where(y == "a", "left_hand", "right_hand"))
        blocks["subjects"].append(np.full(len(y), subject))
        blocks["sessions"].append(np.tile(["0train", "1test"], len(y) // 2))
    return {name: np.concatenate(values) for name, values in blocks.items()}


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
        from utilities.classification.mdm import evaluate_mdm

        calls = []

        def fake_train_and_predict(X_train, y_train, X_test, network_seed):
            calls.append(X_test)
            _, predictions, _ = evaluate_mdm(X_train, y_train, X_test)
            return predictions, [1.0, 0.5], 0.1

        data = shifted_subjects()
        with patch.object(job, "train_and_predict", fake_train_and_predict):
            rows = pd.DataFrame(job.compute(data, test_subject=3, network_seed=42))
            shuffled = dict(data, labels=data["labels"].copy())
            test = shuffled["subjects"] == 3
            shuffled["labels"][test] = shuffled["labels"][test][::-1]
            job.compute(shuffled, test_subject=3, network_seed=42)
        self.assertEqual(list(rows["variant"]), list(merge_results.LOSO_VARIANTS))
        self.assertEqual(list(rows["test_trials"]), [24, 12, 24, 12])
        # The fake network equals the MDM, so both models agree on every variant.
        np.testing.assert_allclose(rows["spdnet_accuracy"], rows["mdm_accuracy"])
        # The test labels do not change the recentred test matrices.
        np.testing.assert_allclose(calls[1], calls[3])
        # Calibration: the second session is whitened by the mean of the first session.
        covariances = data["covariances"][data["subjects"] == 3]
        sessions = data["sessions"][data["subjects"] == 3]
        expected = job.whiten(covariances[sessions == "1test"],
                              job.riemannian_mean(covariances[sessions == "0train"]))
        np.testing.assert_allclose(calls[1][24:], expected)


class RecentredSummaryTests(unittest.TestCase):
    def rows(self):
        rows = []
        for variant in merge_results.LOSO_VARIANTS:
            for subject in (1, 2):
                for seed, value in ((42, 0.6), (0, 0.8)):
                    rows.append({"variant": variant, "test_subject": subject, "network_seed": seed,
                                 **{column: value for column in merge_results.LOSO_COLUMNS}})
        return pd.DataFrame(rows)

    def test_summary_has_one_block_per_variant(self):
        table = merge_results.summarise_leave_one_subject_out_recentred(self.rows())
        self.assertEqual(len(table), 4 * 3)
        overall = table[(table["variant"] == "recentred_calibration") & (table["test_subject"] == "all")]
        self.assertAlmostEqual(overall["spdnet_accuracy"].iloc[0], 0.7)

    def test_raw_rows_are_compared_with_job_four(self):
        rows = self.rows()
        batch_one = rows[rows["variant"] == "raw_all"].drop(columns="variant").copy()
        repeats = {"raw_all": None}
        self.assertEqual(merge_results.largest_repeat_difference(rows, batch_one, repeats), 0.0)
        batch_one["mdm_accuracy"] += 0.01
        self.assertAlmostEqual(merge_results.largest_repeat_difference(rows, batch_one, repeats), 0.01)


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


def synthetic_spdnet_task():
    """Task dictionary of `prepare_spdnet_task` with an untrained network and synthetic trials."""
    from pyriemann.classification import MDM
    from sklearn.preprocessing import LabelEncoder

    from tests.test_counterfactuals import two_class_dataset
    from utilities.classification.spdnet import build_spdnet
    from utilities.spdnet_counterfactuals import freeze_spdnet_float64, spdnet_logits

    X, y = two_class_dataset(seed=1, n_per_class=8, n_channels=5)
    encoder = LabelEncoder().fit(y)
    y_int = encoder.transform(y)
    model = freeze_spdnet_float64(build_spdnet(5, seed=3).eval())
    mdm = MDM(metric="riemann").fit(X, y)
    centres = {code: mdm.covmeans_[list(mdm.classes_).index(encoder.classes_[code])] for code in (0, 1)}
    predictions = spdnet_logits(model, X).argmax(axis=1)
    # Every trial is "correct" for the network, so that the job processes all of them.
    return {"model": model, "mdm": mdm, "encoder": encoder, "X_test": X, "y_test": encoder.classes_[predictions],
            "y_test_int": predictions, "test_index": np.arange(len(y)), "mdm_predictions": mdm.predict(X),
            "float64_predictions": predictions, "centres": centres, "task_columns": {"spdnet_accuracy": 1.0}}


@unittest.skipUnless(HAS_TORCH, "PyTorch extra not installed")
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


class MinimumMarginJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_minimum_margin as job
        from tests.test_counterfactuals import two_class_dataset

        X, y = two_class_dataset(seed=2, n_per_class=20, n_channels=4)
        cls.data = {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}
        cls.rows = {}
        with patch.object(job, "MAX_ITERATIONS", 5):
            for kappa in (0.0, 0.25):
                cls.rows[kappa] = pd.DataFrame(job.compute(cls.data, subject=1, split_seed=0, minimum_margin=kappa))

    def test_minimum_margin_is_reached_and_checked(self):
        rows = self.rows[0.25]
        self.assertTrue(rows["status"].eq("ok").all())
        flipped = np.isfinite(rows["optimised_distance"])
        self.assertTrue(flipped.any())
        self.assertTrue(rows.loc[flipped, "optimised_verified"].all())
        self.assertTrue((rows.loc[flipped, "optimised_margin"] > 0.25).all())
        self.assertTrue((rows.loc[flipped, "optimised_distance"] <= rows.loc[flipped, "gradient_distance"]).all())
        self.assertTrue((rows.loc[flipped, "optimised_distance"] >= rows.loc[flipped, "margin_floor"]).all())

    def test_probabilities_follow_their_definitions(self):
        rows = self.rows[0.25]
        flipped = rows[np.isfinite(rows["gradient_distance"])]
        margin = flipped["gradient_margin"]
        squared = flipped["gradient_distance_current"] ** 2 - flipped["gradient_distance_target"] ** 2
        np.testing.assert_allclose(flipped["gradient_probability"], 1 / (1 + np.exp(-squared)), rtol=1e-9)
        np.testing.assert_allclose(flipped["gradient_probability_linear"], 1 / (1 + np.exp(-margin)), rtol=1e-9)
        self.assertTrue((rows["initial_probability"] < 0.5).all())

    def test_a_larger_margin_needs_a_larger_distance(self):
        merged = merge_results.add_zero_margin_distance(
            pd.concat([rows.assign(subject=1, split_seed=0, minimum_margin=kappa)
                       for kappa, rows in self.rows.items()], ignore_index=True))
        larger = merged[merged["minimum_margin"] == 0.25]
        both = np.isfinite(larger["gradient_distance"])
        self.assertTrue((larger.loc[both, "gradient_distance"] > larger.loc[both, "gradient_distance_at_zero"]).all())
        summary = pd.DataFrame(merge_results.summarise_minimum_margin(merged)).set_index("minimum_margin")
        self.assertAlmostEqual(summary.loc[0.0, "gradient_to_zero_margin_median"], 1.0)
        self.assertGreater(summary.loc[0.25, "gradient_to_zero_margin_median"], 1.0)


class BatchTwoSummaryTests(unittest.TestCase):
    def test_rank_two_summary_and_signs(self):
        trials = pd.DataFrame({
            "subject": [1, 1, 1, 1], "split_seed": [0] * 4, "network_seed": [42] * 4,
            "subject_trial_index": [0, 1, 2, 3], "budget": [2.0] * 4, "status": ["ok"] * 4,
            "mdm_correct": [True, True, True, False], "opposite_signs": [True, True, False, True],
            "matching_axis": [1, 2, 2, 1], "matching_axis_same_sign": [True, True, False, True],
            "first_axis_same_sign": [True, False, False, True],
            "cosine_first_axis": [0.9, 0.1, 0.2, np.nan], "cosine_second_axis": [0.1, 0.8, 0.3, np.nan],
            "cosine_plane": [0.91, 0.81, 0.36, np.nan],
            "gradient_success": [True] * 4, "gradient_distance": [0.2, 0.2, 0.2, 0.2],
            "first_axis_success": [True, True, True, False], "first_axis_distance": [0.4, 0.5, 1.0, np.nan],
            "second_axis_success": [False, True, True, True], "second_axis_distance": [np.nan, 1.0, 1.0, 1.0],
            "rank_two_success": [True] * 4, "rank_two_distance": [0.2, 0.25, 0.5, 0.5],
            **{f"{name}_slope": [1.0] * 4 for name in merge_results.RANK_TWO_DIRECTIONS},
        })
        summary = pd.DataFrame(merge_results.summarise_rank_two(trials)).set_index("direction")
        rank_two = summary.loc["rank_two"]
        # Ratios to the first axis: 0.5, 0.5, 0.5, inf (first axis failed, rank two did not).
        self.assertAlmostEqual(rank_two["ratio_to_first_axis_median"], 0.5)
        self.assertAlmostEqual(summary.loc["second_axis", "flip_rate"], 0.75)
        self.assertAlmostEqual(rank_two["matching_axis_same_sign_share"], 2 / 3)
        self.assertAlmostEqual(rank_two["opposite_signs_share"], 0.75)
        signs = merge_results.sign_table(trials)
        strict = signs[signs["minimum_matching_cosine"] == 0.5]
        self.assertEqual(int(strict["trials"].sum()), 2)

    def test_first_axis_is_compared_with_job_three(self):
        trials = pd.DataFrame({"subject": [1, 1], "split_seed": [0, 0], "network_seed": [42, 42],
                               "subject_trial_index": [3, 4], "first_axis_distance": [0.5, 0.7],
                               "cosine_first_axis": [0.2, np.nan]})
        batch_one = trials.rename(columns={"first_axis_distance": "gradient_rank1_distance"}).copy()
        batch_one.loc[1, "gradient_rank1_distance"] = 0.7 + 1e-9
        check = merge_results.compare_first_axis_with_batch_one(trials, batch_one)
        self.assertEqual(check["paired_trials"], 2)
        self.assertAlmostEqual(check["max_distance_difference"], 1e-9)
        self.assertEqual(check["max_cosine_difference"], 0.0)

    def test_axis_optimisation_summary(self):
        trials = pd.DataFrame({
            "subject": [1, 1, 1], "status": ["ok"] * 3, "mdm_correct": [True, False, True],
            "gradient_initial_distance": [1.0, 2.0, np.inf], "gradient_distance": [0.9, 2.0, np.inf],
            "gradient_verified": [True, True, False], "gradient_cosine": [0.99, 1.0, 1.0],
            "gradient_iterations": [4, 0, 0], "gradient_stop_reason": ["no_decrease", "stationary", "initial_failure"],
            "second_initial_distance": [1.5, np.inf, 3.0], "second_distance": [0.8, np.inf, 2.5],
            "cosine_gradient_mdm": [0.1, np.nan, 0.7], "cosine_optimised_mdm": [0.2, np.nan, 0.7],
        })
        row = merge_results.summarise_axis_optimisation(trials)[0]
        # Ratios 0.9, 1.0, inf -> median 1.0; the second start wins on trials 0 and 2.
        self.assertAlmostEqual(row["optimised_to_gradient_median"], 1.0)
        self.assertAlmostEqual(row["gain_above_5_percent_share"], 1 / 3)
        self.assertAlmostEqual(row["second_optimised_better_share"], 2 / 3)
        # Best of both / gradient axis: 0.8, 1.0, and 0 where only the second start flips.
        self.assertAlmostEqual(row["best_of_both_to_gradient_median"], 0.8)
        self.assertEqual(row["cosine_trials"], 2)


if __name__ == "__main__":
    unittest.main()
