"""Synthetic checks of the merge summaries of batches 1 and 2 (no EEG data)."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, tasks
from scripts.sweeps.summary_statistics import (both_success_ratio, failure_aware_ratio,
                                               summarise_cross_validation, with_scopes)
from tests.helpers import scratch_directory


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
        with scratch_directory() as directory:
            for index in (0, 3):
                path = tasks.result_path(directory, "leave-one-subject-out", index)
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([{**tasks.task_parameters("leave-one-subject-out", index), "value": index}]).to_csv(
                    path, index=False)
            table, missing = merge_results.read_job(directory, "leave-one-subject-out")
            self.assertEqual(missing, 25)
            self.assertEqual(sorted(table["value"]), [0, 3])

    def test_empty_result_files_are_skipped(self):
        with scratch_directory() as directory:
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
