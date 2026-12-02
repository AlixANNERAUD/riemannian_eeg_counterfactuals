"""Synthetic checks of the sweep task grids and of the merge summaries (no EEG data)."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, tasks


class TaskGridTests(unittest.TestCase):
    def test_counts_match_the_requested_grids(self):
        self.assertEqual(tasks.task_count("mdm-directions"), 9 * 10)
        self.assertEqual(tasks.task_count("spdnet-cross-validation"), 9 * 3 * 5)
        self.assertEqual(tasks.task_count("spdnet-directions"), 9 * 5 * 3)
        self.assertEqual(tasks.task_count("leave-one-subject-out"), 9 * 3)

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
        table = merge_results.with_scopes(trials, merge_results.summarise_mdm_directions)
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
        table = merge_results.summarise_cross_validation(pd.DataFrame(rows)).set_index("subject")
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
        ratio = merge_results.failure_aware_ratio(distance, denominator)
        self.assertEqual(ratio[0], 0.5)
        self.assertTrue(np.isinf(ratio[1]))
        self.assertTrue(np.isinf(ratio[2]))
        self.assertTrue(np.isnan(ratio[3]))


if __name__ == "__main__":
    unittest.main()
