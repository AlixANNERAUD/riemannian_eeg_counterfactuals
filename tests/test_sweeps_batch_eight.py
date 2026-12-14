"""Synthetic checks of the rank-two optimisation jobs of batch 8 and of their merge (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results, rank_two_optimisation_rows, rank_two_optimisation_summary, tasks
from tests.test_sweeps import shifted_subjects, synthetic_spdnet_task

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class BatchEightGridTests(unittest.TestCase):
    def test_counts_and_output_tables(self):
        self.assertEqual(tasks.task_count("mdm-rank-two-optimisation"), 9 * 10)
        self.assertEqual(tasks.task_count("spdnet-rank-two-optimisation"), 9 * 5 * 3)
        self.assertEqual(tasks.all_tasks("mdm-rank-two-optimisation"), tasks.all_tasks("mdm-directions"))
        self.assertEqual(tasks.all_tasks("spdnet-rank-two-optimisation"),
                         tasks.all_tasks("spdnet-axis-optimisation"))
        self.assertEqual(merge_results._output_job("spdnet_rank_two_optimisation_summary.csv"),
                         "spdnet-rank-two-optimisation")
        self.assertEqual(merge_results._output_job("spdnet_rank_two_summary.csv"), "spdnet-rank-two")
        self.assertEqual(merge_results._output_job("mdm_rank_two_optimisation_trials.csv.gz"),
                         "mdm-rank-two-optimisation")

    def test_relative_difference(self):
        self.assertAlmostEqual(rank_two_optimisation_rows.relative_difference(1.01, 1.0), 0.01)
        self.assertAlmostEqual(rank_two_optimisation_rows.relative_difference(1e-9, 0.0), 0.1)


def mdm_rows(max_iterations=5):
    from scripts.sweeps import mdm_rank_two_optimisation as job

    data = shifted_subjects(trials_per_session=20)
    with patch.object(rank_two_optimisation_rows, "MAX_ITERATIONS", max_iterations), \
            patch.object(job.common, "TEST_SIZE", 0.5):
        return data, pd.DataFrame(job.compute(data, subject=1, split_seed=0))


class MdmJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.rows = mdm_rows()

    def test_rows(self):
        rows = self.rows
        self.assertGreater(len(rows), 0)
        self.assertTrue(rows["status"].eq("ok").all(), rows["error"].tolist())
        flipped = np.isfinite(rows["optimised_distance"].astype(float))
        self.assertTrue(flipped.any())
        self.assertTrue((rows.loc[flipped, "optimised_distance"]
                         <= rows.loc[flipped, "optimised_initial_distance"]).all())
        # The start is the rank-two direction of the gradient: same flip distance as the fixed search.
        both = flipped & rows["rank_two_success"]
        start = rows.loc[both, "optimised_initial_distance"]
        np.testing.assert_allclose(start, rows.loc[both, "rank_two_distance"], atol=2e-6)
        self.assertTrue(rows.loc[flipped, "check_passed"].astype(bool).all())
        self.assertTrue((rows.loc[flipped, "check_change_rank"] <= 2).all())
        large = rows.loc[flipped, "principal_angle_large"]
        self.assertTrue((large >= rows.loc[flipped, "principal_angle_small"]).all())
        self.assertEqual(len(rows.loc[flipped].iloc[0]["optimised_first_axis"].split()), 4)
        checked = rows.dropna(subset=["derivative_check_distance"])
        self.assertGreater(len(checked), 0)
        self.assertLess(checked[["derivative_check_distance", "derivative_check_angle"]].max().max(), 1e-4)

    def test_merge_with_the_rank_one_optimisation(self):
        rows = self.rows.copy()
        rows["subject"], rows["split_seed"] = 1, 0
        earlier = rows[["subject", "split_seed", "subject_trial_index"]].copy()
        earlier["minimum_margin"] = 0.0
        earlier["optimised_distance"] = rows["first_axis_distance"].fillna(np.inf) * 0.99
        earlier["gradient_distance"] = rows["first_axis_distance"].fillna(np.inf)
        tables = rank_two_optimisation_summary.merge_rank_two_optimisation(
            "mdm", rows, {"mdm-minimum-margin": earlier})
        summary = tables["mdm_rank_two_optimisation_summary.csv"]
        self.assertEqual(list(summary["scope"]), ["all", "1"])
        self.assertEqual(int(summary.loc[0, "trials"]), len(rows))
        trials = tables["mdm_rank_two_optimisation_trials.csv.gz"]
        expected = merge_results.failure_aware_ratio(
            rank_two_optimisation_summary.distance_column(trials, "optimised_distance"),
            rank_two_optimisation_summary.distance_column(trials, "rank_one_optimised_distance"))
        self.assertAlmostEqual(summary.loc[0, "optimised_to_rank_one_optimised_median"],
                               merge_results.quantile(expected, 0.5))
        agreement = tables["mdm_rank_two_optimisation_agreement.csv"]
        self.assertEqual(int(agreement.loc[0, "missing_in_earlier_job"]), 0)
        self.assertLessEqual(agreement.loc[0, "largest_difference"], 1e-12)

    def test_merge_stops_when_a_trial_has_no_rank_one_result(self):
        rows = self.rows.copy()
        rows["subject"], rows["split_seed"] = 1, 0
        earlier = rows[["subject", "split_seed", "subject_trial_index"]].iloc[1:].copy()
        earlier["minimum_margin"] = 0.0
        earlier["optimised_distance"] = 1.0
        earlier["gradient_distance"] = 1.0
        with self.assertRaises(ValueError):
            rank_two_optimisation_summary.merge_rank_two_optimisation(
                "mdm", rows, {"mdm-minimum-margin": earlier})


@unittest.skipUnless(HAS_TORCH, "PyTorch extra not installed")
class SpdnetJobTests(unittest.TestCase):
    def test_rows(self):
        from scripts.sweeps import spdnet_rank_two_optimisation as job
        from utilities.classification.spdnet import build_spdnet

        task = dict(synthetic_spdnet_task(), network=build_spdnet(5, seed=3).eval())
        with patch.object(job, "prepare_spdnet_task", return_value=task), \
                patch.object(rank_two_optimisation_rows, "MAX_ITERATIONS", 3):
            rows = pd.DataFrame(job.compute({}, subject=1, split_seed=0, network_seed=42))
        self.assertEqual(len(rows), len(task["X_test"]))
        self.assertTrue(rows["status"].eq("ok").all(), rows["error"].tolist())
        flipped = np.isfinite(rows["optimised_distance"].astype(float))
        self.assertTrue((rows.loc[flipped, "optimised_distance"]
                         <= rows.loc[flipped, "optimised_initial_distance"]).all())
        self.assertTrue(rows.loc[flipped, "check_passed"].astype(bool).all())
        self.assertIn("check_float32_margin", rows.columns)
        self.assertTrue(rows.loc[~flipped, "optimised_distance"].map(np.isinf).all())


if __name__ == "__main__":
    unittest.main()
