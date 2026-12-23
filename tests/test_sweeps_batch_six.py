"""Synthetic checks of the electrode maps of batch 6 (no EEG data)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import electrode_map_rows as rows_module
from scripts.sweeps import electrode_map_summary, merge_results, tasks
from tests.test_sweeps import shifted_subjects

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def random_spd(rng, n):
    A = rng.standard_normal((n, n))
    return A @ A.T + 0.3 * n * np.eye(n)


def rank_one_counterfactual(C, u, sign, distance):
    from utilities.counterfactuals import tangent_ray
    return tangent_ray(C, sign * np.outer(u, u), distance)


class BatchSixTaskGridTests(unittest.TestCase):
    def test_counts_match_jobs_one_and_three(self):
        self.assertEqual(tasks.task_count("mdm-electrode-maps"), tasks.task_count("mdm-directions"))
        self.assertEqual(tasks.task_count("spdnet-electrode-maps"), tasks.task_count("spdnet-directions"))
        self.assertEqual(tasks.all_tasks("spdnet-electrode-maps"), tasks.all_tasks("spdnet-directions"))

    def test_output_tables_belong_to_their_jobs(self):
        self.assertEqual(merge_results._output_job("mdm_electrode_maps_summary.csv"), "mdm-electrode-maps")
        self.assertEqual(merge_results._output_job("mdm_pattern_maps.csv"), "mdm-electrode-maps")
        self.assertEqual(merge_results._output_job("spdnet_pattern_agreement.csv"), "spdnet-electrode-maps")
        self.assertEqual(merge_results._output_job("mdm_minimal_rank_summary.csv"), "mdm-minimal-rank")


class ElectrodeMapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.n = 6
        self.C = random_spd(rng, self.n)
        self.u = rng.standard_normal(self.n)
        self.u /= np.linalg.norm(self.u)
        self.X_full = random_spd(rng, self.n)

    def test_airm_distance_matches_whitened_log(self):
        from utilities.counterfactuals import whitened_log
        expected = np.linalg.norm(whitened_log(self.C, self.X_full))
        self.assertAlmostEqual(rows_module.airm_distance(self.C, self.X_full), expected, places=10)

    def test_shares_are_between_zero_and_one(self):
        full, shares = rows_module.riemannian_shares(self.C, self.X_full)
        self.assertGreater(full, 0)
        self.assertTrue(np.all(shares >= -1e-12))
        self.assertTrue(np.all(shares <= 1 + 1e-12))

    def test_rank_one_closed_form_and_filter_ranking(self):
        for sign in (1.0, -1.0):
            X = rank_one_counterfactual(self.C, self.u, sign, 0.7)
            full, shares = rows_module.riemannian_shares(self.C, X)
            self.assertAlmostEqual(full, 0.7, places=10)
            closed = rows_module.closed_form_shares(self.C, self.u, sign, 0.7)
            np.testing.assert_allclose(shares, closed, atol=1e-10)
            filter_energy = rows_module.normalised_filter(self.C, self.u) ** 2
            self.assertAlmostEqual(rows_module.spearman(shares, filter_energy), 1.0)

    def test_rank_one_power_map_follows_the_normalised_pattern(self):
        X = rank_one_counterfactual(self.C, self.u, -1.0, 0.5)
        pattern = rows_module.normalised_pattern(self.C, self.u)
        power = rows_module.power_change_db(self.C, X)
        self.assertAlmostEqual(rows_module.spearman(np.abs(power), pattern ** 2), 1.0)
        expected = np.sum(pattern ** 4) / np.sum(pattern ** 2) ** 2
        self.assertAlmostEqual(rows_module.diagonal_share(self.C, X), expected, places=10)

    def test_patterns_have_unit_norm_and_a_fixed_sign(self):
        for function in (rows_module.normalised_pattern, rows_module.raw_pattern, rows_module.normalised_filter):
            first, second = function(self.C, self.u), function(self.C, -self.u)
            np.testing.assert_allclose(first, second)
            self.assertAlmostEqual(np.linalg.norm(first), 1.0)
            self.assertGreater(first[np.argmax(np.abs(first))], 0)

    def test_failed_search_keeps_the_patterns(self):
        names = [f"E{index}" for index in range(self.n)]
        row = rows_module.counterfactual_row(self.C, {"success": False, "distance": None, "covariance": None}, 1.0,
                                             names, axis=self.u, sign=1.0, random_axis=self.u)
        self.assertFalse(row["success"])
        self.assertTrue(np.isnan(row["riemannian_share_E0"]))
        self.assertTrue(np.isfinite(row["pattern_E0"]))
        self.assertTrue(np.isfinite(row["random_raw_pattern_E0"]))
        np.testing.assert_allclose(abs(row["whitened_axis_01"]), abs(self.u[0]))

    def test_random_axis_is_the_first_random_direction_of_job_one(self):
        from utilities.counterfactuals import random_rank_one
        rng = np.random.default_rng([0, 5])
        direction = random_rank_one(rng, self.n)
        axis = rows_module.random_axis(0, 5, self.n)
        np.testing.assert_allclose(np.abs(direction), np.abs(np.outer(axis, axis)), atol=1e-12)


class SummaryTests(unittest.TestCase):
    def test_leading_pattern_ignores_the_sign_of_each_pattern(self):
        rng = np.random.default_rng(0)
        base = rng.standard_normal(5)
        base /= np.linalg.norm(base)
        patterns = np.stack([base, -base, base])
        loading, eigenvalues = electrode_map_summary.leading_pattern(patterns)
        self.assertAlmostEqual(abs(loading @ base), 1.0)
        self.assertAlmostEqual(eigenvalues[0], 1.0)

    def test_ranks_start_at_one_for_the_largest_value(self):
        np.testing.assert_array_equal(electrode_map_summary.ranks([0.1, 0.5, 0.3]), [3, 1, 2])


class MdmJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_directions, mdm_electrode_maps
        cls.data = shifted_subjects(subjects=(1, 2), trials_per_session=20)
        cls.rows = []
        cls.earlier = []
        for subject in (1, 2):
            for split_seed in (0, 1):
                for row in mdm_electrode_maps.compute(cls.data, subject=subject, split_seed=split_seed):
                    cls.rows.append({"subject": subject, "split_seed": split_seed, **row})
                with patch.object(mdm_directions.common, "RANDOM_DIRECTIONS", 1):
                    rows = mdm_directions.compute(cls.data, subject=subject, split_seed=split_seed)
                for row in rows:
                    cls.earlier.append({"subject": subject, "split_seed": split_seed, **row})
        cls.trials = pd.DataFrame(cls.rows)

    def test_flip_distances_are_those_of_job_one(self):
        agreement = electrode_map_summary.compare_with_earlier(self.trials, pd.DataFrame(self.earlier), "mdm")
        self.assertTrue((agreement["success_mismatches"] == 0).all())
        self.assertTrue((agreement["missing_in_new"] == 0).all())
        self.assertLessEqual(agreement["distance_difference_max"].max(), 0.0)

    def test_rows_and_checks(self):
        self.assertTrue((self.trials["status"] == "ok").all())
        self.assertEqual(set(self.trials["direction"]), {"reference", "gradient", "gradient_rank1"})
        rank_one = self.trials[(self.trials["direction"] == "gradient_rank1") & self.trials["success"]]
        self.assertLess(rank_one["closed_form_error"].max(), 1e-8)
        self.assertTrue(np.allclose(rank_one["spearman_riemannian_filter"], 1.0))

    def test_merge_gives_every_table(self):
        # Synthetic data: the motor electrodes do not exist, so name four channels after them.
        trials = self.trials.rename(columns=lambda column: column.replace("E01", "C3").replace("E02", "C4"))
        tables = electrode_map_summary.merge_electrode_maps("mdm", trials, {"mdm-directions": pd.DataFrame(self.earlier)})
        self.assertEqual(set(tables), {
            "mdm_electrode_maps_trials.csv.gz", "mdm_electrode_maps_summary.csv",
            "mdm_electrode_maps_electrodes.csv", "mdm_pattern_maps.csv", "mdm_pattern_agreement.csv",
            "mdm_electrode_maps_agreement.csv"})
        patterns = tables["mdm_pattern_maps.csv"]
        self.assertEqual(set(patterns["source"]), {"method_1", "random", "method_1_raw", "random_raw"})
        self.assertTrue(((patterns["explained_share"] > 0) & (patterns["explained_share"] <= 1 + 1e-12)).all())
        agreement = tables["mdm_pattern_agreement.csv"]
        self.assertEqual(set(agreement["comparison"]),
                         {"splits", "subjects", "random_axis_same_trial", "random_axes_same_task"})
        self.assertIn("method_1_axis", set(agreement["source"]))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class SpdnetJobTests(unittest.TestCase):
    def test_flip_distances_are_those_of_job_three(self):
        from scripts.sweeps import common, spdnet_directions, spdnet_electrode_maps
        data = shifted_subjects(subjects=(1,), trials_per_session=20)
        with patch.object(common, "EPOCHS", 2), patch.object(common, "RANDOM_DIRECTIONS", 1):
            new = pd.DataFrame(spdnet_electrode_maps.compute(data, subject=1, split_seed=0, network_seed=42))
            old = pd.DataFrame(spdnet_directions.compute(data, subject=1, split_seed=0, network_seed=42))
        for frame in (new, old):
            frame["subject"], frame["split_seed"], frame["network_seed"] = 1, 0, 42
        agreement = electrode_map_summary.compare_with_earlier(new, old, "spdnet")
        self.assertTrue((agreement["success_mismatches"] == 0).all())
        self.assertLessEqual(agreement["distance_difference_max"].fillna(0).max(), 0.0)


if __name__ == "__main__":
    unittest.main()
