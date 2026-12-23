"""Synthetic checks of the MDM minimum margin job of batches 2 and 3 (no EEG data).

Batch 2: the minimum margin. Batch 3: larger budgets.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import merge_results
from tests.helpers import one_subject_data


class MinimumMarginJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_minimum_margin as job

        cls.data = one_subject_data()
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


class BudgetJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.sweeps import mdm_minimum_margin as job

        data = one_subject_data()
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
        data = one_subject_data(n_per_class=5, n_channels=3)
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


if __name__ == "__main__":
    unittest.main()
