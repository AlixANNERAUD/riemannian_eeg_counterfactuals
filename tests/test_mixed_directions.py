"""Synthetic checks of the summary of batch 16 (mixed directions), without EEG data."""

import unittest

import numpy as np
import pandas as pd

from scripts.sweeps import explanation_check_rows as rows_module, mixed_directions_summary as summary


def synthetic_trials(shift: float, subjects=(1, 2, 3, 4)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trials where the mixed directions are inside the data more often than the gradient by ``shift``."""
    rows, real = [], []
    for subject in subjects:
        real.append({"subject": subject, "split_seed": 0, "target_class": "left_hand",
                     "target_neighbour_share": 0.7})
        for trial in range(20):
            for stop in summary.STOPS:
                for direction in rows_module.MIXED_DIRECTIONS:
                    mixed = direction.startswith("mixed")
                    # At the typical stop, the gain changes with the subject, so that its p-value exists.
                    gain = 20 * shift + (subject % 3 if stop == "typical" else 0)
                    inside = trial < 10 + subject % 2 + (gain if mixed else 0)
                    failed = direction == "gradient_rank1" and trial == 19
                    rows.append({
                        "subject": subject, "split_seed": 0, "trial_index": trial,
                        "target_class": "left_hand", "direction": direction, "stop": stop,
                        "success": not failed,
                        "distance": np.nan if failed else (3.0 if mixed else 2.0),
                        "d5_percentile": np.nan if failed else (0.5 if inside else 1.0),
                        "held_out_d5_percentile": np.nan if failed else 0.5,
                        "target_neighbour_share": np.nan if failed else 0.6,
                        "contrast_agrees": np.nan if failed else 1.0, "map_correlation": 0.5,
                        "gradient_cosine": 0.5, "original_d5_percentile": 0.5,
                        "original_held_out_d5_percentile": 1.0, "original_target_neighbour_share": 0.2,
                    })
    return pd.DataFrame(rows), pd.DataFrame(real)


class MixedDirectionsSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tables = {"Lee2019_MI": {"mdm": synthetic_trials(0.3)},
                  "Lee2019_MI-sensorimotor20": {"mdm": synthetic_trials(0.4, subjects=(2, 3, 4, 5))}}
        cls.comparisons = summary.summarise(tables)["mixed_directions_comparisons.csv"]

    def row(self, check, measure, direction, stop="boundary", dataset="Lee2019_MI"):
        table = self.comparisons
        same = (table["check"] == check) & (table["measure"] == measure) & (table["dataset"] == dataset)
        found = table[same & (table["direction"] == direction) & (table["stop"] == stop)]
        self.assertEqual(len(found), 1)
        return found.iloc[0]

    def test_values_leave_the_failed_searches_out(self):
        self.assertAlmostEqual(self.row("value", "inside_share", "gradient_rank1")["mean"], 10.5 / 19)
        self.assertAlmostEqual(self.row("value", "inside_share", "gradient_rank1")["failure_rate"], 0.05)
        self.assertAlmostEqual(self.row("value", "inside_share", "mixed_rank1")["mean"], 16.5 / 20)
        neighbours = self.row("value", "target_neighbour_difference", "mixed_rank3")
        self.assertAlmostEqual(neighbours["mean"], -0.1)
        self.assertAlmostEqual(self.row("value", "held_out_inside_share", "original", stop="")["mean"], 0.0)

    def test_the_difference_uses_the_trials_where_both_searches_succeed(self):
        rank_one = self.row("mixed_minus_gradient", "inside_share", "rank1")
        self.assertAlmostEqual(rank_one["mean"], 6 / 19)
        rank_three = self.row("mixed_minus_gradient", "inside_share", "rank3")
        self.assertAlmostEqual(rank_three["mean"], 0.3)
        self.assertAlmostEqual(self.row("mixed_minus_gradient", "success", "rank1")["mean"], 0.05)
        self.assertAlmostEqual(self.row("mixed_to_gradient", "distance_ratio", "rank1")["mean"], 1.5)

    def test_the_criteria_and_the_roles(self):
        held_out = self.row("value", "held_out_inside_share", "mixed_rank1")
        self.assertEqual((held_out["verdict"], held_out["role"]), ("inside", "confirmation"))
        self.assertEqual(self.row("value", "inside_share", "random_rank1")["verdict"], "descriptive")
        gain = self.row("mixed_minus_gradient", "inside_share", "rank1", stop="typical")
        self.assertEqual(gain["verdict"], "higher")
        self.assertEqual([summary.role(name) for name in summary.DATASETS],
                         ["development", "confirmation", "confirmation", "montage", "montage"])

    def test_the_montages_are_compared_on_the_same_subjects(self):
        dataset = "Lee2019_MI-sensorimotor20"
        self.assertEqual(self.row("montage", "inside_share", "mixed_rank1", dataset=dataset)["subjects"], 3)
        self.assertAlmostEqual(
            self.row("montage", "inside_share", "mixed_rank1", dataset=dataset)["mean"], 0.1)


if __name__ == "__main__":
    unittest.main()
