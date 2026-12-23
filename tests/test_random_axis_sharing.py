"""Synthetic checks of the correction for the random axes that the subjects share."""

import unittest

import numpy as np
import pandas as pd

from scripts.sweeps import random_axis_sharing
from scripts.sweeps.causal_alignment_late_block_summary import paired_test


def synthetic_trials(seed: int, axis_scale: float, subjects=20, axes=15) -> pd.DataFrame:
    """Differences of mean 0, with a subject effect, an effect of the shared axis and noise."""
    rng = np.random.default_rng(seed)
    subject, axis = [index.ravel() for index in np.indices((subjects, axes))]
    subject_effect = 0.1 * rng.standard_normal(subjects)
    axis_effect = axis_scale * rng.standard_normal(axes)
    noise = 0.1 * rng.standard_normal(len(subject))
    return pd.DataFrame({"subject": subject, "axis": axis,
                         "difference": subject_effect[subject] + axis_effect[axis] + noise})


def test_of(trials: pd.DataFrame) -> dict:
    return random_axis_sharing.two_way_test(trials["difference"], trials["subject"], trials["axis"])


class TwoWayTests(unittest.TestCase):
    def test_the_subject_part_is_the_published_standard_error(self):
        trials = synthetic_trials(0, 0.3).sample(frac=0.7, random_state=0)
        means = trials.groupby("subject")["difference"].mean()
        published = paired_test(means, means * 0)
        found = test_of(trials)
        self.assertAlmostEqual(found["difference"], published["difference"])
        self.assertAlmostEqual(found["subject_standard_error"], published["standard_error"])
        self.assertGreater(found["corrected_standard_error"], found["subject_standard_error"])

    def test_the_correction_restores_the_error_rate(self):
        found = [test_of(synthetic_trials(seed, 0.3)) for seed in range(300)]
        subject_only = [abs(row["difference"]) > 2.093 * row["subject_standard_error"] for row in found]
        corrected = [row["corrected_p_value"] < 0.05 for row in found]
        self.assertGreater(np.mean(subject_only), 0.3)
        self.assertLess(np.mean(corrected), 0.1)

    def test_the_holm_family_keeps_the_other_comparisons(self):
        trials = synthetic_trials(1, 0.0).rename(columns={"axis": "trial_index"})
        trials["random_central_energy_share"] = 0.0
        trials["pattern_central_energy_share"] = trials["difference"] + 0.2
        mean = trials["pattern_central_energy_share"].mean()
        common = {"dataset": "data", "model": "mdm", "measure": "central_energy_share",
                  "holm_family": random_axis_sharing.FAMILY, "difference": mean, "p_value_holm": 0.5,
                  "subjects": 20}
        published = pd.DataFrame([{**common, "reference_source": "random", "p_value": 0.5},
                                  {**common, "reference_source": "filter", "p_value": 0.9}])
        table = random_axis_sharing.corrected_table(published, {("data", "mdm"): trials})
        self.assertEqual(list(table["reference_source"]), ["random", "filter"])
        self.assertEqual(table["corrected_p_value"][1], 0.9)
        self.assertEqual(table["corrected_p_value_holm"][1], 0.9)
        self.assertAlmostEqual(table["corrected_p_value_holm"][0], 2 * table["corrected_p_value"][0])


if __name__ == "__main__":
    unittest.main()
