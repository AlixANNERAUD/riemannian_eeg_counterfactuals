"""Synthetic checks of batch 17 (one hand against the feet), without EEG data."""

import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import class_pairs_summary as summary, class_power_differences, datasets
from scripts.sweeps import explanation_check_rows as rows_module, mdm_explanation_checks, prepare_covariances
from scripts.sweeps.explanation_checks_summary import MODELS, PARTS, table_name
from tests.helpers import shifted_subjects

CHANNELS = (*rows_module.LEFT_GROUP, *rows_module.RIGHT_GROUP, *rows_module.MIDLINE_GROUP, "Pz")
SUBJECTS = (1, 2, 3, 4)


def feet_data() -> dict:
    """Two classes of covariances for subjects 1 to 3: right hand and feet."""
    data = shifted_subjects(trials_per_session=15, n_channels=len(CHANNELS))
    data["labels"] = np.where(data["labels"] == "left_hand", "feet", "right_hand")
    data["channel_names"] = np.asarray(CHANNELS)
    data["dataset"] = np.asarray("BNCI2014_001-right-hand-feet")
    return data


class ContrastTests(unittest.TestCase):
    def test_the_pair_does_not_depend_on_the_order_of_the_classes(self):
        self.assertEqual(rows_module.contrast_pair(["right_hand", "feet"]), ("feet", "right_hand"))
        self.assertEqual(rows_module.contrast_pair(["right_hand", "left_hand"]), ("left_hand", "right_hand"))
        with self.assertRaises(ValueError):
            rows_module.contrast_pair(["feet", "tongue"])

    def test_the_expected_change_from_the_hand_to_the_feet(self):
        names = list(CHANNELS)
        for hand, side in (("right_hand", "C3"), ("left_hand", "C4")):
            pair = ("feet", hand)
            changed = np.eye(len(names))
            changed[names.index(side), names.index(side)] = 2.0
            changed[names.index("Cz"), names.index("Cz")] = 0.5
            difference = 10 * np.log10(np.diag(changed))
            for target, agrees in (("feet", 1.0), (hand, 0.0)):
                columns = rows_module.contrast_columns(np.eye(len(names)), changed, target, difference,
                                                       names, pair)
                self.assertAlmostEqual(columns["contrast"], 20 * np.log10(2))
                self.assertEqual(columns["contrast_agrees"], agrees)
                self.assertEqual(columns["group_contrast_agrees"], agrees)
                self.assertAlmostEqual(columns["map_correlation"], 2 * agrees - 1)

    def test_a_task_with_the_feet(self):
        rows = mdm_explanation_checks.compute(feet_data(), subject=1, split_seed=0)
        trials = pd.DataFrame([row for row in rows if row["row_kind"] == "counterfactual"])
        self.assertTrue(trials["status"].eq("ok").all())
        self.assertEqual(set(trials["target_class"]), {"feet", "right_hand"})
        expected = trials["contrast"] * np.where(trials["target_class"] == "feet", 1, -1)
        np.testing.assert_allclose(trials["expected_contrast"], expected)
        self.assertIn("lateral_difference_c3_cz", rows[-1])


class PreparationTests(unittest.TestCase):
    def test_the_events_of_the_datasets(self):
        for name, settings in datasets.DATASETS.items():
            expected = datasets.HANDS
            if name.endswith("-feet"):
                hand = name.removeprefix("BNCI2014_001-").removesuffix("-feet")
                expected = (hand.replace("-", "_"), "feet")
            self.assertEqual(settings.events, expected)

    def test_the_preparation_asks_for_the_events_of_the_dataset(self):
        signals = 1e-5 * np.random.default_rng(0).standard_normal((2, 3, 100))
        events = np.column_stack([np.arange(2), np.zeros(2, int), np.ones(2, int)])
        epochs = types.SimpleNamespace(get_data=lambda: signals, ch_names=["C3", "Cz", "C4"], events=events)
        metadata = pd.DataFrame({"session": ["0train"] * 2, "run": ["0"] * 2})
        loaded = (epochs, np.array(["feet", "left_hand"]), metadata)
        with patch("utilities.preprocessing.load_motor_imagery_epochs", return_value=loaded) as load:
            prepare_covariances.subject_arrays(None, 1, events=("left_hand", "feet"))
            self.assertEqual(load.call_args.kwargs["events"], ["left_hand", "feet"])
            prepare_covariances.subject_arrays(None, 1)
            self.assertEqual(load.call_args.kwargs["events"], ["left_hand", "right_hand"])


def map_table(peaks: dict) -> pd.DataFrame:
    """Maps with an energy of 0.5 on one electrode of each subject, and a flat random map."""
    rows = []
    for subject, electrode in peaks.items():
        for component in (*summary.COMPONENTS, "random"):
            for map_name in summary.MAPS:
                energies = dict.fromkeys(CHANNELS, 1 / len(CHANNELS))
                if component != "random":
                    energies = dict.fromkeys(CHANNELS, 0.5 / (len(CHANNELS) - 1))
                    energies[electrode] = 0.5
                named = {f"energy_{name}": value for name, value in energies.items()}
                rows.append({"subject": subject, "split_seed": 0, "component": component, "map": map_name,
                             "trials": 10, **named})
    return pd.DataFrame(rows)


def trial_table() -> pd.DataFrame:
    """The directions agree with the expected contrast in all the trials, the control in a part of them."""
    rows = []
    for subject in SUBJECTS:
        for trial in range(10):
            for stop in summary.STOPS:
                for direction in (*summary.PRIMARY_DIRECTIONS, rows_module.CONTROL):
                    control = direction == rows_module.CONTROL
                    agrees = float(trial < 4 + subject % 2) if control else 1.0
                    failed = direction == "gradient_rank1" and trial == 0
                    rows.append({"subject": subject, "split_seed": 0, "trial_index": trial, "stop": stop,
                                 "direction": direction, "success": not failed, "contrast_agrees": agrees,
                                 "group_contrast_agrees": agrees, "map_correlation": agrees})
    return pd.DataFrame(rows)


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The subjects 1 to 3 follow the anatomy, and the map of subject 4 stays on Pz.
        peaks = {summary.HANDS: "C3", summary.RIGHT_FEET: "C3", summary.LEFT_FEET: "C4"}
        tables = {}
        for model in MODELS:
            for pair, electrode in peaks.items():
                maps = map_table({1: electrode, 2: electrode, 3: electrode, 4: "Pz"})
                if pair == summary.LEFT_FEET:
                    maps = map_table({1: electrode, 2: "Cz", 3: electrode, 4: "Pz"})
                tables[table_name(pair, model, PARTS["map"])] = maps
                tables[table_name(pair, model, PARTS["split"])] = pd.DataFrame(
                    {"subject": SUBJECTS, "test_accuracy": 0.8})
                tables[table_name(pair, model, PARTS["counterfactual"])] = trial_table()
        data = feet_data()
        rows = []
        for pair in class_power_differences.PAIR_DATASETS:
            first, second = {"BNCI2014_001": ("left_hand", "right_hand"),
                             summary.RIGHT_FEET: ("feet", "right_hand"),
                             summary.LEFT_FEET: ("feet", "left_hand")}[pair]
            labels = np.where(data["labels"] == "feet", first, second)
            pair_data = {**data, "labels": labels, "dataset": np.asarray(pair)}
            settings = types.SimpleNamespace(subjects=(1, 2, 3))
            with patch.object(class_power_differences.datasets, "settings", return_value=settings):
                rows.extend(class_power_differences.dataset_rows(pair_data, pair))
        cls.differences = pd.DataFrame(rows)
        tables[class_power_differences.TABLE] = cls.differences
        cls.comparisons = summary.summarise(tables)["class_pairs_comparisons.csv"]

    def row(self, **labels):
        table = self.comparisons
        for column, value in labels.items():
            table = table[table[column] == value]
        self.assertEqual(len(table), 1)
        return table.iloc[0]

    def test_the_energy_follows_the_hand(self):
        rest = 0.5 / (len(CHANNELS) - 1)
        step = 0.5 - rest
        row = self.row(dataset=summary.ALL_PAIRS, model="mdm", measure="follows_the_hand_weighted",
                       direction="pattern")
        self.assertAlmostEqual(row["mean"], (2 * step + step + 2 * step + 0) / 4)
        self.assertEqual(row["holm_family"], "place")
        middle = self.row(dataset=summary.ALL_PAIRS, model="mdm", measure="midline_gain_weighted",
                          direction="pattern")
        self.assertAlmostEqual(middle["mean"], step / 2 / 4)

    def test_each_model_has_the_families_of_the_protocol(self):
        with_criterion = self.comparisons[self.comparisons["holm_family"] != ""]
        counts = with_criterion.groupby(["model", "holm_family"]).size()
        expected = {(model, family): 4 for model in MODELS
                    for family in ("place", "contrast_agrees", "map_correlation")}
        self.assertEqual(counts.to_dict(), expected)
        self.assertEqual(set(with_criterion["dataset"]), {summary.ALL_PAIRS})

    def test_the_contrast_is_paired_with_the_control(self):
        row = self.row(dataset=summary.ALL_PAIRS, model="spdnet", measure="contrast_agrees",
                       direction="gradient_rank3", stop="boundary")
        self.assertAlmostEqual(row["mean"], 1 - 0.45)
        self.assertEqual(row["verdict"], "above_control")
        # Without trial 0, where the search of the direction fails: the control agrees in 3 or 4 of 9 trials.
        row = self.row(dataset=summary.ALL_PAIRS, model="spdnet", measure="contrast_agrees",
                       direction="gradient_rank1", stop="boundary")
        self.assertAlmostEqual(row["mean"], 1 - 3.5 / 9)

    def test_the_difference_of_the_trials(self):
        data = feet_data()
        of_subject = data["subjects"] == 2
        power = 10 * np.log10(data["covariances"][of_subject][:, 0, 0])
        feet = data["labels"][of_subject] == "feet"
        table = self.differences
        same = (table["dataset"] == summary.RIGHT_FEET) & (table["subject"] == 2)
        same &= table["electrode"] == "C3"
        self.assertAlmostEqual(table[same]["difference_db"].item(), power[feet].mean() - power[~feet].mean())
        self.assertEqual(table[same]["first_class"].item(), "feet")


if __name__ == "__main__":
    unittest.main()
