"""Synthetic checks of batch 18 (simulated sources in real trials), without EEG data."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import simulated_source_checks as checks, simulated_sources as sources
from scripts.sweeps import simulated_sources_summary as summary
from tests.helpers import random_spd, requires_torch
from utilities.covariances import compute_covariances

CHANNELS = ("Fz", "C3", "C1", "Cz", "C2", "C4", "Pz", "POz")
RATE = 250.0


def simulated_data(trials_per_group=10) -> dict:
    """Joint covariances of random trials of subjects 1 and 2, with one pattern per site."""
    rng = np.random.default_rng(0)
    blocks = {"joint_covariances": [], "labels": [], "subjects": [], "sessions": []}
    for subject in (1, 2):
        for session in ("0train", "1test"):
            for label in ("left_hand", "right_hand"):
                for _ in range(trials_per_group):
                    blocks["joint_covariances"].append(random_spd(rng, len(CHANNELS) + 1))
                    blocks["labels"].append(label)
                    blocks["subjects"].append(subject)
                    blocks["sessions"].append(session)
    data = {name: np.asarray(values) for name, values in blocks.items()}
    patterns = np.full((len(sources.SITES), len(CHANNELS)), 0.1)
    for row, site in enumerate(sources.SITES):
        patterns[row, CHANNELS.index(site)] = 1.0
    return {**data, "patterns": patterns, "sites": np.asarray(sources.SITES),
            "channel_names": np.asarray(CHANNELS)}


class SourceTests(unittest.TestCase):
    def test_the_oscillation_has_unit_variance_inside_its_band(self):
        signals = sources.oscillations(200, 1001, RATE, seed=0)
        self.assertAlmostEqual(signals.var(axis=1).mean(), 1, delta=0.05)
        power = (np.abs(np.fft.rfft(signals, axis=1)) ** 2).mean(axis=0)
        frequencies = np.fft.rfftfreq(1001, 1 / RATE)
        low, high = sources.OSCILLATION_BAND
        inside = (frequencies >= low - 1) & (frequencies <= high + 1)
        self.assertGreater(power[inside].sum() / power.sum(), 0.95)

    def test_each_pattern_has_its_maximum_at_its_site(self):
        patterns = sources.source_patterns(CHANNELS)
        for site, pattern in zip(sources.SITES, patterns):
            self.assertEqual(CHANNELS[int(np.argmax(np.abs(pattern)))], site)
            self.assertAlmostEqual(pattern.max(), 1)

    def test_the_patterns_are_relative_to_the_left_mastoid(self):
        """The potentials relative to M2, minus the potential of M1, are the potentials relative to M1."""
        left = sources.source_patterns([*CHANNELS, "M2"])[:, :-1]
        with patch.object(sources, "REFERENCE_ELECTRODE", "M2"):
            right = sources.source_patterns([*CHANNELS, "M1"])
        moved = right[:, :-1] - right[:, -1:]
        moved = moved / moved.max(axis=1, keepdims=True)
        np.testing.assert_allclose(left, moved, atol=1e-6)
        self.assertGreater(np.abs(left - right[:, :-1]).max(), 0.001)

    def test_the_covariances_are_those_of_the_signals_with_the_source(self):
        rng = np.random.default_rng(1)
        signals = 1e-5 * rng.standard_normal((3, len(CHANNELS), 400))
        pattern, gains = rng.standard_normal(len(CHANNELS)), np.array([2.5, 1.0, 0.0])
        joint = sources.joint_covariances(signals, RATE, subject=4)
        oscillation = sources.oscillations(3, 400, RATE, [sources.SIGNAL_SEED, 4])
        with_source = signals + 1e-6 * gains[:, None, None] * pattern[None, :, None] * oscillation[:, None, :]
        expected = compute_covariances(with_source)
        np.testing.assert_allclose(sources.add_source(joint, pattern, gains), expected, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(joint[:, :-1, :-1], compute_covariances(signals), rtol=1e-12)

    def test_the_level_is_the_largest_increase_of_the_mean_power(self):
        data = simulated_data()
        covariances = data["joint_covariances"][:, :-1, :-1]
        pattern = data["patterns"][0]
        gain = sources.source_gain(covariances, pattern, level_db=2.0)
        power = np.diagonal(covariances, axis1=1, axis2=2).mean(axis=0)
        increase = 10 * np.log10(1 + gain ** 2 * pattern ** 2 / power)
        self.assertAlmostEqual(increase.max(), 2.0)
        self.assertEqual(sources.source_gain(covariances, pattern, level_db=0.0), 0.0)

    def test_the_classes_do_not_depend_on_the_hand(self):
        data = simulated_data()
        chosen = data["subjects"] == 1
        labels, sessions = data["labels"][chosen], data["sessions"][chosen]
        simulated = sources.source_labels(labels, sessions, seed=3)
        counts = pd.Series(simulated).groupby([labels, sessions]).value_counts()
        self.assertEqual(set(counts), {5})
        self.assertFalse(np.array_equal(simulated, sources.source_labels(labels, sessions, seed=4)))

    def test_the_counterpart_is_the_same_trial_with_the_power_of_the_other_class(self):
        data = simulated_data()
        data["joint_covariances"][:, -1, :-1] = data["joint_covariances"][:, :-1, -1] = 0
        chosen = data["subjects"] == 1
        original = data["joint_covariances"][chosen][:, :-1, :-1]
        subject = sources.simulated_subject(data, 1, "C4", 3.0, draw=0)
        electrode = CHANNELS.index("C4")
        source = (subject["covariances"] - original)[:, electrode, electrode]
        counterpart = (subject["counterparts"] - original)[:, electrode, electrode]
        ratio = 10 * np.log10(source / counterpart)
        expected = np.where(subject["labels"] == "strong_source", 3.0, -3.0)
        np.testing.assert_allclose(ratio, expected)
        same = sources.simulated_subject(data, 1, "C4", 0.0, draw=0)
        np.testing.assert_allclose(same["covariances"], same["counterparts"])

    def test_the_power_of_the_source_has_the_spread_of_the_protocol(self):
        data = simulated_data(trials_per_group=200)
        data["joint_covariances"][:] = np.eye(len(CHANNELS) + 1)
        subject = sources.simulated_subject(data, 1, "C3", 0.0, draw=0)
        electrode = CHANNELS.index("C3")
        power = 10 * np.log10(subject["covariances"][:, electrode, electrode] - 1)
        self.assertAlmostEqual(power.std(), sources.SPREAD_DB, delta=0.15)
        self.assertAlmostEqual(power.mean(), 20 * np.log10(subject["gain"]), delta=0.2)


class CheckTests(unittest.TestCase):
    def test_the_pattern_of_the_true_axis_identifies_the_source(self):
        data = simulated_data()
        rng = np.random.default_rng(5)
        C = random_spd(rng, len(CHANNELS))
        from pyriemann.geometry.base import invsqrtm

        site_index = 3
        axis = invsqrtm(C) @ data["patterns"][site_index]
        gradient = -np.outer(axis, axis)
        random_axis = rng.standard_normal(len(C))
        for target, agrees in (("weak_source", 1.0), ("strong_source", 0.0)):
            values = checks.map_values(C, gradient, random_axis, data["patterns"], site_index, target)
            pattern = values["1", "pattern"]
            self.assertAlmostEqual(pattern["similarity"], 1)
            self.assertEqual(pattern["identified"], 1.0)
            self.assertEqual(pattern["sign_agrees"], agrees)
            self.assertAlmostEqual(pattern["component_share"], 1)
            self.assertTrue(np.isnan(values["random", "pattern"]["sign_agrees"]))

    def test_the_direction_to_the_counterpart_has_a_cosine_of_one(self):
        from utilities.counterfactuals import whitened_log

        rng = np.random.default_rng(6)
        C, truth = random_spd(rng, 4), random_spd(rng, 4)
        direction = whitened_log(C, truth)
        distance = np.linalg.norm(direction)
        axis = np.eye(4)[0]
        directions = {name: direction for name in ("gradient_rank1", "gradient")}
        directions["random_rank1"] = np.outer(axis, axis)

        def margins(matrices):
            """The margin becomes positive at the middle of the geodesic to the counterpart."""
            return np.array([np.linalg.norm(whitened_log(C, matrix)) - distance / 2 for matrix in matrices])

        values = checks.counterfactual_values(C, truth, directions, margins, distance, np.nan)
        found = values["gradient", "boundary"]
        self.assertAlmostEqual(found["truth_cosine"], 1)
        self.assertAlmostEqual(found["remaining_distance"], 0.5, places=4)
        self.assertEqual(values["gradient", "typical"]["success_rate"], 0.0)
        unknown = checks.counterfactual_values(C, C, directions, margins, distance, np.nan)
        self.assertTrue(np.isnan(unknown["gradient", "boundary"]["truth_cosine"]))

    def test_a_task_with_a_strong_source(self):
        data = simulated_data(trials_per_group=15)
        with patch.object(checks, "CONTRASTS_DB", (0.0, 20.0)):
            rows = pd.DataFrame(checks.compute(data, model="mdm", site="C3", subject=1, split_seed=0))
        split = rows[rows["row_kind"] == "split"].set_index("contrast_db")
        self.assertGreater(split.loc[20.0, "test_accuracy"], 0.9)
        self.assertEqual(split.loc[20.0, "trials_identify"], 1.0)
        self.assertEqual(split.loc[0.0, "gain"], split.loc[20.0, "gain"])
        maps = rows[(rows["row_kind"] == "map") & (rows["contrast_db"] == 20.0) & (rows["map"] == "pattern")]
        maps = maps.set_index("component")
        self.assertGreater(maps.loc["1", "identified"], maps.loc["random", "identified"])
        energies = maps.filter(like="energy_").sum(axis=1)
        np.testing.assert_allclose(energies, 1)
        searches = rows[rows["row_kind"] == "counterfactual"]
        self.assertTrue(searches.loc[searches["contrast_db"] == 0.0, "truth_cosine"].isna().all())
        strong = searches[(searches["contrast_db"] == 20.0) & (searches["stop"] == "boundary")]
        cosines = strong.groupby("direction")["truth_cosine"].mean()
        self.assertGreater(cosines["gradient_rank1"], cosines["random_rank1"] + 0.5)

    @requires_torch
    def test_the_two_models_have_the_same_rows(self):
        data = simulated_data(trials_per_group=15)
        with patch.object(checks, "CONTRASTS_DB", (20.0,)):
            tables = [pd.DataFrame(checks.compute(data, model=model, site="C3", subject=1, split_seed=0))
                      for model in ("mdm", "spdnet")]
        keys = ["row_kind", "target_class", "direction", "stop", "component", "map"]
        for table in tables:
            pattern = table[(table["component"] == "1") & (table["map"] == "pattern")].iloc[0]
            self.assertGreater(pattern["identified"], 0.9)
            self.assertGreater(pattern["sign_agrees"], 0.9)
        pd.testing.assert_frame_equal(tables[0][keys], tables[1][keys])


def result_rows() -> pd.DataFrame:
    """Rows of the job for 4 subjects: component 1 identifies the source better than the control.

    The first site and the first target class have other values than the others.
    """
    rows = []
    for model in checks.MODELS:
        for site in sources.SITES:
            for subject in range(1, 5):
                for draw in (0, 1):
                    task = {"model": model, "site": site, "subject": subject, "split_seed": draw}
                    noise = 0.01 * subject + 0.02 * draw
                    for contrast in (0.0, summary.PRIMARY_CONTRAST):
                        common_columns = {**task, "contrast_db": contrast}
                        rows.append({**common_columns, "row_kind": "split", "test_accuracy": 0.7,
                                     "trials_identify": 1.0})
                        for component in ("1", "2", "3", "random"):
                            for map_name in ("pattern", "filter"):
                                high = component == "1" and map_name == "pattern"
                                identified = 0.2
                                if high:
                                    identified = 0.7 + noise + 0.1 * (site == "C3") if contrast else 0.3
                                rows.append({**common_columns, "row_kind": "map", "component": component,
                                             "map": map_name, "identified": identified,
                                             "similarity": 0.5, "sign_agrees": 1.0, "component_share": 0.5})
                        for target in sources.CLASSES:
                            for stop in ("boundary", "typical"):
                                for direction in summary.DIRECTIONS:
                                    cosine = np.nan
                                    if contrast > 0:
                                        cosine = 0.1
                                        if direction == "gradient_rank1":
                                            cosine = 0.6 + noise + 0.1 * (target == sources.CLASSES[0])
                                    rows.append({**common_columns, "row_kind": "counterfactual",
                                                 "target_class": target, "direction": direction, "stop": stop,
                                                 "truth_cosine": cosine, "remaining_distance": cosine,
                                                 "power_correlation": cosine, "success_rate": 1.0,
                                                 "true_rank_one_share": cosine})
    return pd.DataFrame(rows)


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = summary.merge_simulated_sources({summary.JOB: result_rows()})

    def test_each_model_has_the_families_of_the_protocol(self):
        verdicts = self.tables["simulated_sources_verdicts.csv"]
        counts = verdicts.groupby(["model", "holm_family"]).size().to_dict()
        expected = {(model, family): count for model in checks.MODELS
                    for family, count in (("place", 4), ("counterfactual", 3))}
        self.assertEqual(counts, expected)
        self.assertEqual(set(verdicts["site"]), {summary.ALL_SITES})
        self.assertEqual(set(verdicts["contrast_db"]), {summary.PRIMARY_CONTRAST})

    def test_the_values_and_the_verdicts(self):
        verdicts = self.tables["simulated_sources_verdicts.csv"]
        verdicts = verdicts[verdicts["model"] == "mdm"].set_index(["measure", "direction"])
        pattern = verdicts.loc[("identified_minus_control", "pattern")]
        self.assertAlmostEqual(pattern["mean"], 0.5 + 0.025 + 0.01 + 0.1 / 5)
        self.assertEqual(pattern["verdict"], "above_control")
        self.assertEqual(verdicts.loc[("identified_pattern_minus_filter", "pattern"), "verdict"], "higher")
        self.assertEqual(verdicts.loc[("identified_minus_control", "filter"), "verdict"], "not_shown")
        no_contrast = verdicts.loc[("identified_minus_no_contrast", "pattern")]
        self.assertAlmostEqual(no_contrast["mean"], pattern["mean"] - 0.1)
        self.assertEqual(no_contrast["verdict"], "higher")
        cosine = verdicts.loc[("truth_cosine_minus_reference", "gradient_rank1")]
        self.assertAlmostEqual(cosine["mean"], 0.5 + 0.025 + 0.01 + 0.1 / 2)

    def test_no_result_gives_no_table(self):
        self.assertEqual(summary.merge_simulated_sources({summary.JOB: None}), {})


if __name__ == "__main__":
    unittest.main()
