"""Synthetic checks of batch 15 (explanation checks and electrode removal), without EEG data."""

import contextlib
import functools
import io
import json
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import common, datasets, explanation_check_rows as rows_module, mdm_electrode_removal
from scripts.sweeps import explanation_checks_summary as summary, mdm_explanation_checks, merge_results
from scripts.sweeps import prepare_covariances, spdnet_explanation_checks, tasks
from scripts.sweeps.electrode_map_rows import airm_distance, without_electrode
from tests.helpers import requires_torch, scratch_directory, shifted_subjects

# The group electrodes of both sides and the four posterior electrodes.
CHANNELS = ("C3", "FC3", "C5", "C1", "CP3", "C4", "FC4", "C2", "C6", "CP4", "P1", "Pz", "P2", "POz")


def synthetic_data(n_channels=len(CHANNELS), trials_per_session=15) -> dict:
    """Two classes of covariances for subjects 1 to 3, with named electrodes."""
    data = shifted_subjects(trials_per_session=trials_per_session, n_channels=n_channels)
    data["channel_names"] = np.asarray(CHANNELS[:n_channels])
    return data


@functools.cache
def mdm_task_rows(subject: int) -> list[dict]:
    """Rows of one MDM task on all the channels; the tests share them."""
    return mdm_explanation_checks.compute(synthetic_data(), subject=subject, split_seed=0)


def fake_epochs(samples=1001, sampling_rate=250.0):
    """Stand-in for MNE epochs: 4 trials and 3 channels of noise, in volts."""
    signals = 1e-5 * np.random.default_rng(0).standard_normal((4, 3, samples))
    events = np.column_stack([np.arange(4), np.zeros(4, int), np.ones(4, int)])
    return types.SimpleNamespace(get_data=lambda: signals, ch_names=["C3", "Cz", "C4"], events=events,
                                 info={"sfreq": sampling_rate})


class WindowTests(unittest.TestCase):
    def test_the_two_windows_have_equal_counts_and_no_shared_sample(self):
        positions = np.arange(1001)[None, None, :]
        early = prepare_covariances.crop_window(positions, 250.0, (0.0, 2.0))
        late = prepare_covariances.crop_window(positions, 250.0, (2.0, 4.0))
        self.assertEqual(early.shape[-1], 500)
        self.assertEqual(late.shape[-1], 500)
        self.assertEqual((early.min(), early.max(), late.min(), late.max()), (0, 499, 500, 999))
        with self.assertRaises(ValueError):
            prepare_covariances.crop_window(positions, 250.0, (2.0, 5.0))

    def test_the_default_keeps_the_whole_epoch(self):
        epochs = fake_epochs()
        loaded = (epochs, np.array(["left_hand", "right_hand"] * 2), pd.DataFrame(
            {"session": ["0train"] * 4, "run": ["0"] * 4}))
        with patch("utilities.preprocessing.load_motor_imagery_epochs", return_value=loaded):
            whole, _ = prepare_covariances.subject_arrays(None, 1)
            early, _ = prepare_covariances.subject_arrays(None, 1, window=(0.0, 2.0))
        signals = epochs.get_data() * 1e6
        for arrays, part in ((whole, signals), (early, signals[..., :500])):
            centred = part[0] - part[0].mean(axis=1, keepdims=True)
            np.testing.assert_allclose(arrays["covariances"][0], centred @ centred.T / part.shape[-1])

    def test_window_datasets_use_the_source_of_bnci(self):
        for name, window in (("early", (0.0, 2.0)), ("late", (2.0, 4.0))):
            settings = datasets.settings(f"BNCI2014_001-{name}-window")
            self.assertEqual(settings.window, window)
            self.assertEqual(settings.moabb_name, "BNCI2014_001")
            self.assertEqual(settings.subjects, datasets.settings("BNCI2014_001").subjects)
        for name, settings in datasets.DATASETS.items():
            if not name.endswith("-window"):
                self.assertEqual(settings.window, ())


class MeasureTests(unittest.TestCase):
    def test_d5_and_percentile_against_a_direct_computation(self):
        data = synthetic_data(n_channels=4, trials_per_session=12)
        X, y = data["covariances"][:24], data["labels"][:24]
        Z, X_train, y_train = X[0], X[1:], y[1:]
        d5, share = rows_module.neighbourhood(Z, X_train, y_train, "left_hand")
        distances = [airm_distance(Z, other) for other in X_train]
        of_target = sorted(value for value, label in zip(distances, y_train) if label == "left_hand")
        self.assertAlmostEqual(d5, sum(of_target[:5]) / 5)
        nearest = sorted(zip(distances, y_train))[:10]
        self.assertAlmostEqual(share, sum(label == "left_hand" for _, label in nearest) / 10)
        self.assertEqual(rows_module.percentile(2.0, [1.0, 2.0, 3.0, 4.0]), 0.5)

    def test_typical_margin_uses_the_correct_trials_of_the_target(self):
        def margins(matrices):
            return matrices[:, 0, 0]

        X = np.array([1.0, 5.0, 2.0, 9.0, 4.0])[:, None, None]
        y = np.array(["b", "b", "b", "a", "b"])
        predictions = np.array(["b", "a", "b", "a", "b"])
        self.assertEqual(rows_module.typical_margin(margins, X, y, predictions, "b"), 2.0)
        self.assertTrue(np.isnan(rows_module.typical_margin(margins, X, y, y[::-1], "c")))

    def test_contrast_sign_for_both_targets(self):
        names = list(CHANNELS)
        more_left = np.eye(len(names))
        more_left[names.index("C3"), names.index("C3")] = 2.0
        lateral = np.zeros(len(names))
        lateral[names.index("C3")] = 1.0
        for target, agrees in (("left_hand", 1.0), ("right_hand", 0.0)):
            columns = rows_module.contrast_columns(np.eye(len(names)), more_left, target, lateral, names)
            self.assertAlmostEqual(columns["contrast"], 10 * np.log10(2))
            self.assertAlmostEqual(columns["group_contrast"], 10 * np.log10(2) / 5)
            self.assertEqual(columns["contrast_agrees"], agrees)
            self.assertEqual(columns["group_contrast_agrees"], agrees)
            self.assertAlmostEqual(columns["map_correlation"], 1.0 if agrees else -1.0)
        absent = rows_module.contrast_columns(np.eye(2), np.diag([2.0, 3.0]), "left_hand",
                                              np.arange(2.0), ["Fz", "Cz"])
        self.assertTrue(np.isnan(absent["contrast_agrees"]))


class TaskRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = mdm_task_rows(1)
        cls.by_kind = {kind: pd.DataFrame([row for row in cls.rows if row["row_kind"] == kind])
                       for kind in ("real", "counterfactual", "map", "split")}

    def test_one_row_per_trial_direction_and_stop(self):
        trials = self.by_kind["counterfactual"]
        self.assertTrue(trials["status"].eq("ok").all())
        sizes = trials.groupby("trial_index").size()
        self.assertEqual(set(sizes), {len(rows_module.DIRECTIONS) * len(rows_module.STOP_BUDGETS)})
        self.assertEqual(len(self.by_kind["real"]), 6)
        found = trials[trials["success"].astype(bool) & (trials["direction"] != rows_module.CONTROL)]
        self.assertTrue((found["margin"] > found["minimum_margin"]).all())
        self.assertTrue(set(trials["stop"]) == {"boundary", "typical"} and len(found))

    def test_the_control_has_the_distance_of_gradient_rank1(self):
        trials = self.by_kind["counterfactual"].set_index(["direction", "stop", "trial_index"])
        rank_one, control = trials.loc["gradient_rank1"], trials.loc["random_rank1"]
        self.assertEqual(list(rank_one["success"]), list(control["success"]))
        np.testing.assert_array_equal(rank_one["distance"].to_numpy(), control["distance"].to_numpy())

    def test_the_control_axis_changes_with_the_subject_and_the_trial(self):
        axis = rows_module.control_axis(1, 7, 4)
        np.testing.assert_array_equal(axis, rows_module.control_axis(1, 7, 4))
        self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0)
        for subject, trial in ((2, 7), (1, 8), (7, 1)):
            other = rows_module.control_axis(subject, trial, 4)
            self.assertLess(abs(float(axis @ other)), 0.999)

    def test_the_control_increases_the_margin_to_first_order(self):
        C, centre = synthetic_data(n_channels=4)["covariances"][:2]
        gradient = np.diag([3.0, -2.0, 1.0, 0.5])
        axis = rows_module.control_axis(1, 7, 4)
        directions = rows_module.trial_directions(C, gradient, centre, axis)
        control = directions[rows_module.CONTROL]
        self.assertGreater(float(np.sum(control * gradient)), 0)
        np.testing.assert_allclose(np.abs(control), np.abs(np.outer(axis, axis)))
        np.testing.assert_allclose(directions["gradient_rank1"], np.diag([3.0, 0.0, 0.0, 0.0]), atol=1e-12)
        np.testing.assert_allclose(directions["gradient_rank3"], np.diag([3.0, -2.0, 1.0, 0.0]), atol=1e-12)

    def test_the_mixed_direction_adds_the_unit_gradient_and_the_unit_geodesic(self):
        C, centre = np.eye(4), np.diag(np.exp([0.0, 0.0, 2.0, 0.0]))
        gradient = np.diag([3.0, 0.0, 0.0, -4.0])
        directions = rows_module.mixed_directions(C, gradient, centre, rows_module.control_axis(1, 7, 4))
        self.assertEqual(tuple(directions), rows_module.MIXED_DIRECTIONS)
        np.testing.assert_allclose(directions["mixed"], np.diag([0.6, 0.0, 1.0, -0.8]), atol=1e-12)
        np.testing.assert_allclose(directions["mixed_rank1"], np.diag([0.0, 0.0, 1.0, 0.0]), atol=1e-12)

    def test_the_mixed_task_repeats_the_gradient_rows_and_adds_the_held_out_columns(self):
        mixed = pd.DataFrame(mdm_explanation_checks.compute(synthetic_data(), subject=1, split_seed=0,
                                                            mixed=True))
        trials = mixed[mixed["row_kind"] == "counterfactual"]
        self.assertTrue(trials["status"].eq("ok").all())
        self.assertEqual(set(trials["direction"]), set(rows_module.MIXED_DIRECTIONS))
        keys = ["direction", "stop", "trial_index"]
        earlier = self.by_kind["counterfactual"]
        for direction in ("gradient_rank1", "gradient_rank3", "random_rank1"):
            old = earlier[earlier["direction"] == direction].set_index(keys)
            new = trials[trials["direction"] == direction].set_index(keys)
            pd.testing.assert_frame_equal(new[old.columns], old, check_dtype=False, check_index_type=False)
        found = trials[trials["success"].astype(bool)]
        self.assertTrue(found["held_out_d5_percentile"].between(0, 1).all())
        rank_one = trials[trials["direction"] == "gradient_rank1"]
        self.assertTrue((rank_one["gradient_cosine"] > 0).all())
        self.assertNotIn("held_out_d5_percentile", earlier)

    def test_the_held_out_distance_leaves_the_trial_out(self):
        data = synthetic_data(n_channels=4, trials_per_session=12)
        X, y = data["covariances"][:24], data["labels"][:24]
        own = int(np.flatnonzero(y == "left_hand")[0])
        distances = sorted(airm_distance(X[own], X[index]) for index in np.flatnonzero(y == "left_hand")
                           if index != own)
        expected = sum(distances[:5]) / 5
        self.assertAlmostEqual(rows_module.held_out_d5(X[own], X, y, "left_hand", own), expected)

    def test_a_ray_that_leaves_double_precision_is_a_failed_search(self):
        # The first direction crosses the level near C. The second one never crosses it, and the end of its
        # ray is not positive definite in double precision.
        C = np.diag([1.0, 2.0, 3.0])
        coupling = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        directions = {"gradient_rank1": np.diag([1.0, 0.0, 0.0]), "reference": coupling}

        def margins(matrices):
            return np.log(np.asarray(matrices)[:, 0, 0]) - 1

        searches = rows_module.search_directions(C, directions, margins, budget=40.0, level=1.0)
        found = {(name, stop): result for name, stop, _, result in searches}
        for stop in rows_module.STOP_BUDGETS:
            self.assertTrue(found["gradient_rank1", stop]["success"])
            self.assertFalse(found["reference", stop]["success"])
        self.assertAlmostEqual(found["gradient_rank1", "typical"]["distance"], 2.0, places=5)
        self.assertNotIn("error", found["gradient_rank1", "typical"])
        self.assertEqual(found["reference", "typical"]["error"], rows_module.NUMERICAL_LIMIT)

    def test_the_grid_stops_before_the_numerical_limit(self):
        # The condition number of X(r) along S is exp(sqrt(2) r): the limit is at r = 21.17.
        S = np.array([[0.0, 1.0], [1.0, 0.0]])
        limit = np.log(rows_module.MAXIMUM_CONDITION) / np.sqrt(2)
        for grid in (np.arange(1.0, 80.0), np.array([1.0, limit - 0.1]), np.array([limit + 0.1, 90.0])):
            expected = np.sum(grid < limit)
            self.assertEqual(rows_module.reachable_count(np.eye(2), S, grid), expected)

    def test_the_control_fails_after_the_numerical_limit(self):
        S = np.array([[0.0, 1.0], [1.0, 0.0]])

        def margins(matrices):
            return np.zeros(len(matrices))

        self.assertTrue(rows_module.control_step(np.eye(2), S, margins, 20.0)["success"])
        self.assertFalse(rows_module.control_step(np.eye(2), S, margins, 22.0)["success"])

    def test_the_energies_sum_to_one(self):
        maps = self.by_kind["map"]
        self.assertEqual(len(maps), 10)
        energies = maps[[f"energy_{name}" for name in CHANNELS]]
        np.testing.assert_allclose(energies.sum(axis=1), 1.0)

    @requires_torch
    def test_the_spdnet_task_writes_the_same_kinds_of_rows(self):
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with patch.object(common, "EPOCHS", 2):
            rows = spdnet_explanation_checks.compute(synthetic_data(n_channels=4), subject=1, split_seed=0,
                                                     network_seed=0)
        self.assertEqual({row["row_kind"] for row in rows} - {"counterfactual", "map"}, {"real", "split"})
        self.assertFalse([row for row in rows if row.get("status") == "error"])
        self.assertIn("spdnet_accuracy", rows[-1])

    def test_electrode_removal_against_a_direct_computation(self):
        from pyriemann.classification import MDM
        from utilities.preprocessing import split_stratified

        data = synthetic_data(n_channels=4, trials_per_session=20)
        rows = mdm_electrode_removal.compute(data, subject=2, split_seed=3)
        X, y = common.subject_trials(data, 2)
        train, test = split_stratified(y, test_size=common.TEST_SIZE, random_state=3)
        reduced = np.stack([without_electrode(C, 1) for C in X])
        model = MDM(metric="riemann").fit(reduced[train], y[train])
        accuracy = np.mean(model.predict(reduced[test]) == y[test])
        distances = model.transform(reduced[test])
        left = y[test] == model.classes_[0]
        margin = np.mean(np.where(left, 1, -1) * (distances[:, 1] - distances[:, 0]))
        self.assertEqual([row["electrode"] for row in rows], list(CHANNELS[:4]))
        self.assertAlmostEqual(rows[1]["accuracy_without"], accuracy)
        self.assertAlmostEqual(rows[1]["accuracy_importance"], rows[1]["accuracy"] - accuracy)
        self.assertAlmostEqual(rows[1]["true_margin_without"], margin)


class VerdictTests(unittest.TestCase):
    def test_the_interval_rules(self):
        def interval(lower, upper):
            return {"lower_95": lower, "upper_95": upper}

        self.assertEqual(summary.inside_verdict(interval(0.85, 0.99)), "inside")
        self.assertEqual(summary.inside_verdict(interval(0.5, 0.849)), "outside")
        self.assertEqual(summary.inside_verdict(interval(0.8, 0.9)), "inconclusive")
        self.assertEqual(summary.inside_verdict(interval(np.nan, np.nan)), "inconclusive")
        self.assertEqual(summary.like_target_verdict(interval(-0.09, 0.1)), "like_target")
        self.assertEqual(summary.like_target_verdict(interval(-0.3, -0.11)), "not_like_target")
        self.assertEqual(summary.like_target_verdict(interval(-0.2, 0.0)), "inconclusive")

    def test_the_difference_rules(self):
        cases = (((0.01, 0.2), "above_control", "cue_supported", "above_random"),
                 ((0.01, -0.2), "below_control", "not_shown", "below_random"),
                 ((0.05, 0.2), "not_shown", "not_shown", "not_shown"),
                 ((np.nan, 0.2), "not_shown", "not_shown", "not_shown"))
        for (p_value, mean), control, cue, random in cases:
            row = {"p_value_holm": p_value, "mean": mean}
            found = (summary.control_verdict(row), summary.cue_verdict(row), summary.random_verdict(row))
            self.assertEqual(found, (control, cue, random))

    def test_holm_families_descriptive_rows_and_rows_without_value(self):
        results = summary.Results()
        values = pd.Series([0.10, 0.11, 0.12], index=[1, 2, 3])
        labels = summary.labels_of("data", "mdm", "check", "measure")
        for reference in (values * 0, values - 0.05 - values**2):
            results.add(labels, values, reference, rule="cue", family="family")
        results.add(labels, values * np.nan, values, rule="random", family="other")
        results.add(labels, values)
        table = results.tables()["explanation_checks_comparisons.csv"]
        smallest = table["p_value"].iloc[:2].min()
        self.assertAlmostEqual(table["p_value_holm"].iloc[:2].min(), 2 * smallest)
        self.assertEqual(list(table["verdict"].iloc[2:]), ["not_available", "descriptive"])
        self.assertEqual(table["subjects_without_value"].iloc[2], 3)


class SummaryTests(unittest.TestCase):
    """Task files -> merged tables -> summary tables, for the three BNCI2014_001 MDM datasets."""

    @classmethod
    def setUpClass(cls):
        scratch = scratch_directory()
        cls.addClassCleanup(scratch.cleanup)
        task_directory, cls.output = Path(scratch.name, "tasks"), Path(scratch.name, "output")
        data = synthetic_data()
        written_jobs = ("mdm-explanation-checks", "early-window-mdm-explanation-checks",
                        "late-window-mdm-explanation-checks", "mdm-electrode-removal")
        for subject in (1, 2):
            rows = mdm_task_rows(subject)
            # The late window loses posterior pattern energy, so that the cue rule has both verdicts.
            late = [dict(row) for row in rows]
            for row in late:
                if row.get("map") == "pattern":
                    for name in summary.POSTERIOR:
                        row[f"energy_{name}"] -= 0.02 + 1e-4 * subject
            removal = mdm_electrode_removal.compute(data, subject=subject, split_seed=0)
            # Subject 1 has a constant accuracy importance, subject 2 has not.
            removal = [{**row, "accuracy_importance": (subject - 1) * number / 100}
                       for number, row in enumerate(removal)]
            parameters = {"subject": subject, "split_seed": 0}
            for job, job_rows in zip(written_jobs, (rows, rows, late, removal)):
                path = tasks.result_path(task_directory, job, (subject - 1) * 10)
                common.write_rows([{**parameters, **row} for row in job_rows], path)
        read_job = merge_results.read_job

        def read_written_jobs(directory, job):
            """Read the jobs of this test only: the search for all the other task files is slow."""
            return read_job(directory, job) if job in written_jobs else (None, tasks.task_count(job))

        with patch.object(merge_results, "read_job", read_written_jobs), \
                contextlib.redirect_stdout(io.StringIO()):
            merge_results.main(["--results-directory", str(task_directory),
                                "--output-directory", str(cls.output)])
            summary.main(["--results-directory", str(cls.output)])
        cls.comparisons = pd.read_csv(cls.output / "explanation_checks_comparisons.csv")

    def rows(self, check, measure, dataset="BNCI2014_001"):
        table = self.comparisons
        same = (table["check"] == check) & (table["measure"] == measure)
        return table[same & (table["dataset"] == dataset)]

    def test_the_manifest_lists_the_merged_tables(self):
        manifest = json.loads((self.output / "manifest.json").read_text())
        outputs = manifest["early-window-mdm-explanation-checks"]["outputs"]
        self.assertIn("bnci2014_001_early_window_mdm_explanation_checks_maps.csv.gz", outputs)
        self.assertEqual(manifest["mdm-electrode-removal"]["outputs"],
                         ["mdm_electrode_removal_electrodes.csv"])
        self.assertEqual(len(manifest["mdm-explanation-checks"]["outputs"]), 4)

    def test_criteria_rows_have_verdicts_and_holm_values(self):
        verdicts = pd.read_csv(self.output / "explanation_checks_verdicts.csv")
        counts = verdicts.groupby("check").size().to_dict()
        # 2 directions x 2 stops x 2 measures; pattern and filter; 2 components x pattern and filter.
        self.assertEqual(counts, {"contrast": 8, "cue": 2, "plausibility": 8, "removal": 4})
        self.assertTrue(verdicts.loc[verdicts["check"] != "plausibility", "p_value_holm"].notna().any())
        self.assertFalse(verdicts["verdict"].eq(summary.DESCRIPTIVE).any())
        self.assertTrue(self.comparisons["failure_rate"].notna().any())

    def test_cue_compares_early_with_late(self):
        cue = self.rows("cue", "posterior_energy_weighted").set_index("direction")
        self.assertAlmostEqual(cue.loc["pattern", "mean"], 4 * (0.02 + 1.5e-4), places=6)
        self.assertEqual(cue.loc["pattern", "verdict"], "cue_supported")
        self.assertEqual(cue.loc["filter", "verdict"], "not_shown")

    def test_a_subject_without_energy_maps_is_left_out(self):
        tables = summary.read_tables(self.output)
        name = "mdm_explanation_checks_maps.csv.gz"
        tables[name] = tables[name][tables[name]["subject"] == 2]
        comparisons = summary.summarise(tables)["explanation_checks_comparisons.csv"]
        removal = comparisons[comparisons["check"] == "removal"]
        self.assertEqual(set(removal["subjects"] + removal["subjects_without_value"]), {1})

    def test_a_constant_importance_map_is_counted(self):
        removal = self.rows("removal", "accuracy_importance_component_weighted")
        self.assertEqual(list(removal["subjects_without_value"]), [1, 1])
        self.assertEqual(list(removal["subjects"]), [1, 1])
        margin = self.rows("removal", "margin_importance_component_weighted")
        self.assertEqual(list(margin["subjects_without_value"]), [0, 0])


if __name__ == "__main__":
    unittest.main()
