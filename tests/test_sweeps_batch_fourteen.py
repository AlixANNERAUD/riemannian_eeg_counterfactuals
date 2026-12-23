"""Synthetic checks of batch 14 (control montage of 20 electrodes), without EEG data."""

import functools
import os
import unittest
import warnings

import numpy as np
import pandas as pd

from scripts.sweeps import common, control_montage, datasets, merge_results, tasks
from scripts.sweeps import control20_summary as summary
from tests.test_sweeps import cached_copy, shifted_subjects
from tests.test_sweeps_batch_eleven import causal_rows
from tests.test_sweeps_batch_thirteen import cross_validation_folds, scratch_directory
from tests.test_sweeps_batch_twelve import SPLITS, SUBJECTS, synthetic_trials

CONTROLS = ("Lee2019_MI-control20", "Lee2019_MI-control20-batch-11-subjects", "Cho2017-control20")
# 12 control electrodes of the synthetic trials: no motor electrode.
CONTROL_CHANNELS = ("Fp1", "Fp2", "AF3", "AF4", "F7", "Fz", "F8", "P7", "Pz", "P8", "O1", "O2")


@cached_copy
def control_trials(dataset: str) -> pd.DataFrame:
    """Rows of the MDM electrode-map job on synthetic subjects with control electrode names."""
    from scripts.sweeps import mdm_electrode_maps

    channel_count = len(CONTROL_CHANNELS)
    data = shifted_subjects(subjects=SUBJECTS, trials_per_session=20, n_channels=channel_count)
    data["channel_names"] = np.asarray(CONTROL_CHANNELS)
    data["dataset"] = np.asarray(dataset)
    rows = []
    for subject in SUBJECTS:
        for split_seed in SPLITS:
            for row in mdm_electrode_maps.compute(data, subject=subject, split_seed=split_seed):
                rows.append({"subject": subject, "split_seed": split_seed, **row})
    return pd.DataFrame(rows)


class ControlMontageTests(unittest.TestCase):
    def test_the_control_montage_is_pinned(self):
        expected = (
            "Fp1", "Fp2",
            "AF7", "AF3", "AF4", "AF8",
            "F7", "Fz", "F8",
            "P7", "P1", "Pz", "P2", "P8",
            "PO3", "POz", "PO4",
            "O1", "Oz", "O2",
        )
        self.assertEqual(datasets.CONTROL20, expected)

    def test_the_rule_gives_the_pinned_montage(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            selected = control_montage.select()
        self.assertEqual(selected, datasets.CONTROL20)

    def test_candidates_are_in_both_datasets_and_outside_the_motor_rows(self):
        names = control_montage.candidates()
        self.assertEqual(len(names), 24)
        for name in names:
            self.assertIn(name, control_montage.LEE2019_MI_CHANNELS)
            self.assertIn(name, control_montage.CHO2017_CHANNELS)
            row, _ = control_montage.row_and_column(name)
            self.assertIn(row, control_montage.CANDIDATE_ROWS)
        for name in ("T7", "TP8", "FTT9h", "Iz", "F9", "C3"):
            self.assertNotIn(name, names)

    def test_no_electrode_is_shared_with_the_sensorimotor_montage(self):
        self.assertEqual(len(set(datasets.CONTROL20)), 20)
        self.assertFalse(set(datasets.CONTROL20) & set(datasets.SENSORIMOTOR20))
        for name in datasets.CONTROL20:
            row, _ = control_montage.row_and_column(name)
            self.assertNotIn(row, ("FC", "C", "CP", "FT", "T", "TP"))

    def test_the_montage_is_symmetric(self):
        for name in datasets.CONTROL20:
            row, column = control_montage.row_and_column(name)
            if column == "z":
                continue
            number = int(column)
            partner_number = number + 1 if number % 2 else number - 1
            partner = f"{row}{partner_number}"
            self.assertIn(partner, datasets.CONTROL20)

    def test_the_channel_lists_are_the_lists_of_the_covariance_files(self):
        self.assertEqual(len(control_montage.LEE2019_MI_CHANNELS), 62)
        self.assertEqual(len(control_montage.CHO2017_CHANNELS), 64)
        for name in datasets.SENSORIMOTOR20:
            self.assertIn(name, control_montage.LEE2019_MI_CHANNELS)
            self.assertIn(name, control_montage.CHO2017_CHANNELS)


class DatasetSettingsTests(unittest.TestCase):
    def test_the_control_datasets_use_the_control_montage(self):
        for dataset in CONTROLS:
            settings = datasets.settings(dataset)
            self.assertEqual(settings.channels, datasets.CONTROL20)
            source = datasets.settings(settings.moabb_name)
            self.assertEqual(settings.sessions, source.sessions)
            self.assertEqual(settings.moabb_options, source.moabb_options)
            self.assertEqual(settings.all_subjects, source.all_subjects)
            self.assertIn("control20", settings.file_prefix)

    def test_the_batch_11_control_dataset_keeps_subjects_of_batch_11(self):
        batch_11 = set(datasets.settings("Lee2019_MI").subjects)
        control = datasets.settings("Lee2019_MI-control20-batch-11-subjects")
        self.assertTrue(set(control.subjects) <= batch_11)
        excluded = set(datasets.LEE2019_MI_CONTROL20_EXCLUDED)
        self.assertEqual(set(control.subjects), batch_11 - excluded)

    def test_earlier_datasets_do_not_change(self):
        self.assertEqual(datasets.settings("Lee2019_MI-sensorimotor20").channels, datasets.SENSORIMOTOR20)
        self.assertEqual(len(datasets.settings("Lee2019_MI-sensorimotor20").subjects), 54)
        self.assertEqual(len(datasets.settings("Lee2019_MI").subjects), 48)
        self.assertEqual(len(datasets.settings("Cho2017-sensorimotor20").subjects), 52)


class TaskGridTests(unittest.TestCase):
    def test_grids_of_the_new_jobs(self):
        lee = len(datasets.settings("Lee2019_MI-control20").subjects)
        batch_11 = len(datasets.settings("Lee2019_MI-control20-batch-11-subjects").subjects)
        cho = len(datasets.settings("Cho2017-control20").subjects)
        expected = {
            "lee2019-mi-control20-spdnet-cross-validation": ("Lee2019_MI-control20", lee * 15),
            "lee2019-mi-control20-batch-11-subjects-causal-alignment":
                ("Lee2019_MI-control20-batch-11-subjects", 5 * batch_11 * 3),
            "lee2019-mi-control20-mdm-electrode-maps": ("Lee2019_MI-control20", lee * 10),
            "lee2019-mi-control20-spdnet-electrode-maps": ("Lee2019_MI-control20", lee * 15),
            "cho2017-control20-spdnet-cross-validation": ("Cho2017-control20", cho * 15),
            "cho2017-control20-mdm-electrode-maps": ("Cho2017-control20", cho * 10),
            "cho2017-control20-spdnet-electrode-maps": ("Cho2017-control20", cho * 15),
        }
        for job, (dataset, count) in expected.items():
            self.assertEqual(tasks.job_dataset(job), dataset)
            self.assertEqual(tasks.task_count(job), count)

    def test_earlier_grids_do_not_change(self):
        self.assertEqual(tasks.task_count("lee2019-mi-sensorimotor20-causal-alignment"), 810)
        batch_11_job = "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment"
        self.assertEqual(tasks.task_count(batch_11_job), 720)
        self.assertEqual(tasks.task_count("cho2017-sensorimotor20-spdnet-electrode-maps"), 780)

    def test_job_option_selects_the_covariance_file_of_the_control_dataset(self):
        environment = {"SWEEP_DATA": "data"}
        old = os.environ.get("SWEEP_DATA")
        os.environ.update(environment)
        try:
            options, _ = common.parse_task_arguments(
                "causal-alignment", "test",
                ["--job", "lee2019-mi-control20-batch-11-subjects-causal-alignment", "--task-index", "0"])
        finally:
            if old is None:
                del os.environ["SWEEP_DATA"]
            else:
                os.environ["SWEEP_DATA"] = old
        self.assertEqual(options.dataset, "Lee2019_MI-control20-batch-11-subjects")
        expected = os.path.join("data", "lee2019-mi-control20-batch-11-subjects-covariances.npz")
        self.assertEqual(options.covariances, expected)

    def test_output_tables_belong_to_their_jobs(self):
        expected = {
            "lee2019_mi_control20_spdnet_cross_validation_folds.csv":
                "lee2019-mi-control20-spdnet-cross-validation",
            "lee2019_mi_control20_batch_11_subjects_causal_alignment_runs.csv.gz":
                "lee2019-mi-control20-batch-11-subjects-causal-alignment",
            "lee2019_mi_control20_mdm_electrode_maps_summary.csv": "lee2019-mi-control20-mdm-electrode-maps",
            "cho2017_control20_spdnet_electrode_maps_trials.csv.gz":
                "cho2017-control20-spdnet-electrode-maps",
            "control20_montage_comparisons.csv": "cho2017-control20-spdnet-electrode-maps",
            "control20_readings.csv": "cho2017-control20-spdnet-electrode-maps",
            "sensorimotor20_montage_comparisons.csv": "cho2017-sensorimotor20-spdnet-electrode-maps",
            "cho2017_spdnet_cross_validation_subjects.csv": "cho2017-spdnet-cross-validation",
            "lee2019_mi_sensorimotor20_mdm_pattern_maps.csv": "lee2019-mi-sensorimotor20-mdm-electrode-maps",
        }
        for name, job in expected.items():
            self.assertEqual(merge_results._output_job(name), job)


class ReadingTests(unittest.TestCase):
    def test_the_reading_rule(self):
        cases = {
            (0, 1, 1): summary.NO_SENSORIMOTOR_EFFECT,
            (0, 0, 0): summary.NO_SENSORIMOTOR_EFFECT,
            (1, 1, 0): summary.DIMENSION,
            (1, 1, 1): summary.DIMENSION,
            (-1, -1, 0): summary.DIMENSION,
            (1, 1, -1): summary.INTERMEDIATE,
            (-1, -1, 1): summary.INTERMEDIATE,
            (1, 0, -1): summary.POSITION,
            (1, -1, -1): summary.POSITION,
            (-1, 0, 1): summary.POSITION,
            (1, 0, 0): summary.NOT_SHOWN,
            (1, -1, 0): summary.NOT_SHOWN,
            (1, 0, 1): summary.NOT_SHOWN,
        }
        for signs, expected in cases.items():
            self.assertEqual(summary.reading(*signs), expected, signs)

    def test_a_difference_is_shown_below_the_threshold_only(self):
        self.assertEqual(summary.shown_sign({"p_value_holm": 0.01, "difference": -0.2}), -1)
        self.assertEqual(summary.shown_sign({"p_value_holm": 0.05, "difference": -0.2}), 0)
        self.assertEqual(summary.shown_sign({"p_value_holm": np.nan, "difference": 0.3}), 0)
        self.assertEqual(summary.shown_sign(None), 0)

    def test_the_plan_has_both_references_for_each_measure(self):
        plan = summary.COMPARISONS
        primary = [entry for entry in plan if entry[3] == summary.PRIMARY_FAMILY]
        self.assertEqual(len(primary), 2 * len(summary.PRIMARY_MEASURES))
        for measure, _ in summary.PRIMARY_MEASURES:
            references = {entry[2] for entry in primary if entry[0] == measure}
            self.assertEqual(references, {summary.ALL, summary.SENSORIMOTOR})


@functools.cache
def montage_setup() -> tuple[dict, dict]:
    """Loaded job rows and merged tables of the control montage; the tests share them."""
    causal = causal_rows()
    loaded = {
        "lee2019-mi-spdnet-cross-validation": cross_validation_folds({1: (0.5, 0.7), 2: (0.6, 0.8),
                                                                      3: (0.55, 0.9)}),
        "lee2019-mi-sensorimotor20-spdnet-cross-validation":
            cross_validation_folds({1: (0.6, 0.7), 2: (0.8, 0.8), 3: (0.6, 0.85), 4: (0.9, 0.9)}),
        "lee2019-mi-control20-spdnet-cross-validation":
            cross_validation_folds({1: (0.55, 0.75), 2: (0.7, 0.8), 3: (0.5, 0.8), 4: (0.5, 0.6)}),
        "lee2019-mi-causal-alignment": causal,
        "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment": causal,
        "lee2019-mi-control20-batch-11-subjects-causal-alignment": causal,
        "lee2019-mi-mdm-electrode-maps": synthetic_trials("Lee2019_MI"),
        "lee2019-mi-sensorimotor20-mdm-electrode-maps": synthetic_trials("Lee2019_MI-sensorimotor20"),
        "lee2019-mi-control20-mdm-electrode-maps": control_trials("Lee2019_MI-control20"),
    }
    return loaded, summary.merge_control20(loaded)


class MontageComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded, cls.tables = montage_setup()
        cls.comparisons = cls.tables["control20_montage_comparisons.csv"]

    def row(self, measure, montage, reference):
        selected = self.comparisons[(self.comparisons["measure"] == measure)
                                    & (self.comparisons["montage"] == montage)
                                    & (self.comparisons["reference"] == reference)]
        self.assertEqual(len(selected), 1)
        return selected.iloc[0]

    def test_tables_of_the_new_jobs(self):
        names = set(self.tables)
        self.assertIn("lee2019_mi_control20_spdnet_cross_validation_summary.csv", names)
        self.assertIn("lee2019_mi_control20_batch_11_subjects_causal_alignment_comparisons.csv", names)
        self.assertIn("lee2019_mi_control20_mdm_electrode_maps_summary.csv", names)
        self.assertIn("lee2019_mi_control20_mdm_electrode_maps_trials.csv.gz", names)
        self.assertIn("control20_readings.csv", names)
        for name in names:
            self.assertIsNotNone(merge_results._output_job(name), name)
            self.assertIn("control20", name)
        trials = self.tables["lee2019_mi_control20_mdm_electrode_maps_trials.csv.gz"]
        self.assertNotIn("pattern_Fp1", trials.columns)
        self.assertNotIn("pattern_central_energy_share", trials.columns)

    def test_every_comparison_of_a_measure_uses_the_same_subjects(self):
        for measure in ("mdm_cross_validation_accuracy", "spdnet_cross_validation_accuracy"):
            control = self.row(measure, summary.CONTROL, summary.ALL)
            between = self.row(measure, summary.CONTROL, summary.SENSORIMOTOR)
            sensorimotor = self.row(measure, summary.SENSORIMOTOR, summary.ALL)
            self.assertEqual(control["subjects"], 3)
            self.assertEqual(between["subjects"], 3)
            self.assertEqual(sensorimotor["subjects"], 3)

    def test_differences_against_each_reference(self):
        control = self.row("mdm_cross_validation_accuracy", summary.CONTROL, summary.ALL)
        self.assertAlmostEqual(control["difference"], (0.05 + 0.1 - 0.05) / 3)
        between = self.row("mdm_cross_validation_accuracy", summary.CONTROL, summary.SENSORIMOTOR)
        self.assertAlmostEqual(between["difference"], (-0.05 - 0.1 - 0.1) / 3)
        sensorimotor = self.row("mdm_cross_validation_accuracy", summary.SENSORIMOTOR, summary.ALL)
        self.assertAlmostEqual(sensorimotor["difference"], (0.1 + 0.2 + 0.05) / 3)
        self.assertEqual(sensorimotor["holm_family"], summary.SENSORIMOTOR_FAMILY)
        same = self.row("spdnet_rotated_minus_recentred_offline", summary.CONTROL, summary.ALL)
        self.assertAlmostEqual(same["difference"], 0.0)
        against_zero = self.row("spdnet_rotated_minus_recentred_offline", summary.CONTROL, summary.ZERO)
        self.assertAlmostEqual(against_zero["difference"], against_zero["mean"])

    def test_rank_one_tables_of_the_control_montage(self):
        rank_one = self.tables["control20_rank_one_subjects.csv"]
        labels = ["Lee2019_MI-control20", "Lee2019_MI-control20-batch-11-subjects"]
        self.assertEqual(sorted(set(rank_one["dataset"])), labels)
        rank_summary = self.tables["control20_rank_one_summary.csv"]
        self.assertEqual(list(rank_summary["dataset"]), labels)
        row = self.row("mdm_rank_one_to_gradient_median", summary.CONTROL, summary.SENSORIMOTOR)
        self.assertEqual(row["subjects"], 3)

    def test_holm_is_inside_each_dataset_and_family(self):
        for _, group in self.comparisons.groupby(["dataset", "holm_family"]):
            tested = group.dropna(subset=["p_value"])
            if tested.empty:
                continue
            smallest = tested["p_value"].min()
            count = len(tested)
            expected = min(1.0, smallest * count)
            self.assertAlmostEqual(tested["p_value_holm"].min(), expected)

    def test_readings_follow_the_comparisons(self):
        readings = self.tables["control20_readings.csv"]
        row = readings[readings["measure"] == "mdm_cross_validation_accuracy"].iloc[0]
        control = self.row("mdm_cross_validation_accuracy", summary.CONTROL, summary.ALL)
        self.assertAlmostEqual(row["control_minus_all_difference"], control["difference"])
        signs = (row["sensorimotor_minus_all_shown_sign"], row["control_minus_all_shown_sign"],
                 row["control_minus_sensorimotor_shown_sign"])
        self.assertEqual(row["reading"], summary.reading(*signs))

    def test_no_table_without_the_new_jobs(self):
        earlier = {job: table for job, table in self.loaded.items() if "control20" not in job}
        self.assertEqual(summary.merge_control20(earlier), {})


class FigureTests(unittest.TestCase):
    def test_the_four_figures_are_written(self):
        from scripts.sweeps import control20_figures
        from scripts.sweeps import replication_electrode_maps as replication
        from scripts.sweeps.merge_results import summarise_cross_validation

        loaded, tables = montage_setup()
        trials_by_label = summary.electrode_map_trials(loaded)
        rank_one = replication.rank_one_subject_table(trials_by_label)
        lee_labels = ("Lee2019_MI", "Lee2019_MI-sensorimotor20")
        earlier_rank_one = rank_one[rank_one["dataset"].isin(lee_labels)]
        cho_rank_one = earlier_rank_one.copy()
        cho_rank_one["dataset"] = cho_rank_one["dataset"].str.replace("Lee2019_MI", "Cho2017")
        control_rank_one = tables["control20_rank_one_subjects.csv"]
        cho_control = control_rank_one.copy()
        cho_control["dataset"] = cho_control["dataset"].str.replace("Lee2019_MI", "Cho2017")
        with scratch_directory() as directory:
            results = os.path.join(directory, "results")
            os.makedirs(results)

            def write(name, table):
                table.to_csv(os.path.join(results, name), index=False)

            jobs = {"lee2019_mi": "lee2019-mi-spdnet-cross-validation",
                    "lee2019_mi_sensorimotor20": "lee2019-mi-sensorimotor20-spdnet-cross-validation",
                    "lee2019_mi_control20": "lee2019-mi-control20-spdnet-cross-validation"}
            for prefix, job in jobs.items():
                subjects = summarise_cross_validation(loaded[job])
                write(f"{prefix}_spdnet_cross_validation_subjects.csv", subjects)
                cho_prefix = prefix.replace("lee2019_mi", "cho2017")
                write(f"{cho_prefix}_spdnet_cross_validation_subjects.csv", subjects)
            runs = tables["lee2019_mi_control20_batch_11_subjects_causal_alignment_runs.csv.gz"]
            for name in control20_figures.CAUSAL_RUN_FILES.values():
                write(name, runs)
            write("sensorimotor20_rank_one_subjects.csv", pd.concat([earlier_rank_one, cho_rank_one]))
            write("control20_rank_one_subjects.csv", pd.concat([control_rank_one, cho_control]))
            write("control20_montage_comparisons.csv", tables["control20_montage_comparisons.csv"])
            write("control20_readings.csv", tables["control20_readings.csv"])
            output = os.path.join(directory, "figures")
            control20_figures.main(["--results-directory", results, "--output-directory", output])
            written = sorted(os.listdir(output))
        expected = ["37-montage-temoin-precision.png", "38-montage-temoin-procrustes.png",
                    "39-montage-temoin-cout-rang-un.png", "40-montage-temoin-ecarts.png"]
        self.assertEqual(written, expected)


if __name__ == "__main__":
    unittest.main()
