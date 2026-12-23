"""Synthetic checks of batch 13 (20 sensorimotor electrodes of Lee2019_MI and Cho2017), without EEG data."""

import functools
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.sweeps import common, datasets, merge_results, prepare_covariances, select_channels, tasks
from scripts.sweeps import sensorimotor20_summary as summary
from tests.test_sweeps_batch_eleven import causal_rows
from tests.test_sweeps_batch_twelve import synthetic_trials

SUBSETS = ("Lee2019_MI-sensorimotor20", "Lee2019_MI-sensorimotor20-batch-11-subjects",
           "Cho2017-sensorimotor20")
FULL_CHANNELS = ("Fz", "FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "T7", "C5", "C3", "C1", "Cz", "C2", "C4",
                 "C6", "T8", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "Pz")


def scratch_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))


def random_epochs(seed=0, trials=4, channels=len(FULL_CHANNELS), samples=300):
    """Signals in volts (about 10 µV), with correlated electrodes."""
    rng = np.random.default_rng(seed)
    mixing = rng.standard_normal((channels, channels))
    sources = rng.standard_normal((trials, channels, samples))
    signals = np.einsum("ij,tjs->tis", mixing, sources)
    return 1e-5 * signals


def subject_block(subject, covariances, channels):
    count = len(covariances)
    return {
        "covariances": covariances,
        "labels": np.tile(["left_hand", "right_hand"], count // 2),
        "subjects": np.full(count, subject),
        "sessions": np.repeat(["1", "2"], count // 2),
        "runs": np.tile(["1train", "4test"], count // 2),
        "event_samples": np.arange(count, dtype=np.int64) * 100,
        "channel_names": np.asarray(channels),
    }


class DatasetSettingsTests(unittest.TestCase):
    def test_earlier_datasets_do_not_change(self):
        lee = datasets.settings("Lee2019_MI")
        cho = datasets.settings("Cho2017")
        self.assertEqual(sorted(lee.excluded_subjects), [12, 27, 30, 48, 50, 51])
        self.assertEqual(lee.covariance_file, "lee2019-mi-covariances.npz")
        self.assertEqual(lee.channels, ())
        self.assertEqual(lee.moabb_name, "Lee2019_MI")
        self.assertEqual(cho.moabb_name, "Cho2017")
        self.assertEqual(datasets.settings("BNCI2014_001").subjects, tuple(range(1, 10)))

    def test_the_subsets_have_the_twenty_sensorimotor_electrodes(self):
        expected = (
            "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
            "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
        )
        self.assertEqual(tuple(datasets.SENSORIMOTOR20), expected)
        for dataset in SUBSETS:
            settings = datasets.settings(dataset)
            self.assertEqual(settings.channels, datasets.SENSORIMOTOR20)
            self.assertTrue(settings.file_prefix)
            source = datasets.settings(settings.moabb_name)
            self.assertEqual(settings.sessions, source.sessions)
            self.assertEqual(settings.moabb_options, source.moabb_options)
            self.assertEqual(settings.all_subjects, source.all_subjects)

    def test_the_motor_electrodes_of_the_maps_are_in_the_subset(self):
        from scripts.sweeps import electrode_map_summary

        for name in electrode_map_summary.CENTRAL:
            self.assertIn(name, datasets.SENSORIMOTOR20)

    def test_the_batch_11_subset_keeps_the_subjects_of_batch_11(self):
        batch_11 = datasets.settings("Lee2019_MI-sensorimotor20-batch-11-subjects")
        self.assertEqual(batch_11.subjects, datasets.settings("Lee2019_MI").subjects)

    def test_the_moabb_class_of_a_subset_is_its_source(self):
        fake_module = SimpleNamespace(Lee2019_MI=lambda **options: ("Lee2019_MI", options))
        with patch.dict("sys.modules", {"moabb": SimpleNamespace(datasets=fake_module),
                                        "moabb.datasets": fake_module}):
            dataset = datasets.moabb_dataset("Lee2019_MI-sensorimotor20")
        self.assertEqual(dataset, ("Lee2019_MI", {"test_run": True}))


class TaskGridTests(unittest.TestCase):
    def test_grids_of_the_new_jobs(self):
        lee = len(datasets.settings("Lee2019_MI-sensorimotor20").subjects)
        batch_11 = len(datasets.settings("Lee2019_MI").subjects)
        cho = len(datasets.settings("Cho2017-sensorimotor20").subjects)
        cho_all = len(datasets.settings("Cho2017").subjects)
        expected = {
            "lee2019-mi-sensorimotor20-spdnet-cross-validation": ("Lee2019_MI-sensorimotor20", lee * 15),
            "lee2019-mi-sensorimotor20-causal-alignment": ("Lee2019_MI-sensorimotor20", 5 * lee * 3),
            "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment":
                ("Lee2019_MI-sensorimotor20-batch-11-subjects", 5 * batch_11 * 3),
            "lee2019-mi-sensorimotor20-mdm-electrode-maps": ("Lee2019_MI-sensorimotor20", lee * 10),
            "lee2019-mi-sensorimotor20-spdnet-electrode-maps": ("Lee2019_MI-sensorimotor20", lee * 15),
            "cho2017-spdnet-cross-validation": ("Cho2017", cho_all * 15),
            "cho2017-sensorimotor20-spdnet-cross-validation": ("Cho2017-sensorimotor20", cho * 15),
            "cho2017-sensorimotor20-mdm-electrode-maps": ("Cho2017-sensorimotor20", cho * 10),
            "cho2017-sensorimotor20-spdnet-electrode-maps": ("Cho2017-sensorimotor20", cho * 15),
        }
        for job, (dataset, count) in expected.items():
            self.assertEqual(tasks.job_dataset(job), dataset)
            self.assertEqual(tasks.task_count(job), count)

    def test_earlier_grids_do_not_change(self):
        self.assertEqual(tasks.task_count("lee2019-mi-causal-alignment"), 720)
        self.assertEqual(tasks.task_count("lee2019-mi-mdm-electrode-maps"), 480)
        self.assertEqual(tasks.task_count("cho2017-spdnet-electrode-maps"), 780)

    def test_job_option_selects_the_covariance_file_of_the_subset(self):
        with patch.dict(os.environ, {"SWEEP_DATA": "data"}):
            options, _ = common.parse_task_arguments(
                "causal-alignment", "test",
                ["--job", "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment",
                 "--task-index", "0"])
        self.assertEqual(options.dataset, "Lee2019_MI-sensorimotor20-batch-11-subjects")
        expected = os.path.join("data", "lee2019-mi-sensorimotor20-batch-11-subjects-covariances.npz")
        self.assertEqual(options.covariances, expected)

    def test_output_tables_belong_to_their_jobs(self):
        expected = {
            "lee2019_mi_sensorimotor20_spdnet_cross_validation_folds.csv":
                "lee2019-mi-sensorimotor20-spdnet-cross-validation",
            "lee2019_mi_sensorimotor20_causal_alignment_runs.csv.gz":
                "lee2019-mi-sensorimotor20-causal-alignment",
            "lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_runs.csv.gz":
                "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment",
            "lee2019_mi_sensorimotor20_mdm_pattern_maps.csv": "lee2019-mi-sensorimotor20-mdm-electrode-maps",
            "cho2017_spdnet_cross_validation_subjects.csv": "cho2017-spdnet-cross-validation",
            "cho2017_sensorimotor20_spdnet_pattern_agreement.csv":
                "cho2017-sensorimotor20-spdnet-electrode-maps",
            "sensorimotor20_montage_comparisons.csv": "cho2017-sensorimotor20-spdnet-electrode-maps",
            "lee2019_mi_mdm_pattern_maps.csv": "lee2019-mi-mdm-electrode-maps",
            "replication_rank_one_summary.csv": "cho2017-spdnet-electrode-maps",
        }
        for name, job in expected.items():
            self.assertEqual(merge_results._output_job(name), job)


class SubmatrixTests(unittest.TestCase):
    def test_the_covariance_of_a_subset_is_the_principal_submatrix(self):
        from utilities.covariances import compute_covariances

        signals = random_epochs()
        indices = prepare_covariances.channel_indices(FULL_CHANNELS, datasets.SENSORIMOTOR20)
        full = compute_covariances(signals)
        subset = compute_covariances(signals[:, indices, :])
        selected = select_channels.submatrices(full, indices)
        np.testing.assert_allclose(selected, subset, rtol=1e-12, atol=0)

    def test_channel_indices_follow_the_order_of_the_subset(self):
        indices = prepare_covariances.channel_indices(["C4", "Cz", "C3"], ["C3", "C4"])
        self.assertEqual(indices, [2, 0])
        with self.assertRaisesRegex(ValueError, "absent"):
            prepare_covariances.channel_indices(["C3"], ["C3", "C4"])

    def test_subject_arrays_keep_the_electrodes_of_the_subset(self):
        signals = random_epochs()
        events = np.column_stack([np.arange(4) * 100, np.zeros(4, dtype=int), np.ones(4, dtype=int)])
        epochs = SimpleNamespace(get_data=lambda: signals, ch_names=list(FULL_CHANNELS), events=events)
        sessions = ["1", "1", "2", "2"]
        runs = ["1train", "4test", "1train", "4test"]
        metadata = pd.DataFrame({"session": sessions, "run": runs})
        labels = np.array(["left_hand", "right_hand", "left_hand", "right_hand"])
        loaded = (epochs, labels, metadata)
        with patch("utilities.preprocessing.load_motor_imagery_epochs", return_value=loaded):
            arrays, names = prepare_covariances.subject_arrays(None, 3, datasets.SENSORIMOTOR20)
            full, full_names = prepare_covariances.subject_arrays(None, 3)
        self.assertEqual(names, list(datasets.SENSORIMOTOR20))
        self.assertEqual(full_names, list(FULL_CHANNELS))
        indices = prepare_covariances.channel_indices(full_names, names)
        selected = select_channels.submatrices(full["covariances"], indices)
        np.testing.assert_allclose(arrays["covariances"], selected, rtol=1e-12, atol=0)


class SubjectFileTests(unittest.TestCase):
    def write_full_file(self, directory):
        from utilities.covariances import compute_covariances

        blocks = []
        for subject in (1, 2):
            covariances = compute_covariances(random_epochs(seed=subject))
            blocks.append(subject_block(subject, covariances, FULL_CHANNELS))
        merged = {name: np.concatenate([block[name] for block in blocks])
                  for name in prepare_covariances.ARRAY_NAMES}
        merged["channel_names"] = np.asarray(FULL_CHANNELS)
        merged["dataset"] = np.asarray("Lee2019_MI")
        path = os.path.join(directory, "full.npz")
        prepare_covariances.write_arrays(path, merged)
        return path, merged

    def test_subject_files_report_and_merge(self):
        with scratch_directory() as directory:
            path, merged = self.write_full_file(directory)
            subject_directory = os.path.join(directory, "subjects")
            dataset = "Lee2019_MI-sensorimotor20"
            select_channels.main(["--dataset", dataset, "--input", path,
                                  "--subject-directory", subject_directory])
            written = sorted(os.listdir(subject_directory))
            self.assertEqual(written, ["subject-01.npz", "subject-02.npz"])
            again = select_channels.write_subsets(dataset, [path], subject_directory)
            self.assertEqual(again, [])
            report_path = os.path.join(directory, "report.csv")
            select_channels.main(["--dataset", dataset, "--subject-directory", subject_directory,
                                  "--subjects", "1", "2", "--report", report_path])
            report = pd.read_csv(report_path)
            output = os.path.join(directory, "subset.npz")
            prepare_covariances.main(["--dataset", dataset, "--subjects", "1", "2",
                                      "--merge-subject-files", subject_directory, "--output", output])
            data = common.load_covariances(output)
        self.assertEqual(list(report["subject"]), [1, 2])
        self.assertEqual(list(report["channels"]), [20, 20])
        self.assertEqual(list(report["flat_electrode_trials"]), [0, 0])
        self.assertFalse(report["excluded_by_flat_electrode_rule"].any())
        self.assertEqual(set(report["origin"]), {"full.npz"})
        self.assertEqual(datasets.dataset_of(data), dataset)
        self.assertEqual(list(data["channel_names"]), list(datasets.SENSORIMOTOR20))
        indices = prepare_covariances.channel_indices(FULL_CHANNELS, datasets.SENSORIMOTOR20)
        expected = select_channels.submatrices(merged["covariances"], indices)
        np.testing.assert_array_equal(data["covariances"], expected)
        np.testing.assert_array_equal(data["event_samples"], merged["event_samples"])

    def test_report_marks_a_flat_electrode_and_the_batch_11_exclusion(self):
        covariances = np.stack([np.eye(20), np.eye(20)])
        covariances[1, 3, 3] = 1e-9
        with scratch_directory() as directory:
            path = prepare_covariances.subject_file(directory, 27)
            prepare_covariances.write_arrays(path, subject_block(27, covariances, datasets.SENSORIMOTOR20))
            row = select_channels.subject_row("Lee2019_MI-sensorimotor20", 27, path)
        self.assertEqual(row["flat_electrode_trials"], 1)
        self.assertTrue(row["excluded_by_flat_electrode_rule"])
        self.assertTrue(row["excluded_in_source_dataset"])
        self.assertEqual(row["origin"], select_channels.COMPUTED_ORIGIN)

    def test_compare_two_subject_files(self):
        covariances = np.stack([np.eye(20) * 2.0, np.eye(20)])
        changed = covariances.copy()
        changed[0, 0, 1] = 1e-6
        with scratch_directory() as directory:
            first = os.path.join(directory, "first.npz")
            second = os.path.join(directory, "second.npz")
            prepare_covariances.write_arrays(first, subject_block(1, covariances, datasets.SENSORIMOTOR20))
            prepare_covariances.write_arrays(second, subject_block(1, changed, datasets.SENSORIMOTOR20))
            result = select_channels.compare(first, second)
            other = subject_block(1, changed, datasets.SENSORIMOTOR20)
            other["event_samples"] = other["event_samples"] + 1
            prepare_covariances.write_arrays(second, other)
            with self.assertRaisesRegex(ValueError, "different event_samples"):
                select_channels.compare(first, second)
        self.assertAlmostEqual(result["largest_absolute_difference"], 1e-6)
        self.assertAlmostEqual(result["largest_relative_difference"], 5e-7)


def cross_validation_folds(accuracies: dict) -> pd.DataFrame:
    """Fold rows: one fold and two network seeds per subject.

    ``accuracies`` maps a subject to its (MDM, SPDNet) accuracies.
    """
    rows = []
    for subject, (mdm, spdnet) in accuracies.items():
        for seed in (42, 0):
            rows.append({"subject": subject, "fold": 0, "network_seed": seed, "spdnet_accuracy": spdnet,
                         "mdm_accuracy": mdm})
    return pd.DataFrame(rows)


@functools.cache
def montage_setup() -> tuple[dict, dict]:
    """Loaded job rows and merged tables of the sensorimotor montage; the tests share them."""
    causal = causal_rows()
    loaded = {
        "lee2019-mi-spdnet-cross-validation": cross_validation_folds({1: (0.5, 0.7), 2: (0.6, 0.8),
                                                                      3: (0.55, 0.9)}),
        "lee2019-mi-sensorimotor20-spdnet-cross-validation":
            cross_validation_folds({1: (0.6, 0.7), 2: (0.8, 0.8), 3: (0.6, 0.85), 4: (0.9, 0.9)}),
        "lee2019-mi-causal-alignment": causal,
        "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment": causal,
        "lee2019-mi-mdm-electrode-maps": synthetic_trials("Lee2019_MI"),
        "lee2019-mi-sensorimotor20-mdm-electrode-maps": synthetic_trials("Lee2019_MI-sensorimotor20"),
    }
    return loaded, summary.merge_sensorimotor20(loaded)


class MontageComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded, cls.tables = montage_setup()
        cls.comparisons = cls.tables["sensorimotor20_montage_comparisons.csv"]

    def row(self, measure, reference):
        selected = self.comparisons[(self.comparisons["measure"] == measure)
                                    & (self.comparisons["reference"] == reference)]
        self.assertEqual(len(selected), 1)
        return selected.iloc[0]

    def test_tables_of_the_new_jobs(self):
        names = set(self.tables)
        self.assertIn("lee2019_mi_sensorimotor20_spdnet_cross_validation_summary.csv", names)
        self.assertIn("lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_comparisons.csv", names)
        self.assertIn("lee2019_mi_sensorimotor20_mdm_pattern_maps.csv", names)
        self.assertNotIn("lee2019_mi_spdnet_cross_validation_summary.csv", names)
        self.assertNotIn("lee2019_mi_mdm_pattern_maps.csv", names)
        for name in names:
            self.assertIsNotNone(merge_results._output_job(name), name)
        name = "lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_comparisons.csv"
        comparisons = self.tables[name]
        self.assertEqual(set(comparisons["dataset"]), {"Lee2019_MI-sensorimotor20-batch-11-subjects"})

    def test_accuracy_difference_uses_the_common_subjects(self):
        row = self.row("mdm_cross_validation_accuracy", summary.ALL_ELECTRODES)
        self.assertEqual(row["subjects"], 3)
        self.assertAlmostEqual(row["difference"], (0.1 + 0.2 + 0.05) / 3)
        self.assertAlmostEqual(row["mean"], (0.6 + 0.8 + 0.6) / 3)
        self.assertEqual(row["subjects_above"], 3)
        self.assertEqual(row["holm_family"], summary.PRIMARY_FAMILY)
        self.assertGreaterEqual(row["p_value_holm"], row["p_value"])

    def test_rotation_measures_against_all_electrodes_and_against_zero(self):
        same = self.row("spdnet_rotated_minus_recentred_offline", summary.ALL_ELECTRODES)
        self.assertAlmostEqual(same["difference"], 0.0)
        against_zero = self.row("spdnet_rotated_minus_recentred_offline", summary.ZERO)
        self.assertAlmostEqual(against_zero["difference"], against_zero["mean"])
        self.assertEqual(against_zero["holm_family"], summary.SUBSET_FAMILY)

    def test_rank_one_ratio_and_batch_11_label(self):
        row = self.row("mdm_rank_one_to_gradient_median", summary.ALL_ELECTRODES)
        self.assertAlmostEqual(row["difference"], 0.0)
        rank_one = self.tables["sensorimotor20_rank_one_subjects.csv"]
        labels = set(rank_one["dataset"])
        self.assertIn("Lee2019_MI-sensorimotor20-batch-11-subjects", labels)
        electrodes = self.tables["sensorimotor20_electrode_maps_comparisons.csv"]
        self.assertEqual(set(electrodes["dataset"]), labels)

    def test_holm_is_inside_each_dataset_and_family(self):
        for _, group in self.comparisons.groupby(["dataset", "holm_family"]):
            tested = group.dropna(subset=["p_value"])
            if tested.empty:
                continue
            smallest = tested["p_value"].min()
            count = len(tested)
            expected = min(1.0, smallest * count)
            self.assertAlmostEqual(tested["p_value_holm"].min(), expected)

    def test_no_table_without_the_new_jobs(self):
        earlier = {job: table for job, table in self.loaded.items() if "sensorimotor20" not in job}
        self.assertEqual(summary.merge_sensorimotor20(earlier), {})


class FigureTests(unittest.TestCase):
    def test_the_four_figures_are_written(self):
        from scripts.sweeps import sensorimotor20_figures
        from scripts.sweeps.merge_results import summarise_cross_validation

        loaded, tables = montage_setup()
        full_folds = loaded["lee2019-mi-spdnet-cross-validation"]
        renames = {"Lee2019_MI": "Cho2017", "Lee2019_MI-sensorimotor20": "Cho2017-sensorimotor20"}
        with scratch_directory() as directory:
            results = os.path.join(directory, "results")
            os.makedirs(results)

            def write(name, table):
                table.to_csv(os.path.join(results, name), index=False)

            full_subjects = summarise_cross_validation(full_folds)
            reduced_subjects = tables["lee2019_mi_sensorimotor20_spdnet_cross_validation_subjects.csv"]
            write("lee2019_mi_spdnet_cross_validation_subjects.csv", full_subjects)
            write("cho2017_spdnet_cross_validation_subjects.csv", full_subjects)
            write("lee2019_mi_sensorimotor20_spdnet_cross_validation_subjects.csv", reduced_subjects)
            write("cho2017_sensorimotor20_spdnet_cross_validation_subjects.csv", reduced_subjects)
            runs = tables["lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_runs.csv.gz"]
            write("lee2019_mi_causal_alignment_runs.csv.gz", runs)
            write("lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_runs.csv.gz", runs)
            label_tables = ("sensorimotor20_rank_one_subjects.csv",
                            "sensorimotor20_electrode_maps_subjects.csv")
            for name in label_tables:
                table = tables[name]
                copy = table[table["dataset"].isin(renames)].copy()
                copy["dataset"] = copy["dataset"].map(renames)
                write(name, pd.concat([table, copy], ignore_index=True))
            write("sensorimotor20_montage_comparisons.csv", tables["sensorimotor20_montage_comparisons.csv"])
            output = os.path.join(directory, "figures")
            sensorimotor20_figures.main(["--results-directory", results, "--output-directory", output])
            written = sorted(os.listdir(output))
        expected = ["33-sous-ensemble-20-precision.png", "34-sous-ensemble-20-procrustes.png",
                    "35-sous-ensemble-20-cout-rang-un.png", "36-sous-ensemble-20-motif-filtre.png"]
        self.assertEqual(written, expected)


if __name__ == "__main__":
    unittest.main()
