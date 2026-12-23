"""Synthetic checks of batch 12 (electrode maps and rank one on Lee2019_MI and Cho2017), without EEG data."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import common, datasets, electrode_map_summary, merge_results, prepare_covariances
from scripts.sweeps import replication_electrode_maps as replication
from scripts.sweeps import tasks
from tests.test_sweeps import cached_copy, shifted_subjects

# 12 channels: the 10 motor electrodes of section 18 and two others.
CHANNELS = ("Fz", "FC3", "C3", "C1", "C5", "CP3", "FC4", "C4", "C2", "C6", "CP4", "Pz")
SUBJECTS = (1, 2, 3)
SPLITS = (0, 1)


def scratch_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))


@cached_copy
def synthetic_trials(dataset: str) -> pd.DataFrame:
    """Rows of the MDM electrode-map job on synthetic subjects with named channels."""
    from scripts.sweeps import mdm_electrode_maps

    data = shifted_subjects(subjects=SUBJECTS, trials_per_session=20, n_channels=len(CHANNELS))
    data["channel_names"] = np.asarray(CHANNELS)
    data["dataset"] = np.asarray(dataset)
    rows = []
    for subject in SUBJECTS:
        for split_seed in SPLITS:
            for row in mdm_electrode_maps.compute(data, subject=subject, split_seed=split_seed):
                rows.append({"subject": subject, "split_seed": split_seed, **row})
    return pd.DataFrame(rows)


class DatasetTests(unittest.TestCase):
    def test_cho2017_settings(self):
        cho = datasets.settings("Cho2017")
        self.assertEqual(cho.all_subjects, tuple(range(1, 53)))
        self.assertEqual(cho.sessions, ("0",))
        self.assertEqual(cho.covariance_file, "cho2017-covariances.npz")
        self.assertEqual(cho.file_prefix, "cho2017")
        self.assertEqual(sorted(cho.excluded_subjects), sorted(datasets.CHO2017_EXCLUDED))
        expected = tuple(subject for subject in range(1, 53) if subject not in datasets.CHO2017_EXCLUDED)
        self.assertEqual(cho.subjects, expected)
        self.assertEqual(datasets.settings("Lee2019_MI").file_prefix, "lee2019_mi")

    def test_raw_paths_accept_one_path_or_a_list(self):
        self.assertEqual(prepare_covariances.raw_paths("a/s01.mat"), [Path("a/s01.mat")])
        self.assertEqual(prepare_covariances.raw_paths(["a", "b"]), [Path("a"), Path("b")])


class TaskGridTests(unittest.TestCase):
    def test_grids_of_the_new_jobs(self):
        lee = len(datasets.settings("Lee2019_MI").subjects)
        cho = len(datasets.settings("Cho2017").subjects)
        expected = {
            "lee2019-mi-mdm-electrode-maps": ("Lee2019_MI", "scripts.sweeps.mdm_electrode_maps", lee * 10),
            "lee2019-mi-spdnet-electrode-maps": ("Lee2019_MI", "scripts.sweeps.spdnet_electrode_maps",
                                                 lee * 15),
            "cho2017-mdm-electrode-maps": ("Cho2017", "scripts.sweeps.mdm_electrode_maps", cho * 10),
            "cho2017-spdnet-electrode-maps": ("Cho2017", "scripts.sweeps.spdnet_electrode_maps", cho * 15),
        }
        for job, (dataset, module, count) in expected.items():
            self.assertEqual(tasks.job_dataset(job), dataset)
            self.assertEqual(tasks.JOBS[job]["module"], module)
            self.assertEqual(tasks.task_count(job), count)

    def test_job_option_selects_the_dataset_of_the_job(self):
        options, parameters = common.parse_task_arguments(
            "mdm-electrode-maps", "test", ["--job", "cho2017-mdm-electrode-maps", "--task-index", "0"])
        self.assertEqual(options.dataset, "Cho2017")
        self.assertTrue(options.covariances.endswith("cho2017-covariances.npz"))
        first_subject = datasets.settings("Cho2017").subjects[0]
        self.assertEqual(parameters, {"subject": first_subject, "split_seed": 0})

    def test_output_tables_belong_to_their_jobs(self):
        self.assertEqual(merge_results._output_job("lee2019_mi_mdm_pattern_maps.csv"),
                         "lee2019-mi-mdm-electrode-maps")
        self.assertEqual(merge_results._output_job("cho2017_spdnet_electrode_maps_trials.csv.gz"),
                         "cho2017-spdnet-electrode-maps")
        self.assertEqual(merge_results._output_job("lee2019_mi_spdnet_cross_validation_folds.csv"),
                         "lee2019-mi-spdnet-cross-validation")
        self.assertEqual(merge_results._output_job("mdm_pattern_maps.csv"), "mdm-electrode-maps")


class SourceRowTests(unittest.TestCase):
    def test_shares_ranks_and_top_electrode(self):
        names = list(CHANNELS)
        vectors = np.zeros((2, len(names)))
        # Both unit vectors put 0.64 of their energy on C4 and 0.36 on Fz.
        vectors[:, names.index("C4")] = 0.8
        vectors[:, names.index("Fz")] = 0.6
        rows = pd.DataFrame(vectors, columns=[f"pattern_{name}" for name in names])
        row = replication.source_row(rows, "pattern", names)
        self.assertAlmostEqual(row["central_energy_share"], 0.64)
        self.assertAlmostEqual(row["c3_c4_energy_share"], 0.64)
        self.assertAlmostEqual(row["right_minus_left_central_energy_share"], 0.64)
        self.assertEqual(row["c4_energy_rank"], 1)
        self.assertEqual(row["best_c3_c4_rank"], 1)
        self.assertEqual(row["top_electrode"], "C4")
        self.assertAlmostEqual(row["explained_share"], 1.0)
        self.assertAlmostEqual(row["uniform_central_energy_share"], 10 / 12)


class RankOneTrialTests(unittest.TestCase):
    def test_failures_give_infinite_or_missing_ratios(self):
        rows = []
        outcomes = {"reference": (True, 2.0), "gradient": (False, np.nan), "gradient_rank1": (True, 1.0)}
        for direction, (success, distance) in outcomes.items():
            rows.append({"subject": 1, "split_seed": 0, "trial_index": 0, "direction": direction,
                         "success": success, "distance": distance, "budget": 4.0})
        outcomes = {"reference": (True, 2.0), "gradient": (True, 0.5), "gradient_rank1": (False, np.nan)}
        for direction, (success, distance) in outcomes.items():
            rows.append({"subject": 1, "split_seed": 0, "trial_index": 1, "direction": direction,
                         "success": success, "distance": distance, "budget": 4.0})
        table = replication.rank_one_trials(pd.DataFrame(rows), "mdm")
        first, second = table.iloc[0], table.iloc[1]
        self.assertAlmostEqual(first["rank_one_to_reference"], 0.5)
        self.assertAlmostEqual(first["rank_one_to_budget"], 0.25)
        self.assertTrue(np.isnan(first["rank_one_to_gradient"]))
        self.assertTrue(np.isinf(first["gradient_to_budget"]))
        self.assertTrue(np.isinf(second["rank_one_to_reference"]))
        self.assertTrue(np.isinf(second["rank_one_to_budget"]))
        self.assertTrue(np.isnan(second["rank_one_to_gradient"]))


class MergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials = synthetic_trials("Lee2019_MI")
        loaded = {"mdm-electrode-maps": synthetic_trials("BNCI2014_001"),
                  "lee2019-mi-mdm-electrode-maps": cls.trials}
        cls.tables = replication.merge_replication(loaded)

    def test_tables_of_the_new_dataset_and_of_the_three_datasets(self):
        expected = {
            "lee2019_mi_mdm_electrode_maps_trials.csv.gz", "lee2019_mi_mdm_electrode_maps_summary.csv",
            "lee2019_mi_mdm_electrode_maps_electrodes.csv", "lee2019_mi_mdm_pattern_maps.csv",
            "lee2019_mi_mdm_pattern_agreement.csv", "replication_electrode_maps_subjects.csv",
            "replication_electrode_maps_comparisons.csv", "replication_rank_one_subjects.csv",
            "replication_rank_one_summary.csv",
        }
        self.assertEqual(set(self.tables), expected)

    def test_compact_trials_have_no_electrode_columns(self):
        compact = self.tables["lee2019_mi_mdm_electrode_maps_trials.csv.gz"]
        self.assertEqual(len(compact), len(self.trials))
        self.assertFalse(any(column.startswith("riemannian_share_") for column in compact.columns))
        self.assertFalse(any(column.startswith("whitened_axis_") for column in compact.columns))
        rank_one = compact[compact["direction"] == "gradient_rank1"]
        shares = rank_one["pattern_central_energy_share"]
        self.assertTrue(((shares >= 0) & (shares <= 1 + 1e-12)).all())

    def test_subject_rows_agree_with_the_pattern_maps(self):
        subjects = self.tables["replication_electrode_maps_subjects.csv"]
        lee = subjects[(subjects["dataset"] == "Lee2019_MI") & (subjects["source"] == "pattern")]
        self.assertEqual(sorted(lee["subject"]), list(SUBJECTS))
        patterns = self.tables["lee2019_mi_mdm_pattern_maps.csv"]
        method = patterns[(patterns["source"] == "method_1") & (patterns["target_name"] == "all")]
        method = method[method["scope"] != "all"].set_index("scope")
        for _, row in lee.iterrows():
            expected = method.loc[str(row["subject"]), "central_energy_share"]
            self.assertAlmostEqual(row["central_energy_share"], expected)

    def test_comparisons_have_a_holm_correction_per_dataset_and_family(self):
        comparisons = self.tables["replication_electrode_maps_comparisons.csv"]
        self.assertEqual(set(comparisons["dataset"]), {"BNCI2014_001", "Lee2019_MI"})
        self.assertTrue((comparisons["p_value_holm"] >= comparisons["p_value"] - 1e-15).all())
        laterality = comparisons[comparisons["holm_family"] == replication.LATERALITY_FAMILY]
        self.assertTrue(np.allclose(laterality["difference"], laterality["mean"]))
        self.assertEqual(len(comparisons), 2 * len(replication.COMPARISONS))

    def test_rank_one_summary(self):
        summary = self.tables["replication_rank_one_summary.csv"].set_index("dataset")
        rank_one = self.trials[self.trials["direction"] == "gradient_rank1"]
        expected = float(rank_one["success"].astype(bool).mean())
        self.assertAlmostEqual(summary.loc["Lee2019_MI", "rank_one_flip_share"], expected)
        self.assertEqual(summary.loc["Lee2019_MI", "flip_share_subjects"], len(SUBJECTS))
        lower = summary.loc["Lee2019_MI", "flip_share_lower_95"]
        upper = summary.loc["Lee2019_MI", "flip_share_upper_95"]
        mean = summary.loc["Lee2019_MI", "flip_share_subject_mean"]
        self.assertLessEqual(lower, mean)
        self.assertLessEqual(mean, upper)

    def test_no_table_without_a_new_dataset(self):
        tables = replication.merge_replication({"mdm-electrode-maps": self.trials})
        self.assertEqual(tables, {})

    def test_figures_are_written(self):
        from scripts.sweeps import replication_figures

        with scratch_directory() as directory:
            results = Path(directory) / "results"
            figures = Path(directory) / "figures"
            results.mkdir()
            for name, table in self.tables.items():
                table.to_csv(results / name, index=False)
            arguments = ["--results-directory", str(results), "--output-directory", str(figures)]
            replication_figures.main(arguments)
            written = sorted(path.name for path in figures.iterdir())
        self.assertEqual(written, ["30-replication-energie-motrice-par-sujet.png",
                                   "31-replication-cartes-motif-filtre.png", "32-replication-rang-un.png"])


class ElectrodeNamesTests(unittest.TestCase):
    def test_electrode_names_follow_the_columns(self):
        trials = pd.DataFrame(columns=["riemannian_share_C3", "riemannian_share_FTT9h", "other"])
        self.assertEqual(electrode_map_summary.electrode_names(trials), ["C3", "FTT9h"])


if __name__ == "__main__":
    unittest.main()
