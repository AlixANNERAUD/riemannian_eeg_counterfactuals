"""Synthetic checks of the task grids of the sweeps of batches 1 to 18 (no EEG data)."""

import hashlib
import os
import unittest
from unittest.mock import patch

from scripts.sweeps import datasets, tasks
from tests.helpers import scratch_directory

# Hash of the jobs before batch 15: (job, module, dataset, parameters of every task).
EARLIER_JOBS = 48
EARLIER_HASH = "d6a4222fc49477a8a78b3c14703522723662527a1f8b15e95b595ea3f24761d5"


def subject_count(dataset):
    return len(datasets.settings(dataset).subjects)


class TaskGridTests(unittest.TestCase):
    def test_counts_match_the_requested_grids(self):
        lee = subject_count("Lee2019_MI")
        cho = subject_count("Cho2017")
        sensorimotor = subject_count("Lee2019_MI-sensorimotor20")
        cho_sensorimotor = subject_count("Cho2017-sensorimotor20")
        control = subject_count("Lee2019_MI-control20")
        control_batch_11 = subject_count("Lee2019_MI-control20-batch-11-subjects")
        cho_control = subject_count("Cho2017-control20")
        counts = {
            # Batches 1 and 2.
            "mdm-directions": 9 * 10,
            "spdnet-cross-validation": 9 * 3 * 5,
            "spdnet-directions": 9 * 5 * 3,
            "leave-one-subject-out": 9 * 3,
            "leave-one-subject-out-recentred": 9 * 3,
            "spdnet-rank-two": 9 * 5 * 3,
            "spdnet-axis-optimisation": 9 * 5 * 3,
            "mdm-minimum-margin": 9 * 10 * 5,
            # Batch 3.
            "unbalanced-recentring": 9 * 3,
            "procrustes-alignment": 9 * 3,
            "cross-subject-axes-mdm": 9,
            "cross-subject-axes-spdnet": 9 * 3,
            "mdm-minimum-margin-budget": 9 * 10 * 3 * 4,
            "within-subject-recentred": 9 * 3,
            # Batch 4.
            "mdm-margin-limit": 9 * 10,
            "procrustes-alignment-riemann": 9 * 3,
            "spdnet-margin-limit": 9 * 5 * 3,
            # Batch 5.
            "mdm-minimal-rank": 2 * 9 * 10,
            "spdnet-minimal-rank": 2 * 9 * 5 * 3,
            # Batch 6: the grids of jobs 1 and 3.
            "mdm-electrode-maps": 9 * 10,
            "spdnet-electrode-maps": 9 * 5 * 3,
            # Batches 7 to 10.
            "causal-alignment": 9 * 3,
            "mdm-rank-two-optimisation": 9 * 10,
            "spdnet-rank-two-optimisation": 9 * 5 * 3,
            "causal-alignment-window": 9 * 3,
            "causal-alignment-late-block": 9 * 3,
            # Batch 11.
            "lee2019-mi-spdnet-cross-validation": 48 * 3 * 5,
            "lee2019-mi-causal-alignment": 5 * 48 * 3,
            # Batch 12.
            "lee2019-mi-mdm-electrode-maps": lee * 10,
            "lee2019-mi-spdnet-electrode-maps": lee * 15,
            "cho2017-mdm-electrode-maps": cho * 10,
            "cho2017-spdnet-electrode-maps": cho * 15,
            # Batch 13.
            "lee2019-mi-sensorimotor20-spdnet-cross-validation": sensorimotor * 15,
            "lee2019-mi-sensorimotor20-causal-alignment": 5 * sensorimotor * 3,
            "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment": 5 * lee * 3,
            "lee2019-mi-sensorimotor20-mdm-electrode-maps": sensorimotor * 10,
            "lee2019-mi-sensorimotor20-spdnet-electrode-maps": sensorimotor * 15,
            "cho2017-spdnet-cross-validation": cho * 15,
            "cho2017-sensorimotor20-spdnet-cross-validation": cho_sensorimotor * 15,
            "cho2017-sensorimotor20-mdm-electrode-maps": cho_sensorimotor * 10,
            "cho2017-sensorimotor20-spdnet-electrode-maps": cho_sensorimotor * 15,
            # Batch 14.
            "lee2019-mi-control20-spdnet-cross-validation": control * 15,
            "lee2019-mi-control20-batch-11-subjects-causal-alignment": 5 * control_batch_11 * 3,
            "lee2019-mi-control20-mdm-electrode-maps": control * 10,
            "lee2019-mi-control20-spdnet-electrode-maps": control * 15,
            "cho2017-control20-spdnet-cross-validation": cho_control * 15,
            "cho2017-control20-mdm-electrode-maps": cho_control * 10,
            "cho2017-control20-spdnet-electrode-maps": cho_control * 15,
        }
        for job, count in counts.items():
            with self.subTest(job=job):
                self.assertEqual(tasks.task_count(job), count)

    def test_jobs_run_on_their_dataset(self):
        jobs_of_dataset = {
            "BNCI2014_001": ("causal-alignment",),
            "Lee2019_MI": ("lee2019-mi-causal-alignment", "lee2019-mi-mdm-electrode-maps",
                           "lee2019-mi-spdnet-electrode-maps"),
            "Cho2017": ("cho2017-mdm-electrode-maps", "cho2017-spdnet-electrode-maps",
                        "cho2017-spdnet-cross-validation"),
            "Lee2019_MI-sensorimotor20": ("lee2019-mi-sensorimotor20-spdnet-cross-validation",
                                          "lee2019-mi-sensorimotor20-causal-alignment",
                                          "lee2019-mi-sensorimotor20-mdm-electrode-maps",
                                          "lee2019-mi-sensorimotor20-spdnet-electrode-maps"),
            "Lee2019_MI-sensorimotor20-batch-11-subjects":
                ("lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment",),
            "Cho2017-sensorimotor20": ("cho2017-sensorimotor20-spdnet-cross-validation",
                                       "cho2017-sensorimotor20-mdm-electrode-maps",
                                       "cho2017-sensorimotor20-spdnet-electrode-maps"),
            "Lee2019_MI-control20": ("lee2019-mi-control20-spdnet-cross-validation",
                                     "lee2019-mi-control20-mdm-electrode-maps",
                                     "lee2019-mi-control20-spdnet-electrode-maps"),
            "Lee2019_MI-control20-batch-11-subjects":
                ("lee2019-mi-control20-batch-11-subjects-causal-alignment",),
            "Cho2017-control20": ("cho2017-control20-spdnet-cross-validation",
                                  "cho2017-control20-mdm-electrode-maps",
                                  "cho2017-control20-spdnet-electrode-maps"),
        }
        for dataset, jobs in jobs_of_dataset.items():
            for job in jobs:
                with self.subTest(job=job):
                    self.assertEqual(tasks.job_dataset(job), dataset)

    def test_jobs_run_their_module(self):
        jobs_of_module = {
            "causal_alignment_window": ("causal-alignment-window",),
            "causal_alignment_late_block": ("causal-alignment-late-block",),
            "mdm_electrode_maps": ("lee2019-mi-mdm-electrode-maps", "cho2017-mdm-electrode-maps"),
            "spdnet_electrode_maps": ("lee2019-mi-spdnet-electrode-maps", "cho2017-spdnet-electrode-maps"),
        }
        for module, jobs in jobs_of_module.items():
            for job in jobs:
                with self.subTest(job=job):
                    self.assertEqual(tasks.JOBS[job]["module"], f"scripts.sweeps.{module}")

    def test_jobs_with_the_tasks_of_an_earlier_job(self):
        earlier_jobs = {
            "spdnet-electrode-maps": "spdnet-directions",
            "mdm-rank-two-optimisation": "mdm-directions",
            "spdnet-rank-two-optimisation": "spdnet-axis-optimisation",
        }
        for job, earlier in earlier_jobs.items():
            with self.subTest(job=job):
                self.assertEqual(tasks.all_tasks(job), tasks.all_tasks(earlier))

    def test_earlier_jobs_keep_their_tasks(self):
        names = list(tasks.JOBS)[:EARLIER_JOBS]
        text = repr([(job, tasks.JOBS[job]["module"], tasks.job_dataset(job), tasks.all_tasks(job))
                     for job in names])
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), EARLIER_HASH)

    def test_grids_of_the_batch_15_jobs(self):
        counts = {job: tasks.task_count(job) for job in list(tasks.JOBS)[EARLIER_JOBS:EARLIER_JOBS + 13]}
        expected = {}
        for prefix, subjects in (("", 9), ("early-window-", 9), ("late-window-", 9), ("lee2019-mi-", 48),
                                 ("cho2017-", 52)):
            expected[f"{prefix}mdm-explanation-checks"] = subjects * 10
            expected[f"{prefix}spdnet-explanation-checks"] = subjects * 15
        for prefix, subjects in (("", 9), ("lee2019-mi-", 48), ("cho2017-", 52)):
            expected[f"{prefix}mdm-electrode-removal"] = subjects * 10
        self.assertEqual(counts, expected)

    def test_grids_of_the_batch_16_jobs(self):
        counts = {job: tasks.task_count(job) for job in list(tasks.JOBS)[EARLIER_JOBS + 13:EARLIER_JOBS + 21]}
        expected = {
            "mdm-mixed-directions": 90, "spdnet-mixed-directions": 135,
            "lee2019-mi-mdm-mixed-directions": 480, "lee2019-mi-spdnet-mixed-directions": 720,
            "cho2017-mdm-mixed-directions": 520, "cho2017-spdnet-mixed-directions": 780,
            "lee2019-mi-sensorimotor20-mdm-mixed-directions": 540,
            "cho2017-sensorimotor20-mdm-mixed-directions": 520,
        }
        self.assertEqual(counts, expected)

    def test_grids_of_the_batch_17_jobs(self):
        counts = {job: tasks.task_count(job) for job in list(tasks.JOBS)[EARLIER_JOBS + 21:EARLIER_JOBS + 25]}
        expected = {
            "left-hand-feet-mdm-explanation-checks": 90, "left-hand-feet-spdnet-explanation-checks": 135,
            "right-hand-feet-mdm-explanation-checks": 90, "right-hand-feet-spdnet-explanation-checks": 135,
        }
        self.assertEqual(counts, expected)

    def test_grid_of_the_batch_18_job(self):
        self.assertEqual(list(tasks.JOBS)[EARLIER_JOBS + 25:], ["simulated-sources"])
        self.assertEqual(tasks.task_count("simulated-sources"), 2 * 5 * 9 * 10)
        first = tasks.task_parameters("simulated-sources", 0)
        self.assertEqual(first, {"model": "spdnet", "site": "C3", "subject": 1, "split_seed": 0})


class TaskParameterTests(unittest.TestCase):
    def test_every_task_is_unique_and_has_a_unique_file(self):
        for job in tasks.JOBS:
            parameters = tasks.all_tasks(job)
            self.assertEqual(len(parameters), tasks.task_count(job))
            names = {tasks.result_file_name(job, task) for task in parameters}
            self.assertEqual(len(names), len(parameters))

    def test_last_parameter_changes_fastest_and_first_task_is_the_notebook_case(self):
        self.assertEqual(tasks.task_parameters("mdm-directions", 0), {"subject": 1, "split_seed": 0})
        self.assertEqual(tasks.task_parameters("mdm-directions", 1), {"subject": 1, "split_seed": 1})
        self.assertEqual(tasks.task_parameters("mdm-directions", 10), {"subject": 2, "split_seed": 0})
        self.assertEqual(
            tasks.task_parameters("spdnet-cross-validation", 5),
            {"subject": 1, "fold": 1, "network_seed": 42},
        )
        self.assertEqual(
            tasks.task_parameters("spdnet-directions", 0),
            {"subject": 1, "split_seed": 0, "network_seed": 42},
        )
        first = tasks.task_parameters("lee2019-mi-causal-alignment", 0)
        self.assertEqual(first, {"model_training": "raw", "test_subject": 1, "network_seed": 42})

    def test_tasks_of_kappa_zero_come_first(self):
        self.assertEqual(tasks.task_parameters("spdnet-minimal-rank", 134)["minimum_margin"], 0.0)
        self.assertEqual(tasks.task_parameters("spdnet-minimal-rank", 135)["minimum_margin"], 0.1)

    def test_out_of_range_and_unknown_jobs_are_rejected(self):
        with self.assertRaises(ValueError):
            tasks.task_parameters("mdm-directions", 90)
        with self.assertRaises(ValueError):
            tasks.task_parameters("mdm-directions", -1)
        with self.assertRaises(ValueError):
            tasks.task_count("unknown")

    def test_file_names_spell_out_the_parameters(self):
        margin = {"subject": 2, "split_seed": 7, "minimum_margin": 0.05}
        cases = (
            ("spdnet-directions", {"subject": 3, "split_seed": 4, "network_seed": 42},
             "subject-03_split-04_network-seed-42.csv"),
            ("mdm-minimum-margin", margin, "subject-02_split-07_minimum-margin-0.05.csv"),
            ("mdm-minimum-margin", {**margin, "minimum_margin": 0.0},
             "subject-02_split-07_minimum-margin-0.csv"),
            ("mdm-minimum-margin-budget", {**margin, "minimum_margin": 0.25, "budget_multiplier": 5},
             "subject-02_split-07_minimum-margin-0.25_budget-multiplier-05.csv"),
            ("mdm-minimal-rank", tasks.task_parameters("mdm-minimal-rank", 95),
             "minimum-margin-0.1_subject-01_split-05.csv"),
            ("lee2019-mi-causal-alignment",
             {"model_training": "within_recentred", "test_subject": 3, "network_seed": 42},
             "model-within-recentred_test-subject-03_network-seed-42.csv"),
        )
        for job, parameters, name in cases:
            with self.subTest(name=name):
                self.assertEqual(tasks.result_file_name(job, parameters), name)

    def test_task_index_comes_from_the_argument_or_slurm(self):
        self.assertEqual(tasks.resolve_task_index(7), 7)
        with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "12"}):
            self.assertEqual(tasks.resolve_task_index(None), 12)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                tasks.resolve_task_index(None)

    def test_pending_tasks_skip_existing_results(self):
        with scratch_directory() as directory:
            path = tasks.result_path(directory, "leave-one-subject-out", 4)
            path.parent.mkdir(parents=True)
            path.write_text("done\n")
            pending = tasks.pending_tasks(directory, "leave-one-subject-out")
            self.assertEqual(len(pending), 26)
            self.assertNotIn(4, pending)


if __name__ == "__main__":
    unittest.main()
