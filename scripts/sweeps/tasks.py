"""Task grids of the sweep jobs and the mapping from a task index to its parameters.

A task index is a position in the Cartesian product of the parameter values of
a job, in the order of `JOBS[job]["parameters"]` (the last parameter changes
fastest). The result file of a task has a name built from its parameters, so a
runner can skip the tasks that already have a result.

Command-line use (inside the repository root)::

    python -m scripts.sweeps.tasks count mdm-directions
    python -m scripts.sweeps.tasks pending mdm-directions --results-directory RESULTS
    python -m scripts.sweeps.tasks describe mdm-directions
    python -m scripts.sweeps.tasks module mdm-directions
    python -m scripts.sweeps.tasks dataset lee2019-mi-causal-alignment
"""

from __future__ import annotations

import argparse
import itertools
import os
from pathlib import Path

from scripts.sweeps import datasets

SUBJECTS = datasets.settings(datasets.DEFAULT_DATASET).subjects
LEE2019_MI_SUBJECTS = datasets.settings("Lee2019_MI").subjects
CHO2017_SUBJECTS = datasets.settings("Cho2017").subjects
LEE2019_MI_SENSORIMOTOR20_SUBJECTS = datasets.settings("Lee2019_MI-sensorimotor20").subjects
LEE2019_MI_BATCH_11_SUBJECTS = datasets.settings("Lee2019_MI-sensorimotor20-batch-11-subjects").subjects
CHO2017_SENSORIMOTOR20_SUBJECTS = datasets.settings("Cho2017-sensorimotor20").subjects
LEE2019_MI_CONTROL20_SUBJECTS = datasets.settings("Lee2019_MI-control20").subjects
LEE2019_MI_CONTROL20_BATCH_11_SUBJECTS = datasets.settings("Lee2019_MI-control20-batch-11-subjects").subjects
CHO2017_CONTROL20_SUBJECTS = datasets.settings("Cho2017-control20").subjects
CAUSAL_ALIGNMENT_MODELS = ("raw", "recentred", "rotated", "within", "within_recentred")

# A job without a "dataset" key uses BNCI2014_001. A job of another dataset
# reuses the module of a BNCI2014_001 job; its task gets the job name with
# ``--job`` (see `scripts.sweeps.common.parse_task_arguments`).
#
# The notebooks use the network seed 42 (`SEED` in notebooks 06 and 07). Each
# list starts with it, so the first seed reproduces the notebooks.
JOBS = {
    "mdm-directions": {
        "module": "scripts.sweeps.mdm_directions",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10))},
    },
    "spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "parameters": {"subject": SUBJECTS, "fold": (0, 1, 2), "network_seed": (42, 0, 1, 2, 3)},
    },
    "spdnet-directions": {
        "module": "scripts.sweeps.spdnet_directions",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    "leave-one-subject-out": {
        "module": "scripts.sweeps.leave_one_subject_out",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    # Batch 2.
    "leave-one-subject-out-recentred": {
        "module": "scripts.sweeps.leave_one_subject_out_recentred",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "spdnet-rank-two": {
        "module": "scripts.sweeps.spdnet_rank_two",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    "spdnet-axis-optimisation": {
        "module": "scripts.sweeps.spdnet_axis_optimisation",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    "mdm-minimum-margin": {
        "module": "scripts.sweeps.mdm_minimum_margin",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10)),
                       "minimum_margin": (0.0, 0.05, 0.1, 0.25, 0.5)},
    },
    # Batch 3.
    "unbalanced-recentring": {
        "module": "scripts.sweeps.unbalanced_recentring",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "procrustes-alignment": {
        "module": "scripts.sweeps.procrustes_alignment",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "cross-subject-axes-spdnet": {
        "module": "scripts.sweeps.cross_subject_axes_spdnet",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "cross-subject-axes-mdm": {
        "module": "scripts.sweeps.cross_subject_axes_mdm",
        "parameters": {"test_subject": SUBJECTS},
    },
    "mdm-minimum-margin-budget": {
        "module": "scripts.sweeps.mdm_minimum_margin_budget",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10)),
                       "minimum_margin": (0.1, 0.25, 0.5), "budget_multiplier": (1, 2, 3, 5)},
    },
    # Control of the batch 3 review.
    "within-subject-recentred": {
        "module": "scripts.sweeps.within_subject_recentred",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    # Batch 4.
    "mdm-margin-limit": {
        "module": "scripts.sweeps.mdm_margin_limit",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10))},
    },
    "procrustes-alignment-riemann": {
        "module": "scripts.sweeps.procrustes_alignment_riemann",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "spdnet-margin-limit": {
        "module": "scripts.sweeps.spdnet_margin_limit",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    # Batch 5. The minimum margin is the first parameter, so the tasks of
    # kappa = 0 come first in the task order and start first.
    "mdm-minimal-rank": {
        "module": "scripts.sweeps.mdm_minimal_rank",
        "parameters": {"minimum_margin": (0.0, 0.1), "subject": SUBJECTS, "split_seed": tuple(range(10))},
    },
    "spdnet-minimal-rank": {
        "module": "scripts.sweeps.spdnet_minimal_rank",
        "parameters": {"minimum_margin": (0.0, 0.1), "subject": SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    # Batch 6: same grids as jobs 1 and 3.
    "mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10))},
    },
    "spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    # Batch 7.
    "causal-alignment": {
        "module": "scripts.sweeps.causal_alignment",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    # Batch 9: batch 7 and the sliding windows, same grid.
    "causal-alignment-window": {
        "module": "scripts.sweeps.causal_alignment_window",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    # Batch 10: batch 7, the sliding windows and a late block, same grid.
    "causal-alignment-late-block": {
        "module": "scripts.sweeps.causal_alignment_late_block",
        "parameters": {"test_subject": SUBJECTS, "network_seed": (42, 0, 1)},
    },
    # Batch 8: same grids as jobs 8 (kappa = 0) and 7.
    "mdm-rank-two-optimisation": {
        "module": "scripts.sweeps.mdm_rank_two_optimisation",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(10))},
    },
    "spdnet-rank-two-optimisation": {
        "module": "scripts.sweeps.spdnet_rank_two_optimisation",
        "parameters": {"subject": SUBJECTS, "split_seed": tuple(range(5)), "network_seed": (42, 0, 1)},
    },
    # Batch 11: replication on Lee2019_MI. Same protocols as jobs 2 and 19. The
    # causal alignment task trains one model only (``model_training``), so that
    # each task of 47 training subjects stays under the time limit of a job.
    "lee2019-mi-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Lee2019_MI",
        "parameters": {"subject": LEE2019_MI_SUBJECTS, "fold": (0, 1, 2), "network_seed": (42, 0, 1, 2, 3)},
    },
    "lee2019-mi-causal-alignment": {
        "module": "scripts.sweeps.causal_alignment",
        "dataset": "Lee2019_MI",
        "parameters": {"model_training": CAUSAL_ALIGNMENT_MODELS, "test_subject": LEE2019_MI_SUBJECTS,
                       "network_seed": (42, 0, 1)},
    },
    # Batch 12: electrode maps and rank-one counterfactuals of jobs 20 and 21 on
    # Lee2019_MI and Cho2017, with the splits, network seeds and trials of BNCI2014_001.
    "lee2019-mi-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Lee2019_MI",
        "parameters": {"subject": LEE2019_MI_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "lee2019-mi-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Lee2019_MI",
        "parameters": {"subject": LEE2019_MI_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    "cho2017-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Cho2017",
        "parameters": {"subject": CHO2017_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "cho2017-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Cho2017",
        "parameters": {"subject": CHO2017_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    # Batch 13: the 20 sensorimotor electrodes of Lee2019_MI and Cho2017, with the
    # protocols, splits and network seeds of batches 11 and 12. The cross-validation
    # of Cho2017 with all its electrodes is the reference of the paired comparisons.
    "lee2019-mi-sensorimotor20-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Lee2019_MI-sensorimotor20",
        "parameters": {"subject": LEE2019_MI_SENSORIMOTOR20_SUBJECTS, "fold": (0, 1, 2),
                       "network_seed": (42, 0, 1, 2, 3)},
    },
    "lee2019-mi-sensorimotor20-causal-alignment": {
        "module": "scripts.sweeps.causal_alignment",
        "dataset": "Lee2019_MI-sensorimotor20",
        "parameters": {"model_training": CAUSAL_ALIGNMENT_MODELS,
                       "test_subject": LEE2019_MI_SENSORIMOTOR20_SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment": {
        "module": "scripts.sweeps.causal_alignment",
        "dataset": "Lee2019_MI-sensorimotor20-batch-11-subjects",
        "parameters": {"model_training": CAUSAL_ALIGNMENT_MODELS,
                       "test_subject": LEE2019_MI_BATCH_11_SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "lee2019-mi-sensorimotor20-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Lee2019_MI-sensorimotor20",
        "parameters": {"subject": LEE2019_MI_SENSORIMOTOR20_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "lee2019-mi-sensorimotor20-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Lee2019_MI-sensorimotor20",
        "parameters": {"subject": LEE2019_MI_SENSORIMOTOR20_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    "cho2017-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Cho2017",
        "parameters": {"subject": CHO2017_SUBJECTS, "fold": (0, 1, 2), "network_seed": (42, 0, 1, 2, 3)},
    },
    "cho2017-sensorimotor20-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Cho2017-sensorimotor20",
        "parameters": {"subject": CHO2017_SENSORIMOTOR20_SUBJECTS, "fold": (0, 1, 2),
                       "network_seed": (42, 0, 1, 2, 3)},
    },
    "cho2017-sensorimotor20-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Cho2017-sensorimotor20",
        "parameters": {"subject": CHO2017_SENSORIMOTOR20_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "cho2017-sensorimotor20-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Cho2017-sensorimotor20",
        "parameters": {"subject": CHO2017_SENSORIMOTOR20_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    # Batch 14: the control montage of 20 electrodes away from the motor cortex, with the
    # protocols, splits and network seeds of batch 13. The causal alignment runs on the
    # subjects of batch 11 only.
    "lee2019-mi-control20-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Lee2019_MI-control20",
        "parameters": {"subject": LEE2019_MI_CONTROL20_SUBJECTS, "fold": (0, 1, 2),
                       "network_seed": (42, 0, 1, 2, 3)},
    },
    "lee2019-mi-control20-batch-11-subjects-causal-alignment": {
        "module": "scripts.sweeps.causal_alignment",
        "dataset": "Lee2019_MI-control20-batch-11-subjects",
        "parameters": {"model_training": CAUSAL_ALIGNMENT_MODELS,
                       "test_subject": LEE2019_MI_CONTROL20_BATCH_11_SUBJECTS, "network_seed": (42, 0, 1)},
    },
    "lee2019-mi-control20-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Lee2019_MI-control20",
        "parameters": {"subject": LEE2019_MI_CONTROL20_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "lee2019-mi-control20-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Lee2019_MI-control20",
        "parameters": {"subject": LEE2019_MI_CONTROL20_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
    "cho2017-control20-spdnet-cross-validation": {
        "module": "scripts.sweeps.spdnet_cross_validation",
        "dataset": "Cho2017-control20",
        "parameters": {"subject": CHO2017_CONTROL20_SUBJECTS, "fold": (0, 1, 2),
                       "network_seed": (42, 0, 1, 2, 3)},
    },
    "cho2017-control20-mdm-electrode-maps": {
        "module": "scripts.sweeps.mdm_electrode_maps",
        "dataset": "Cho2017-control20",
        "parameters": {"subject": CHO2017_CONTROL20_SUBJECTS, "split_seed": tuple(range(10))},
    },
    "cho2017-control20-spdnet-electrode-maps": {
        "module": "scripts.sweeps.spdnet_electrode_maps",
        "dataset": "Cho2017-control20",
        "parameters": {"subject": CHO2017_CONTROL20_SUBJECTS, "split_seed": tuple(range(5)),
                       "network_seed": (42, 0, 1)},
    },
}

# Batch 15: explanation checks and electrode removal, with the splits and network seeds of
# the electrode-map jobs. BNCI2014_001 is the main dataset, Lee2019_MI and Cho2017 are
# replications. The two time windows of BNCI2014_001 test the effect of the visual cue.
_SPLIT_GRID = tuple(range(10))
_NETWORK_SPLIT_GRID = tuple(range(5))
for _prefix, _dataset in (("", datasets.DEFAULT_DATASET), ("early-window-", "BNCI2014_001-early-window"),
                          ("late-window-", "BNCI2014_001-late-window"), ("lee2019-mi-", "Lee2019_MI"),
                          ("cho2017-", "Cho2017")):
    _subjects = datasets.settings(_dataset).subjects
    JOBS[f"{_prefix}mdm-explanation-checks"] = {
        "module": "scripts.sweeps.mdm_explanation_checks",
        "dataset": _dataset,
        "parameters": {"subject": _subjects, "split_seed": _SPLIT_GRID},
    }
    JOBS[f"{_prefix}spdnet-explanation-checks"] = {
        "module": "scripts.sweeps.spdnet_explanation_checks",
        "dataset": _dataset,
        "parameters": {"subject": _subjects, "split_seed": _NETWORK_SPLIT_GRID, "network_seed": (42, 0, 1)},
    }
_REMOVAL_DATASETS = (("", datasets.DEFAULT_DATASET), ("lee2019-mi-", "Lee2019_MI"), ("cho2017-", "Cho2017"))
for _prefix, _dataset in _REMOVAL_DATASETS:
    JOBS[f"{_prefix}mdm-electrode-removal"] = {
        "module": "scripts.sweeps.mdm_electrode_removal",
        "dataset": _dataset,
        "parameters": {"subject": datasets.settings(_dataset).subjects, "split_seed": _SPLIT_GRID},
    }

_FILE_NAME_LABELS = {
    "subject": "subject",
    "test_subject": "test-subject",
    "split_seed": "split",
    "fold": "fold",
    "network_seed": "network-seed",
    "minimum_margin": "minimum-margin",
    "budget_multiplier": "budget-multiplier",
    "model_training": "model",
}


def _job(job: str) -> dict:
    if job not in JOBS:
        raise ValueError(f"unknown job {job!r}; expected one of {sorted(JOBS)}")
    return JOBS[job]


def job_dataset(job: str) -> str:
    """MOABB dataset of a job (BNCI2014_001 when the job does not name one)."""
    return _job(job).get("dataset", datasets.DEFAULT_DATASET)


def task_count(job: str) -> int:
    """Number of tasks of a job."""
    count = 1
    for values in _job(job)["parameters"].values():
        count *= len(values)
    return count


def all_tasks(job: str) -> list[dict]:
    """Parameters of every task of a job, in task-index order."""
    parameters = _job(job)["parameters"]
    names = list(parameters)
    return [dict(zip(names, values)) for values in itertools.product(*parameters.values())]


def task_parameters(job: str, index: int) -> dict:
    """Parameters of the task at position ``index`` (0-based)."""
    if not isinstance(index, int) or isinstance(index, bool):
        raise ValueError("task index must be an integer")
    count = task_count(job)
    if not 0 <= index < count:
        raise ValueError(f"task index {index} is out of range for job {job!r} ({count} tasks)")
    return all_tasks(job)[index]


def result_file_name(job: str, parameters: dict) -> str:
    """File name of the result of one task, for example ``subject-01_split-03.csv``."""
    expected = list(_job(job)["parameters"])
    if list(parameters) != expected:
        raise ValueError(f"expected parameters {expected}, got {list(parameters)}")
    parts = [f"{_FILE_NAME_LABELS[name]}-{_format_value(value)}" for name, value in parameters.items()]
    return "_".join(parts) + ".csv"


def _format_value(value) -> str:
    """Integers on two digits (``03``), other numbers in the shortest form (``0.05``), text with hyphens."""
    if isinstance(value, str):
        return value.replace("_", "-")
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:02d}"
    return f"{value:g}"


def result_path(results_directory, job: str, index: int) -> Path:
    """Path of the result file of one task: ``<results_directory>/<job>/<file name>``."""
    return Path(results_directory) / job / result_file_name(job, task_parameters(job, index))


def pending_tasks(results_directory, job: str) -> list[int]:
    """Indices of the tasks that have no result file yet."""
    return [
        index for index in range(task_count(job))
        if not result_path(results_directory, job, index).exists()
    ]


def resolve_task_index(argument: int | None) -> int:
    """Task index from the command line, or else from ``SLURM_ARRAY_TASK_ID``."""
    if argument is not None:
        return argument
    value = os.environ.get("SLURM_ARRAY_TASK_ID")
    if value is None:
        raise ValueError("give --task-index or set SLURM_ARRAY_TASK_ID")
    return int(value)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("count", "pending", "describe", "module", "dataset"))
    parser.add_argument("job", choices=sorted(JOBS))
    parser.add_argument("--results-directory", default="sweep-results")
    options = parser.parse_args(arguments)
    if options.action == "count":
        print(task_count(options.job))
    elif options.action == "pending":
        for index in pending_tasks(options.results_directory, options.job):
            print(index)
    elif options.action == "module":
        print(_job(options.job)["module"])
    elif options.action == "dataset":
        print(job_dataset(options.job))
    else:
        for index, parameters in enumerate(all_tasks(options.job)):
            print(index, parameters)


if __name__ == "__main__":
    main()
