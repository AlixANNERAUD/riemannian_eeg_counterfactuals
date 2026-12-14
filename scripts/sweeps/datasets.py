"""MOABB datasets of the sweeps and their settings.

The sweeps first used only BNCI2014_001. A covariance file written by
`scripts.sweeps.prepare_covariances` now records the name of its dataset in
the array ``dataset``. A file without this array was written before the
change, and it holds BNCI2014_001.

Each dataset has:

- ``subjects``: the subjects of the task grids;
- ``sessions``: the session names of MOABB, in recording order. The first
  session is the calibration session of the causal alignment (job
  ``causal-alignment``), the second one is the test session;
- ``covariance_file``: the file name of its covariances in ``SWEEP_DATA``;
- ``moabb_options``: the keyword arguments of the MOABB dataset class.

Lee2019_MI. Each session (one day) has an offline run (``1train``, 100
trials) and an online run with feedback (``4test``, 100 trials). Both runs
have the cue labels in the original files (``y_dec``), so the sweeps load
both runs (``test_run=True``): 200 trials per session, offline run first.
Subjects 12, 27, 30, 48, 50 and 51 are excluded: at least one of their
trials has a flat electrode (variance below `FLAT_VARIANCE` in µV², the
signal is zero). The sample covariance of such a trial has rank 61. For
subjects 27, 30, 50 and 51, it is not positive definite, and the
preparation stops. For subjects 12 and 48, its smallest eigenvalue is
positive only through rounding (6e-16 and 2e-9 µV², against at least 0.03
for the other trials and 0.015 for BNCI2014_001), so these subjects are
excluded by the same rule.

Cho2017 (batch 12). 52 subjects, 64 EEG electrodes (Biosemi), one session
(``0``) of one run (``0``): 100 or 120 trials per class. MOABB gives the
electrodes names of the 10-10 system in a fixed order (the original files
have no names), so the electrode names need no mapping. One session means
that only the within-subject jobs (80/20 splits) can run on it, not the
causal alignment. The exclusion rule of Lee2019_MI (a flat electrode in at
least one trial) is applied before any result. It excludes no subject
(`CHO2017_EXCLUDED` is empty). MOABB 0.4 removed subjects 32, 46 and 49 from
its subject list without a reason in its code; MOABB 1.4 and later (the
project uses 1.7.2) keep all 52 subjects, and the sweeps apply only the
rule above (see results/sweeps/README.md, section 22).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATASET = "BNCI2014_001"
DEFAULT_DATA_DIRECTORY = "sweep-data"
# Variance of a flat electrode, in µV² (the variance of an EEG electrode is
# above 1 µV² in the trials of BNCI2014_001 and Lee2019_MI).
FLAT_VARIANCE = 1e-6
LEE2019_MI_EXCLUSION = "at least one trial has a flat electrode (see results/sweeps/README.md, section 21)"
CHO2017_EXCLUSION = "at least one trial has a flat electrode (see results/sweeps/README.md, section 22)"
# Subjects of Cho2017 excluded by the rule above. The preparation of batch 12 found no trial
# with a flat electrode in the 52 subjects (smallest eigenvalue of a covariance: 12 µV²).
CHO2017_EXCLUDED = ()


@dataclass(frozen=True)
class DatasetSettings:
    """Settings of one MOABB dataset in the sweeps.

    ``excluded_subjects`` maps a subject of ``all_subjects`` to the reason of
    its exclusion. The task grids use ``subjects``, the other subjects.
    ``sessions`` has one name per session; the causal alignment needs two.
    ``file_prefix`` starts the names of the merged tables of the dataset.
    """

    name: str
    all_subjects: tuple[int, ...]
    sessions: tuple[str, ...]
    covariance_file: str
    moabb_options: dict = field(default_factory=dict)
    excluded_subjects: dict = field(default_factory=dict)
    file_prefix: str = ""

    @property
    def subjects(self) -> tuple[int, ...]:
        """Subjects of the task grids: ``all_subjects`` without ``excluded_subjects``."""
        return tuple(subject for subject in self.all_subjects if subject not in self.excluded_subjects)


DATASETS = {
    "BNCI2014_001": DatasetSettings(
        name="BNCI2014_001",
        all_subjects=tuple(range(1, 10)),
        sessions=("0train", "1test"),
        covariance_file="covariances.npz",
    ),
    "Lee2019_MI": DatasetSettings(
        name="Lee2019_MI",
        all_subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-covariances.npz",
        moabb_options={"test_run": True},
        excluded_subjects={subject: LEE2019_MI_EXCLUSION for subject in (12, 27, 30, 48, 50, 51)},
        file_prefix="lee2019_mi",
    ),
    "Cho2017": DatasetSettings(
        name="Cho2017",
        all_subjects=tuple(range(1, 53)),
        sessions=("0",),
        covariance_file="cho2017-covariances.npz",
        excluded_subjects={subject: CHO2017_EXCLUSION for subject in CHO2017_EXCLUDED},
        file_prefix="cho2017",
    ),
}


def settings(name: str) -> DatasetSettings:
    """Settings of the dataset ``name``."""
    if name not in DATASETS:
        known = sorted(DATASETS)
        raise ValueError(f"unknown dataset {name!r}; expected one of {known}")
    return DATASETS[name]


def moabb_dataset(name: str):
    """MOABB object of the dataset ``name``. MOABB is imported only here."""
    import moabb.datasets

    dataset_settings = settings(name)
    dataset_class = getattr(moabb.datasets, dataset_settings.name)
    return dataset_class(**dataset_settings.moabb_options)


def default_covariance_path(name: str) -> str:
    """Covariance file of a dataset when the command line gives none.

    BNCI2014_001 keeps its earlier rule: ``SWEEP_COVARIANCES``, else
    ``sweep-data/covariances.npz``. The other datasets use their file name in
    ``SWEEP_DATA`` (default ``sweep-data``).
    """
    dataset_settings = settings(name)
    if name == DEFAULT_DATASET:
        default = str(Path(DEFAULT_DATA_DIRECTORY) / dataset_settings.covariance_file)
        return os.environ.get("SWEEP_COVARIANCES", default)
    directory = os.environ.get("SWEEP_DATA", DEFAULT_DATA_DIRECTORY)
    return str(Path(directory) / dataset_settings.covariance_file)


def dataset_of(data: dict) -> str:
    """Dataset name of a loaded covariance file (BNCI2014_001 when the file does not record it)."""
    if "dataset" not in data:
        return DEFAULT_DATASET
    value = np.asarray(data["dataset"])
    return str(value.reshape(-1)[0])


def check_dataset(data: dict, expected: str) -> None:
    """Stop when a covariance file holds another dataset than the one of the job."""
    found = dataset_of(data)
    if found != expected:
        raise ValueError(f"the covariance file holds {found}, but the job uses {expected}")


def flat_electrode_trials(covariances) -> np.ndarray:
    """Mask of the trials with at least one flat electrode (diagonal below `FLAT_VARIANCE`)."""
    variances = np.diagonal(np.asarray(covariances, dtype=float), axis1=-2, axis2=-1)
    return np.any(variances < FLAT_VARIANCE, axis=-1)


def leading_number(name) -> int:
    """Integer at the start of a MOABB session or run name: ``4test`` gives 4.

    MOABB requires that each session and run name starts with an integer
    that gives the recording order.
    """
    text = str(name)
    digits = ""
    for character in text:
        if not character.isdigit():
            break
        digits += character
    if not digits:
        raise ValueError(f"the name {text!r} does not start with an integer")
    return int(digits)
