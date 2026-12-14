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
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATASET = "BNCI2014_001"
DEFAULT_DATA_DIRECTORY = "sweep-data"


@dataclass(frozen=True)
class DatasetSettings:
    """Settings of one MOABB dataset in the sweeps."""

    name: str
    subjects: tuple[int, ...]
    sessions: tuple[str, str]
    covariance_file: str
    moabb_options: dict = field(default_factory=dict)


DATASETS = {
    "BNCI2014_001": DatasetSettings(
        name="BNCI2014_001",
        subjects=tuple(range(1, 10)),
        sessions=("0train", "1test"),
        covariance_file="covariances.npz",
    ),
    "Lee2019_MI": DatasetSettings(
        name="Lee2019_MI",
        subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-covariances.npz",
        moabb_options={"test_run": True},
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
