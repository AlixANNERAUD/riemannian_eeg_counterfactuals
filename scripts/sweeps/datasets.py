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

Sensorimotor subsets (batch 13). A dataset can be a subset of the
electrodes of another dataset: ``source`` names the MOABB dataset, and
``channels`` lists the electrodes, in the order of the covariance file. The
three subsets keep the 20 sensorimotor electrodes of `SENSORIMOTOR20`, the
electrodes of the 20-channel view of Lee2019_MI (KU) in Ju et al., "Deep
Geodesic Canonical Correlation Analysis for Covariance-Based Neuroimaging
Data", ICLR 2024, appendix J.3.1. The paper writes the list as "FC-5/3/1/2/4/6,
C-5/3/1/z/2/4/5, and CP-5/3/1/z/2/4/6": C5 appears twice in the C row, and
the list has 20 electrodes only with C6, so the last C electrode is read as
C6. Lee2019_MI and Cho2017 both have these 20 names. The covariances are the
sample covariances (estimator ``scm``) of signals that are not re-referenced,
so the covariance of a subset is the principal submatrix of the covariance of
all the electrodes (`scripts.sweeps.select_channels`). The flat electrode rule
is evaluated again on the 20 electrodes (see results/sweeps/README.md, section
23). ``Lee2019_MI-sensorimotor20-batch-11-subjects`` has the same electrodes
and the 48 subjects of batch 11: its covariance file has only these subjects,
so its cross-subject models train on the same subjects as the models of batch
11.

Control montage (batch 14). `CONTROL20` has 20 electrodes away from the
motor cortex, so that the number of electrodes (20) is the same as in
`SENSORIMOTOR20` and only their position changes. The rule of
`scripts.sweeps.control_montage` selects them from the names and the
standard head positions only (see results/sweeps/README.md, section 24).
The three datasets of the control montage are built as the sensorimotor
subsets: ``Lee2019_MI-control20`` (the subjects that pass the flat electrode
rule on the 20 control electrodes), ``Lee2019_MI-control20-batch-11-subjects``
(the same electrodes and the subjects of batch 11 that pass the rule) and
``Cho2017-control20``.

Time windows (batch 15). A dataset can also keep a part of the epoch of its
source: ``window`` is (start, stop) in seconds from the epoch start. The epoch
of BNCI2014_001 starts at the cue onset (MOABB ``interval=[2, 6]``, cue at
t = 2 s of the trial). `scripts.sweeps.prepare_covariances.crop_window` cuts
the filtered epochs, so both windows have the same number of samples and share
no sample (see results/sweeps/README.md, section 25).

Class pairs (batch 17). ``events`` names the two classes of the trials. Every
dataset has the left hand and the right hand, except the two datasets of
BNCI2014_001 that pair one hand with the feet (see results/sweeps/README.md,
section 27).

Simulated sources (batch 18). ``BNCI2014_001-simulated-sources`` has its own
preparation (`scripts.sweeps.simulated_sources`): the file holds the trials of
the two hands and a simulated oscillation (see results/sweeps/README.md,
section 28).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATASET = "BNCI2014_001"
DEFAULT_DATA_DIRECTORY = "sweep-data"
HANDS = ("left_hand", "right_hand")
# Variance of a flat electrode, in µV² (the variance of an EEG electrode is
# above 1 µV² in the trials of BNCI2014_001 and Lee2019_MI).
FLAT_VARIANCE = 1e-6
LEE2019_MI_EXCLUSION = "at least one trial has a flat electrode (see results/sweeps/README.md, section 21)"
CHO2017_EXCLUSION = "at least one trial has a flat electrode (see results/sweeps/README.md, section 22)"
# Subjects of Cho2017 excluded by the rule above. The preparation of batch 12 found no trial
# with a flat electrode in the 52 subjects (smallest eigenvalue of a covariance: 12 µV²).
CHO2017_EXCLUDED = ()
# Electrodes of the sensorimotor subsets (batch 13), in the order of the paper of Ju et al. (2024).
SENSORIMOTOR20 = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)
LEE2019_MI_BATCH_11_EXCLUDED = (12, 27, 30, 48, 50, 51)
SENSORIMOTOR20_EXCLUSION = ("at least one trial has a flat electrode among the 20 electrodes "
                            "(see results/sweeps/README.md, section 23)")
BATCH_11_EXCLUSION = "excluded in batch 11 (see results/sweeps/README.md, section 21)"
# Subjects excluded by the flat electrode rule on the 20 electrodes of `SENSORIMOTOR20`. The
# preparation of batch 13 found no trial with a flat electrode among the 20 electrodes in the 54
# subjects of Lee2019_MI (smallest eigenvalue of a covariance: 0.051 µV²) and the 52 subjects of
# Cho2017 (48 µV²), so no subject is excluded.
LEE2019_MI_SENSORIMOTOR20_EXCLUDED = ()
CHO2017_SENSORIMOTOR20_EXCLUDED = ()
# Electrodes of the control montage (batch 14): `scripts.sweeps.control_montage.select`, by row
# (Fp, AF, F, P, PO, O) and from left to right.
CONTROL20 = (
    "Fp1", "Fp2",
    "AF7", "AF3", "AF4", "AF8",
    "F7", "Fz", "F8",
    "P7", "P1", "Pz", "P2", "P8",
    "PO3", "POz", "PO4",
    "O1", "Oz", "O2",
)
CONTROL20_EXCLUSION = ("at least one trial has a flat electrode among the 20 control electrodes "
                       "(see results/sweeps/README.md, section 24)")
# Subjects excluded by the flat electrode rule on the 20 electrodes of `CONTROL20`. The preparation
# of batch 14 found one trial of subject 48 of Lee2019_MI with a flat AF7 (also excluded in batch
# 11), and no other trial with a flat electrode among the 20 electrodes in the 54 subjects of
# Lee2019_MI and the 52 subjects of Cho2017.
LEE2019_MI_CONTROL20_EXCLUDED = (48,)
CHO2017_CONTROL20_EXCLUDED = ()


def batch_11_control20_exclusions() -> dict:
    """Exclusions of the Lee2019_MI control montage restricted to the 48 subjects of batch 11."""
    excluded = {subject: BATCH_11_EXCLUSION for subject in LEE2019_MI_BATCH_11_EXCLUDED}
    for subject in LEE2019_MI_CONTROL20_EXCLUDED:
        if subject not in excluded:
            excluded[subject] = CONTROL20_EXCLUSION
    return excluded


@dataclass(frozen=True)
class DatasetSettings:
    """Settings of one MOABB dataset in the sweeps.

    ``excluded_subjects`` maps a subject of ``all_subjects`` to the reason of
    its exclusion. The task grids use ``subjects``, the other subjects.
    ``sessions`` has one name per session; the causal alignment needs two.
    ``file_prefix`` starts the names of the merged tables of the dataset.
    ``source`` is the name of the MOABB dataset class when it is not
    ``name``, and ``channels`` the electrodes of a subset (empty: all the
    electrodes of the MOABB dataset). ``window`` is the part of the epoch in
    seconds, (start, stop) (empty: the whole epoch). ``events`` has the
    MOABB names of the two classes.
    """

    name: str
    all_subjects: tuple[int, ...]
    sessions: tuple[str, ...]
    covariance_file: str
    moabb_options: dict = field(default_factory=dict)
    excluded_subjects: dict = field(default_factory=dict)
    file_prefix: str = ""
    source: str = ""
    channels: tuple[str, ...] = ()
    window: tuple[float, ...] = ()
    events: tuple[str, str] = HANDS

    @property
    def subjects(self) -> tuple[int, ...]:
        """Subjects of the task grids: ``all_subjects`` without ``excluded_subjects``."""
        return tuple(subject for subject in self.all_subjects if subject not in self.excluded_subjects)

    @property
    def moabb_name(self) -> str:
        """Name of the MOABB dataset class."""
        if self.source:
            return self.source
        return self.name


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
        excluded_subjects={subject: LEE2019_MI_EXCLUSION for subject in LEE2019_MI_BATCH_11_EXCLUDED},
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
    "Lee2019_MI-sensorimotor20": DatasetSettings(
        name="Lee2019_MI-sensorimotor20",
        all_subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-sensorimotor20-covariances.npz",
        moabb_options={"test_run": True},
        excluded_subjects={subject: SENSORIMOTOR20_EXCLUSION
                           for subject in LEE2019_MI_SENSORIMOTOR20_EXCLUDED},
        file_prefix="lee2019_mi_sensorimotor20",
        source="Lee2019_MI",
        channels=SENSORIMOTOR20,
    ),
    "Lee2019_MI-sensorimotor20-batch-11-subjects": DatasetSettings(
        name="Lee2019_MI-sensorimotor20-batch-11-subjects",
        all_subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-sensorimotor20-batch-11-subjects-covariances.npz",
        moabb_options={"test_run": True},
        excluded_subjects={subject: BATCH_11_EXCLUSION for subject in LEE2019_MI_BATCH_11_EXCLUDED},
        file_prefix="lee2019_mi_sensorimotor20_batch_11_subjects",
        source="Lee2019_MI",
        channels=SENSORIMOTOR20,
    ),
    "Cho2017-sensorimotor20": DatasetSettings(
        name="Cho2017-sensorimotor20",
        all_subjects=tuple(range(1, 53)),
        sessions=("0",),
        covariance_file="cho2017-sensorimotor20-covariances.npz",
        excluded_subjects={subject: SENSORIMOTOR20_EXCLUSION for subject in CHO2017_SENSORIMOTOR20_EXCLUDED},
        file_prefix="cho2017_sensorimotor20",
        source="Cho2017",
        channels=SENSORIMOTOR20,
    ),
    "Lee2019_MI-control20": DatasetSettings(
        name="Lee2019_MI-control20",
        all_subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-control20-covariances.npz",
        moabb_options={"test_run": True},
        excluded_subjects={subject: CONTROL20_EXCLUSION for subject in LEE2019_MI_CONTROL20_EXCLUDED},
        file_prefix="lee2019_mi_control20",
        source="Lee2019_MI",
        channels=CONTROL20,
    ),
    "Lee2019_MI-control20-batch-11-subjects": DatasetSettings(
        name="Lee2019_MI-control20-batch-11-subjects",
        all_subjects=tuple(range(1, 55)),
        sessions=("1", "2"),
        covariance_file="lee2019-mi-control20-batch-11-subjects-covariances.npz",
        moabb_options={"test_run": True},
        excluded_subjects=batch_11_control20_exclusions(),
        file_prefix="lee2019_mi_control20_batch_11_subjects",
        source="Lee2019_MI",
        channels=CONTROL20,
    ),
    "Cho2017-control20": DatasetSettings(
        name="Cho2017-control20",
        all_subjects=tuple(range(1, 53)),
        sessions=("0",),
        covariance_file="cho2017-control20-covariances.npz",
        excluded_subjects={subject: CONTROL20_EXCLUSION for subject in CHO2017_CONTROL20_EXCLUDED},
        file_prefix="cho2017_control20",
        source="Cho2017",
        channels=CONTROL20,
    ),
}

# Batch 15: the arrow cue of BNCI2014_001 is on the screen from 0 to 1.25 s of the epoch.
for _name, _window in (("early", (0.0, 2.0)), ("late", (2.0, 4.0))):
    DATASETS[f"BNCI2014_001-{_name}-window"] = DatasetSettings(
        name=f"BNCI2014_001-{_name}-window",
        all_subjects=tuple(range(1, 10)),
        sessions=("0train", "1test"),
        covariance_file=f"bnci2014-001-{_name}-window-covariances.npz",
        file_prefix=f"bnci2014_001_{_name}_window",
        source="BNCI2014_001",
        window=_window,
    )

# Batch 17: one hand against the feet, with the trials of the two sessions of BNCI2014_001.
for _hand in HANDS:
    _hand_text = _hand.replace("_", "-")
    DATASETS[f"BNCI2014_001-{_hand_text}-feet"] = DatasetSettings(
        name=f"BNCI2014_001-{_hand_text}-feet",
        all_subjects=tuple(range(1, 10)),
        sessions=("0train", "1test"),
        covariance_file=f"bnci2014-001-{_hand_text}-feet-covariances.npz",
        file_prefix=f"bnci2014_001_{_hand}_feet",
        source="BNCI2014_001",
        events=(_hand, "feet"),
    )

# Batch 18: the trials of the two hands with a simulated source.
DATASETS["BNCI2014_001-simulated-sources"] = DatasetSettings(
    name="BNCI2014_001-simulated-sources",
    all_subjects=tuple(range(1, 10)),
    sessions=("0train", "1test"),
    covariance_file="bnci2014-001-simulated-sources.npz",
    file_prefix="simulated_sources",
    source="BNCI2014_001",
)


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
    dataset_class = getattr(moabb.datasets, dataset_settings.moabb_name)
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
