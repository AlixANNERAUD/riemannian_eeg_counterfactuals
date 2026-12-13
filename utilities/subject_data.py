"""Load the BNCI2014_001 recordings as covariance matrices and split the trials.

Every notebook starts with the same steps: load the epochs of a subject,
estimate one covariance matrix per trial and split the trials into a training
part and a test part. The functions of this module do these steps once.
"""

from typing import NamedTuple

import numpy as np

from utilities.covariances import compute_covariances
from utilities.preprocessing import load_motor_imagery_epochs, split_stratified


class SubjectData(NamedTuple):
    """Trials of one subject. Row `i` of every field is the same trial.

    - `covariances`: array of shape (trials, electrodes, electrodes), in µV².
    - `labels`: class name of each trial, for example `'left_hand'`.
    - `metadata`: `DataFrame` with the columns `subject`, `session` and `run`.
    - `channel_names`: names of the electrodes, in the order of the matrices.
    - `info`: `mne.Info` of the epochs, with the position of each electrode.
    """

    covariances: np.ndarray
    labels: np.ndarray
    metadata: object
    channel_names: list
    info: object


class AllSubjectsData(NamedTuple):
    """Covariance matrices of several subjects, stacked in one array.

    `subjects[i]` is the subject of trial `i`.
    """

    covariances: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray


class ReferenceSplit(NamedTuple):
    """Stratified split of the trials of one subject (indices and the arrays they select)."""

    train_index: np.ndarray
    test_index: np.ndarray
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def _default_dataset():
    """Return the BNCI2014_001 dataset. MOABB is imported only when a dataset is needed."""
    from moabb.datasets import BNCI2014_001

    return BNCI2014_001()


def load_subject_data(subject: int, filter_band, events: dict, dataset=None) -> SubjectData:
    """Load the trials of one subject and estimate their covariance matrices.

    The function keeps the covariances and drops the raw signal, to save
    memory. `filter_band` is the pass band in Hz, for example `(7, 35)`.
    `events` maps a class name to its MOABB event code. `dataset` is a MOABB
    dataset. The default is BNCI2014_001.
    """
    if dataset is None:
        dataset = _default_dataset()
    epochs, labels, metadata = load_motor_imagery_epochs(
        dataset, subjects=[subject], filters=[filter_band], events=events
    )
    signal = epochs.get_data()
    covariances = compute_covariances(signal)
    channel_names = list(epochs.ch_names)
    return SubjectData(covariances, labels, metadata, channel_names, epochs.info)


def load_all_subjects(filter_band, events: dict, dataset=None) -> AllSubjectsData:
    """Load the covariance matrices of all subjects, one subject at a time.

    The machine of the project has little memory. The function loads one
    subject, keeps only its covariances and frees its signal before it loads
    the next subject.
    """
    if dataset is None:
        dataset = _default_dataset()
    covariance_blocks = []
    label_blocks = []
    subject_blocks = []
    for subject in dataset.subject_list:
        epochs, labels, _ = load_motor_imagery_epochs(
            dataset, subjects=[subject], filters=[filter_band], events=events
        )
        signal = epochs.get_data()
        covariance_blocks.append(compute_covariances(signal))
        label_blocks.append(labels)
        subject_blocks.append(np.full(len(labels), subject))
        del epochs, signal
    covariances = np.concatenate(covariance_blocks)
    labels = np.concatenate(label_blocks)
    subjects = np.concatenate(subject_blocks)
    return AllSubjectsData(covariances, labels, subjects)


def split_reference(trials, labels, test_size: float = 0.2, random_state: int = 0) -> ReferenceSplit:
    """Stratified split of the trials of one subject (see `split_stratified`).

    `trials` is an array with one row per trial, for example the covariance
    matrices or the signal.
    """
    train_index, test_index = split_stratified(labels, test_size=test_size, random_state=random_state)
    return ReferenceSplit(
        train_index=train_index,
        test_index=test_index,
        X_train=trials[train_index],
        X_test=trials[test_index],
        y_train=labels[train_index],
        y_test=labels[test_index],
    )
