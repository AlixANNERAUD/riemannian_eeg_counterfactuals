"""Download a MOABB dataset, or compute the covariances of its subjects into one file.

Two separate steps, because the compute nodes may have no Internet access
(the compute nodes of Arctic can reach the download server of Lee2019_MI, so
`scripts/sweeps/slurm/prepare_subjects.sbatch` downloads in the job):

1. ``--download-only`` (login node): MOABB downloads the raw files, no processing.
2. without it (compute node): same loading as notebook 06 (7-35 Hz
   `FilterBankMotorImagery`, the two classes ``events`` of the dataset
   settings, one subject at a time),
   then one sample covariance per trial (`compute_covariances`, in µV²).

``--dataset`` selects the dataset (`scripts.sweeps.datasets`, default
BNCI2014_001). Without ``--subject-directory``, all subjects are computed in
memory and written to ``--output``. For a subset of electrodes (``channels``
of the dataset settings), the covariances are computed from the signals of
these electrodes only, in the order of ``channels``. For a time window
(``window`` of the dataset settings), they are computed from the samples of
the window only (`crop_window`), after the filter.

A large dataset (Lee2019_MI: about 610 MB per subject and session) can be
processed one subject at a time:

- ``--subject-directory DIRECTORY``: write one file per subject,
  ``DIRECTORY/subject-XX.npz``, and skip the subjects that already have a
  file;
- ``--delete-raw``: after a subject file is written, delete the raw files
  of that subject;
- ``--merge-subject-files DIRECTORY``: concatenate the subject files of the
  selected subjects, in subject order, into ``--output``.

The output file has the arrays ``covariances``, ``labels``, ``subjects``,
``sessions``, ``runs`` and ``channel_names`` (the BNCI2014_001 file of the
earlier batches has only these), and also ``dataset`` (dataset name) and
``event_samples`` (sample of the cue event of each trial, from the MOABB
epochs; it gives the order of the trials inside a run).

Set ``MNE_DATA`` to choose where MOABB stores the raw files.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

from scripts.sweeps import datasets
from scripts.sweeps.common import FILTER_BAND

ARRAY_NAMES = ("covariances", "labels", "subjects", "sessions", "runs", "event_samples")


def subject_file(directory, subject: int) -> Path:
    """File of one subject in a subject directory: ``subject-07.npz``."""
    return Path(directory) / f"subject-{subject:02d}.npz"


def channel_indices(names, channels) -> list[int]:
    """Positions of ``channels`` in ``names``, in the order of ``channels``."""
    names = [str(name) for name in names]
    missing = [channel for channel in channels if channel not in names]
    if missing:
        raise ValueError(f"the channels {missing} are absent from the data")
    return [names.index(channel) for channel in channels]


def crop_window(signals, sampling_rate: float, window) -> np.ndarray:
    """Samples of ``window`` (start, stop) in seconds from the epoch start.

    The window keeps ``round((stop - start) * sampling_rate)`` samples, without
    the sample at ``stop``. So two windows of the same duration have the same
    number of samples, and two adjacent windows share no sample.
    """
    start, stop = window
    first = round(start * sampling_rate)
    count = round((stop - start) * sampling_rate)
    if first < 0 or count < 2 or first + count > signals.shape[-1]:
        sample_count = signals.shape[-1]
        raise ValueError(f"the window {window} does not fit in {sample_count} samples")
    return signals[..., first:first + count]


def subject_arrays(dataset, subject: int, channels=(), window=(), events=datasets.HANDS) -> tuple[dict, list]:
    """Covariances and trial descriptions of one subject, and its channel names.

    ``channels`` keeps only these electrodes, in this order (empty: all the electrodes).
    ``window`` keeps only these seconds of the epoch (empty: the whole epoch).
    ``events`` has the MOABB names of the classes.
    """
    from utilities.covariances import compute_covariances
    from utilities.preprocessing import load_motor_imagery_epochs

    epochs, labels, metadata = load_motor_imagery_epochs(
        dataset, subjects=[subject], filters=[FILTER_BAND], events=list(events)
    )
    signals = epochs.get_data()
    if window:
        signals = crop_window(signals, epochs.info["sfreq"], window)
    channel_names = list(epochs.ch_names)
    if channels:
        indices = channel_indices(channel_names, channels)
        signals = signals[:, indices, :]
        channel_names = list(channels)
    arrays = {
        "covariances": compute_covariances(signals),
        # Fixed-width strings: object arrays would need pickle to be read back.
        "labels": np.asarray(labels, dtype=str),
        "subjects": np.full(len(labels), subject),
        "sessions": np.asarray(metadata["session"].astype(str), dtype=str),
        "runs": np.asarray(metadata["run"].astype(str), dtype=str),
        "event_samples": np.asarray(epochs.events[:, 0], dtype=np.int64),
    }
    del epochs, signals
    return arrays, channel_names


def trial_count_text(arrays: dict) -> str:
    """Number of trials of each session, run and class, for the log."""
    parts = []
    keys = zip(arrays["sessions"], arrays["runs"], arrays["labels"])
    key_array = np.array(list(keys), dtype=str)
    names, counts = np.unique(key_array, axis=0, return_counts=True)
    for (session, run, label), count in zip(names, counts):
        parts.append(f"{session}/{run}/{label}={count}")
    return " ".join(parts)


def merge_blocks(blocks: list[dict], channel_lists: list[list], dataset_name: str) -> dict:
    """One array per name, in the order of the blocks; every block must have the same channels."""
    if not blocks:
        raise ValueError("no subject to merge")
    channel_names = channel_lists[0]
    for block, channels in zip(blocks, channel_lists):
        if list(channels) != list(channel_names):
            subject = int(block["subjects"][0])
            raise RuntimeError(f"subject {subject} has different channels")
    merged = {name: np.concatenate([block[name] for block in blocks]) for name in ARRAY_NAMES}
    merged["channel_names"] = np.asarray(channel_names, dtype=str)
    merged["dataset"] = np.asarray(dataset_name, dtype=str)
    return merged


def write_arrays(path, arrays: dict) -> None:
    """Write the arrays to ``path``. The file appears only when it is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def read_subject_file(path) -> tuple[dict, list]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in ARRAY_NAMES}
        channel_names = [str(name) for name in archive["channel_names"]]
    return arrays, channel_names


def raw_paths(paths) -> list[Path]:
    """Paths of the raw files from `data_path`: one path (Cho2017) or a list of paths (Lee2019_MI)."""
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(path) for path in paths]


def delete_raw_files(dataset, subject: int) -> None:
    """Delete the raw files of one subject (the paths that MOABB gives for it)."""
    for path in raw_paths(dataset.data_path(subject)):
        path.unlink(missing_ok=True)
        print(f"deleted {path}")


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=datasets.DEFAULT_DATASET, choices=sorted(datasets.DATASETS))
    parser.add_argument("--subjects", type=int, nargs="+", default=None,
                        help="subjects to process (default: every subject of the dataset)")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", default=None,
                        help="covariance file (default: the file of the dataset in SWEEP_DATA)")
    parser.add_argument("--subject-directory", default=None,
                        help="write one file per subject in this directory")
    parser.add_argument("--delete-raw", action="store_true",
                        help="delete the raw files of a subject after its file is written")
    parser.add_argument("--merge-subject-files", default=None, metavar="DIRECTORY",
                        help="concatenate the subject files of DIRECTORY into --output")
    options = parser.parse_args(arguments)
    settings = datasets.settings(options.dataset)
    subjects = settings.subjects if options.subjects is None else tuple(options.subjects)
    output = options.output or datasets.default_covariance_path(options.dataset)

    if options.merge_subject_files is not None:
        blocks, channel_lists = [], []
        for subject in subjects:
            arrays, channel_names = read_subject_file(subject_file(options.merge_subject_files, subject))
            blocks.append(arrays)
            channel_lists.append(channel_names)
        write_arrays(output, merge_blocks(blocks, channel_lists, options.dataset))
        subject_count = len(blocks)
        print(f"written {output} ({subject_count} subjects)")
        return

    import mne

    mne.set_log_level("WARNING")
    warnings.filterwarnings("ignore", message="Montage name 'standard_1005'")
    dataset = datasets.moabb_dataset(options.dataset)
    if options.download_only:
        for subject in subjects:
            dataset.data_path(subject)
            print(f"subject {subject} downloaded")
        return

    blocks, channel_lists = [], []
    for subject in subjects:
        if options.subject_directory is not None:
            path = subject_file(options.subject_directory, subject)
            if path.exists():
                print(f"{path} already exists, nothing to do")
                continue
        arrays, channel_names = subject_arrays(dataset, subject, settings.channels, settings.window,
                                               settings.events)
        trial_count = len(arrays["labels"])
        channel_count = len(channel_names)
        counts = trial_count_text(arrays)
        flat_mask = datasets.flat_electrode_trials(arrays["covariances"])
        flat_trials = int(flat_mask.sum())
        print(f"subject {subject}: {trial_count} trials, {channel_count} channels, "
              f"{flat_trials} trials with a flat electrode; {counts}")
        if options.subject_directory is None:
            blocks.append(arrays)
            channel_lists.append(channel_names)
            continue
        write_arrays(path, {**arrays, "channel_names": np.asarray(channel_names, dtype=str)})
        print(f"written {path}")
        if options.delete_raw:
            delete_raw_files(dataset, subject)

    if options.subject_directory is None:
        write_arrays(output, merge_blocks(blocks, channel_lists, options.dataset))
        print(f"written {output}")


if __name__ == "__main__":
    main()
