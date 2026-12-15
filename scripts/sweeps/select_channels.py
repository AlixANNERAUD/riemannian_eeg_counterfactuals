"""Covariances of a subset of electrodes, from the covariances of all the electrodes (batch 13).

The sweeps compute the sample covariance of each trial (estimator ``scm``,
`utilities.covariances.compute_covariances`) on signals that are not
re-referenced. Each entry of a sample covariance depends only on the signals
of its two electrodes, so the covariance of a subset of electrodes is the
principal submatrix of the covariance of all the electrodes, with the rows and
the columns of the subset. This module writes these submatrices, so that the
raw files are not downloaded again.

Three actions, from the repository root:

1. ``--input FILE [FILE ...] --subject-directory DIRECTORY``: for each
   subject of the input files (merged covariance files or subject files of
   `scripts.sweeps.prepare_covariances`), write the subject file
   ``DIRECTORY/subject-XX.npz`` with the electrodes of the dataset
   (``channels`` of `scripts.sweeps.datasets`), in their order. A subject that
   already has a file is skipped. ``--subjects`` keeps only these subjects.
   The file gets the array ``origin``, the name of its input file.
2. ``--report OUTPUT --subject-directory DIRECTORY``: one row per subject
   file of the selected subjects (default: ``all_subjects`` of the dataset):
   trials, trials with a flat electrode among the electrodes of the file
   (`datasets.flat_electrode_trials`), smallest eigenvalue, median electrode
   variance, the exclusion by the flat electrode rule, the exclusion of the
   subject in the source dataset, and the origin of the file
   (``computed from the epochs`` for a file of `prepare_covariances`).
3. ``--compare FIRST SECOND``: compare the covariances of two subject files
   of the same subject (for example a submatrix and the covariances computed
   again from the epochs), after a check that the trials are the same.

The merge of the subject files into one covariance file is the merge of
`prepare_covariances` (``--merge-subject-files``), which records the dataset
name of the subset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import datasets, prepare_covariances

TRIAL_ARRAYS = ("labels", "subjects", "sessions", "runs", "event_samples")
COMPUTED_ORIGIN = "computed from the epochs"


def submatrices(covariances, indices) -> np.ndarray:
    """Principal submatrices of a stack of matrices, rows and columns ``indices`` in this order."""
    matrices = np.asarray(covariances)
    rows = matrices[:, indices, :]
    return rows[:, :, indices]


def subject_subset(arrays: dict, channel_names, channels, subject: int) -> dict:
    """Arrays of one subject with the electrodes ``channels`` only."""
    mask = np.asarray(arrays["subjects"]) == subject
    if not mask.any():
        raise ValueError(f"subject {subject} is absent from the input")
    indices = prepare_covariances.channel_indices(channel_names, channels)
    selected = {name: np.asarray(arrays[name])[mask] for name in prepare_covariances.ARRAY_NAMES}
    selected["covariances"] = submatrices(selected["covariances"], indices)
    selected["channel_names"] = np.asarray(channels, dtype=str)
    return selected


def read_input(path) -> tuple[dict, list]:
    """Arrays and channel names of a merged covariance file or of a subject file."""
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in prepare_covariances.ARRAY_NAMES}
        channel_names = [str(name) for name in archive["channel_names"]]
    return arrays, channel_names


def write_subsets(dataset: str, inputs, directory, subjects=None) -> list[int]:
    """Write the subject files of the subset; return the subjects written."""
    settings = datasets.settings(dataset)
    if not settings.channels:
        raise ValueError(f"the dataset {dataset} is not a subset of electrodes")
    written = []
    for path in inputs:
        arrays, channel_names = read_input(path)
        found = np.unique(arrays["subjects"])
        for subject in found:
            subject = int(subject)
            if subjects is not None and subject not in subjects:
                continue
            output = prepare_covariances.subject_file(directory, subject)
            if output.exists():
                print(f"{output} already exists, nothing to do")
                continue
            selected = subject_subset(arrays, channel_names, settings.channels, subject)
            selected["origin"] = np.asarray(Path(path).name, dtype=str)
            prepare_covariances.write_arrays(output, selected)
            written.append(subject)
            print(f"written {output}")
    return written


def subject_row(dataset: str, subject: int, path) -> dict:
    """One row of the report: trials, flat electrodes, eigenvalues and exclusions of one subject file."""
    settings = datasets.settings(dataset)
    source = datasets.settings(settings.moabb_name)
    with np.load(path, allow_pickle=False) as archive:
        covariances = archive["covariances"]
        channel_count = len(archive["channel_names"])
        origin = COMPUTED_ORIGIN
        if "origin" in archive.files:
            origin = str(archive["origin"])
    flat = datasets.flat_electrode_trials(covariances)
    eigenvalues = np.linalg.eigvalsh(covariances)
    variances = np.diagonal(covariances, axis1=-2, axis2=-1)
    flat_trials = int(flat.sum())
    return {
        "dataset": dataset,
        "subject": subject,
        "channels": channel_count,
        "trials": len(covariances),
        "flat_electrode_trials": flat_trials,
        "smallest_eigenvalue": float(eigenvalues.min()),
        "median_electrode_variance": float(np.median(variances)),
        "excluded_by_flat_electrode_rule": flat_trials > 0,
        "excluded_in_source_dataset": subject in source.excluded_subjects,
        "origin": origin,
    }


def report(dataset: str, directory, subjects) -> pd.DataFrame:
    """One row per subject file of ``subjects`` (`subject_row`)."""
    rows = []
    for subject in subjects:
        path = prepare_covariances.subject_file(directory, subject)
        rows.append(subject_row(dataset, subject, path))
    return pd.DataFrame(rows)


def compare(first_path, second_path) -> dict:
    """Largest absolute and relative difference between the covariances of two subject files.

    The relative difference of a trial is the largest absolute difference
    divided by the largest absolute entry of the first matrix.
    """
    first, first_names = read_input(first_path)
    second, second_names = read_input(second_path)
    if first_names != second_names:
        raise ValueError("the two files have different channels")
    for name in TRIAL_ARRAYS:
        if not np.array_equal(first[name], second[name]):
            raise ValueError(f"the two files have different {name}")
    difference = np.abs(first["covariances"] - second["covariances"])
    largest_difference = difference.max(axis=(1, 2))
    scale = np.abs(first["covariances"]).max(axis=(1, 2))
    relative = largest_difference / scale
    return {"trials": len(difference), "channels": len(first_names),
            "largest_absolute_difference": float(largest_difference.max()),
            "largest_relative_difference": float(relative.max())}


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=None, choices=sorted(datasets.DATASETS))
    parser.add_argument("--input", nargs="+", default=None, help="covariance files of all the electrodes")
    parser.add_argument("--subject-directory", default=None)
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--report", default=None, metavar="OUTPUT", help="write the subject report to OUTPUT")
    parser.add_argument("--compare", nargs=2, default=None, metavar=("FIRST", "SECOND"))
    options = parser.parse_args(arguments)

    if options.compare is not None:
        result = compare(*options.compare)
        print(" ".join(f"{name}={value}" for name, value in result.items()))
        return
    if options.dataset is None or options.subject_directory is None:
        parser.error("--dataset and --subject-directory are required")
    if options.input is not None:
        written = write_subsets(options.dataset, options.input, options.subject_directory, options.subjects)
        count = len(written)
        print(f"{count} subject files written")
    if options.report is not None:
        subjects = options.subjects
        if subjects is None:
            subjects = datasets.settings(options.dataset).all_subjects
        table = report(options.dataset, options.subject_directory, subjects)
        table.to_csv(options.report, index=False, float_format="%.8g")
        excluded = table.loc[table["excluded_by_flat_electrode_rule"], "subject"].tolist()
        print(f"written {options.report}; subjects excluded by the flat electrode rule: {excluded}")


if __name__ == "__main__":
    main()
