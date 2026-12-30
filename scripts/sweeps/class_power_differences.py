"""Batch 17: power difference between the two classes at each electrode, from the trials only (no model).

Usage, from the repository root, with the covariance files in ``SWEEP_DATA``::

    python -m scripts.sweeps.class_power_differences [--output-directory results/sweeps]

One table, ``class_power_differences.csv``: for each class pair of
BNCI2014_001, subject and electrode, the mean power in dB over the trials of
the first class minus the mean over the trials of the second class. The order
of the classes is that of `explanation_check_rows.PAIR_CONTRASTS`. All the
trials of the two sessions count.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import common, datasets
from scripts.sweeps.explanation_check_rows import class_power_difference, contrast_pair

PAIR_DATASETS = ("BNCI2014_001", "BNCI2014_001-right-hand-feet", "BNCI2014_001-left-hand-feet")
TABLE = "class_power_differences.csv"


def dataset_rows(data: dict, dataset: str) -> list[dict]:
    """One row per subject and electrode of one covariance file."""
    datasets.check_dataset(data, dataset)
    names = [str(name) for name in data["channel_names"]]
    rows = []
    for subject in datasets.settings(dataset).subjects:
        covariances, labels = common.subject_trials(data, subject)
        pair = contrast_pair(np.unique(labels))
        difference = class_power_difference(covariances, labels, pair)
        first_trials, second_trials = (int(np.sum(labels == name)) for name in pair)
        for electrode, value in zip(names, difference):
            rows.append({"dataset": dataset, "subject": subject, "first_class": pair[0],
                         "second_class": pair[1], "first_trials": first_trials,
                         "second_trials": second_trials, "electrode": electrode, "difference_db": value})
    return rows


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    rows = []
    for dataset in PAIR_DATASETS:
        data = common.load_covariances(datasets.default_covariance_path(dataset))
        rows.extend(dataset_rows(data, dataset))
    path = Path(options.output_directory, TABLE)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.8g")
    row_count = len(rows)
    print(f"written {path} ({row_count} rows)")


if __name__ == "__main__":
    main()
