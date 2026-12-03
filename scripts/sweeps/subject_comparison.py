"""Subject-level comparison of two variants of the Procrustes and the within-subject jobs.

The 3 network seeds of a left-out subject classify the same test trials, so
the 27 runs are not independent. The unit of this comparison is the subject:
the accuracy of a subject is the mean over the 3 network seeds (the MDM does
not depend on the seed). For two variants A and B, it reports for the 9
subjects (the 9 differences A - B):

- the mean difference, with and without a chosen subject (subject 7 by
  default: its within-subject model is near chance);
- the number of subjects with A better than B;
- a bootstrap 95 % interval of the mean difference over the subjects (the
  subjects are resampled with replacement, 10000 resamples, fixed seed);
- for reference, the number of runs with A better than B (27 runs for the
  SPDNet, 9 for the MDM).

Command line, from the repository root::

    python -m scripts.sweeps.subject_comparison --results-directory results/sweeps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("spdnet", "mdm")
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0


def read_runs(results_directory) -> pd.DataFrame:
    """Rows of the Procrustes job and of the within-subject control (the shared ``within_subject`` rows once)."""
    directory = Path(results_directory)
    procrustes = pd.read_csv(directory / "procrustes_alignment_runs.csv")
    control = pd.read_csv(directory / "within_subject_recentred_runs.csv")
    return pd.concat([procrustes, control[control["variant"] != "within_subject"]], ignore_index=True)


def subject_accuracy(runs: pd.DataFrame, model: str, variant: str) -> pd.Series:
    """Balanced accuracy of each test subject, mean over the network seeds."""
    selected = runs[runs["variant"] == variant]
    if selected.empty:
        raise ValueError(f"no row for the variant {variant!r}")
    return selected.groupby("test_subject")[f"{model}_balanced_accuracy"].mean()


def bootstrap_interval(differences, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean of ``differences``, resampled with replacement."""
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def compare(runs: pd.DataFrame, model: str, variant_a: str, variant_b: str, excluded_subject: int = 7) -> dict:
    """Subject-level comparison of ``variant_a`` against ``variant_b`` (balanced accuracy, in points)."""
    a, b = subject_accuracy(runs, model, variant_a), subject_accuracy(runs, model, variant_b)
    difference = (a - b) * 100
    low, high = bootstrap_interval(difference)
    without = difference.drop(excluded_subject, errors="ignore")
    keys = ["test_subject", "network_seed"]
    paired = runs[runs["variant"] == variant_a].merge(runs[runs["variant"] == variant_b], on=keys,
                                                      suffixes=("_a", "_b"))
    if model == "mdm":
        paired = paired.drop_duplicates("test_subject")
    run_difference = paired[f"{model}_balanced_accuracy_a"] - paired[f"{model}_balanced_accuracy_b"]
    return {
        "model": model, "a": variant_a, "b": variant_b,
        "mean_a": float(a.mean() * 100), "mean_b": float(b.mean() * 100),
        "mean_difference": float(difference.mean()),
        "interval_low": low, "interval_high": high,
        "subjects_better": int((difference > 0).sum()), "subjects_worse": int((difference < 0).sum()),
        "subjects": len(difference),
        "mean_difference_without_subject": float(without.mean()),
        "excluded_subject": excluded_subject,
        "runs_better": int((run_difference > 0).sum()), "runs": len(run_difference),
        "differences": {int(subject): float(value) for subject, value in difference.items()},
    }


COMPARISONS = (
    ("rotated_unsupervised", "within_subject"),
    ("rotated_unsupervised", "within_subject_recentred"),
    ("rotated_unsupervised", "within_subject_stretched"),
    ("rotated_calibration", "within_subject"),
    ("rotated_unsupervised", "recentred_unsupervised"),
    ("rotated_unsupervised", "stretched_unsupervised"),
    ("rotated_calibration", "recentred_calibration"),
    ("recentred_unsupervised", "within_subject_recentred"),
    ("within_subject_recentred", "within_subject"),
)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    parser.add_argument("--excluded-subject", type=int, default=7)
    options = parser.parse_args(arguments)
    runs = read_runs(options.results_directory)
    for variant_a, variant_b in COMPARISONS:
        for model in MODELS:
            row = compare(runs, model, variant_a, variant_b, options.excluded_subject)
            print(f"{model:6s} {variant_a} - {variant_b}: {row['mean_a']:.1f} vs {row['mean_b']:.1f}, "
                  f"mean {row['mean_difference']:+.1f} "
                  f"[{row['interval_low']:+.1f}, {row['interval_high']:+.1f}], "
                  f"better {row['subjects_better']}/{row['subjects']} subjects, "
                  f"without subject {row['excluded_subject']} {row['mean_difference_without_subject']:+.1f}, "
                  f"better in {row['runs_better']}/{row['runs']} runs")


if __name__ == "__main__":
    main()
