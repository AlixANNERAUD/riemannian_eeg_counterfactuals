"""Subject-level comparison of two variants of the Procrustes jobs and of the within-subject job.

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


def combine_runs(procrustes: pd.DataFrame, control: pd.DataFrame, riemann: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows of jobs 10, 14 and (if given) 16; the ``within_subject`` rows shared by jobs 10 and 14 once."""
    frames = [procrustes, control[control["variant"] != "within_subject"]]
    if riemann is not None:
        frames.append(riemann)
    return pd.concat(frames, ignore_index=True)


def read_runs(results_directory) -> pd.DataFrame:
    """Rows of the Procrustes jobs and of the within-subject control, from the merged tables."""
    directory = Path(results_directory)
    procrustes = pd.read_csv(directory / "procrustes_alignment_runs.csv")
    control = pd.read_csv(directory / "within_subject_recentred_runs.csv")
    riemann_path = directory / "procrustes_alignment_riemann_runs.csv"
    riemann = pd.read_csv(riemann_path) if riemann_path.exists() else None
    return combine_runs(procrustes, control, riemann)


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

# Job 16: rotation with the AIRM distance against the default Frobenius distance and the controls.
RIEMANN_COMPARISONS = (
    ("rotated_riemann_calibration", "rotated_calibration"),
    ("rotated_riemann_unsupervised", "rotated_unsupervised"),
    ("rotated_riemann_unsupervised", "within_subject_recentred"),
    ("rotated_riemann_unsupervised", "within_subject_stretched"),
    ("rotated_riemann_unsupervised", "within_subject"),
    ("rotated_riemann_calibration", "within_subject"),
    ("rotated_riemann_unsupervised", "stretched_unsupervised"),
)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    parser.add_argument("--excluded-subject", type=int, default=7)
    options = parser.parse_args(arguments)
    runs = read_runs(options.results_directory)
    comparisons = COMPARISONS
    if "rotated_riemann_unsupervised" in set(runs["variant"]):
        comparisons = COMPARISONS + RIEMANN_COMPARISONS
    for variant_a, variant_b in comparisons:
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
