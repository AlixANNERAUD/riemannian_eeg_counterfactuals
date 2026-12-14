"""Merged tables of the sliding window job of batch 9 (`causal-alignment-window`).

The task rows have the alignments of batch 7 and the sliding windows
``window_<W>``. The merge reuses the scores of `scripts.sweeps.causal_alignment_summary`
(balanced accuracy of each run on the trials s + 1 to 144, mean over the 3
network seeds, then over the 9 subjects) and adds:

- the paired comparisons of the windows (``causal_alignment_window_comparisons.csv``)
  on the trials 41 to 144 (``first_evaluated_trial`` 40), the trials that
  the block of 40 trials evaluates. For each model, classifier and pair, the
  table gives the paired difference over the 9 subjects (mean of the seed
  means), its standard error (standard deviation with ``ddof=1`` divided by
  the square root of the number of subjects), the t statistic, the 95 %
  interval (Student quantile with 8 degrees of freedom) and the number of
  subjects with a positive difference;
- the check of the reproduction of batch 7
  (``causal_alignment_window_reproduction.csv``): the rows of the batch 7
  alignments computed by this job are compared with the rows of batch 7.

The trial table keeps only the window rows. The run, summary and trial bin
tables keep the window rows and the batch 7 rows that they are compared with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import causal_alignment_summary as base
from scripts.sweeps.causal_alignment import ALIGNED_MODELS, WINDOW_SIZES

WINDOW_ALIGNMENTS = tuple(f"window_{size}" for size in WINDOW_SIZES)
REFERENCE_ALIGNMENTS = ("block_40", "incremental_identity", "forgetting_0.05_identity",
                        "forgetting_0.1_identity", "offline_session_two", "session_one_mean")
KEPT_ALIGNMENTS = WINDOW_ALIGNMENTS + REFERENCE_ALIGNMENTS
WINDOW_ALIGNMENT_COLUMNS = base.ALIGNMENT_COLUMNS + ["window_size"]
WINDOW_TRIAL_COLUMNS = base.trial_columns(WINDOW_ALIGNMENT_COLUMNS)
COMPARISON_START = 40
CONFIDENCE = 0.95
# (alignment, reference): the difference is alignment - reference.
COMPARISON_PAIRS = (
    [(window, "block_40") for window in WINDOW_ALIGNMENTS]
    + [(window, "incremental_identity") for window in WINDOW_ALIGNMENTS]
    + [(window, "offline_session_two") for window in WINDOW_ALIGNMENTS]
    + [("window_20", "window_40"), ("window_80", "window_40")]
    + [("block_40", "incremental_identity")]
)
EARLIER_COLUMNS = ["label", "spdnet_prediction", "mdm_prediction", "stretch_power",
                   "mean_distance_to_session_mean"]


def paired_difference(first: pd.Series, second: pd.Series) -> dict:
    """Paired difference of two series indexed by subject: mean, standard error, t statistic, interval."""
    difference = (first - second.reindex(first.index)).dropna()
    count = len(difference)
    mean = float(difference.mean())
    standard_error = float(difference.std() / np.sqrt(count))
    quantile = float(stats.t.ppf(0.5 + CONFIDENCE / 2, count - 1))
    return {
        "subjects": count,
        "difference": mean,
        "standard_error": standard_error,
        "t_statistic": mean / standard_error if standard_error > 0 else np.nan,
        "lower_95": mean - quantile * standard_error,
        "upper_95": mean + quantile * standard_error,
        "subjects_above": int((difference > 0).sum()),
        "subjects_below": int((difference < 0).sum()),
    }


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired comparisons of `COMPARISON_PAIRS` on the trials after `COMPARISON_START`."""
    selected = runs[runs["first_evaluated_trial"] == COMPARISON_START]
    rows = []
    for model in ALIGNED_MODELS:
        for classifier in base.CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            subject_means = {}
            evaluated_trials = {}
            for alignment, group in selected[selected["model_training"] == model].groupby("alignment"):
                subject_means[alignment] = group.groupby("test_subject")[column].mean()
                evaluated_trials[alignment] = int(group["evaluated_trials"].iloc[0])
            for alignment, reference in COMPARISON_PAIRS:
                if alignment not in subject_means or reference not in subject_means:
                    continue
                row = {"model_training": model, "classifier": classifier, "alignment": alignment,
                       "reference": reference, "first_evaluated_trial": COMPARISON_START,
                       "evaluated_trials": evaluated_trials[alignment],
                       "alignment_balanced_accuracy": float(subject_means[alignment].mean()),
                       "reference_balanced_accuracy": float(subject_means[reference].mean())}
                row.update(paired_difference(subject_means[alignment], subject_means[reference]))
                rows.append(row)
    return pd.DataFrame(rows)


def largest_difference(first, second) -> tuple[float, int]:
    """Largest absolute difference where both values exist, and the number of positions with one NaN only."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    one_missing = int(np.sum(np.isnan(first) != np.isnan(second)))
    both = ~np.isnan(first) & ~np.isnan(second)
    largest = float(np.max(np.abs(first[both] - second[both]))) if both.any() else 0.0
    return largest, one_missing


def reproduction_table(rows: pd.DataFrame, earlier: pd.DataFrame) -> pd.DataFrame:
    """Compare the rows of the batch 7 alignments computed here with the rows of batch 7.

    One row per model and alignment of ``earlier``. ``rows_missing`` counts
    the rows of ``earlier`` that this job does not have. The prediction
    differences are numbers of trials with another prediction.
    """
    keys = base.RUN_KEYS + ["trial_index"]
    joined = earlier[keys + EARLIER_COLUMNS].merge(
        rows[keys + EARLIER_COLUMNS], on=keys, how="left", suffixes=("_batch_seven", "_here"), indicator=True)
    table = []
    for (model, alignment), group in joined.groupby(["model_training", "alignment"], sort=False):
        present = group[group["_merge"] == "both"]
        row = {"model_training": model, "alignment": alignment,
               "runs_compared": int(present[["test_subject", "network_seed"]].drop_duplicates().shape[0]),
               "rows_batch_seven": len(group), "rows_missing": int((group["_merge"] != "both").sum())}
        for column in ("label", "spdnet_prediction", "mdm_prediction"):
            earlier_values = present[f"{column}_batch_seven"]
            here_values = present[f"{column}_here"]
            row[f"{column}_differences"] = int((earlier_values != here_values).sum())
        for column in ("stretch_power", "mean_distance_to_session_mean"):
            earlier_values = present[f"{column}_batch_seven"]
            here_values = present[f"{column}_here"]
            largest, one_missing = largest_difference(earlier_values, here_values)
            row[f"{column}_largest_difference"] = largest
            row[f"{column}_one_missing"] = one_missing
        table.append(row)
    return pd.DataFrame(table)


def merge_causal_alignment_window(rows: pd.DataFrame,
                                  earlier: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    window_rows = rows[rows["alignment"].isin(WINDOW_ALIGNMENTS)]
    kept = rows[rows["model_training"].isin(ALIGNED_MODELS) & rows["alignment"].isin(KEPT_ALIGNMENTS)]
    kept_trials = base.trial_table(kept, WINDOW_TRIAL_COLUMNS)
    runs = base.all_run_metrics(kept_trials, WINDOW_ALIGNMENT_COLUMNS)
    training = kept.groupby(["test_subject", "network_seed", "model_training"])[base.TRAINING_COLUMNS].first()
    run_keys = ["test_subject", "network_seed", "model_training"]
    runs = runs.merge(training.reset_index(), on=run_keys, how="left")
    columns = WINDOW_ALIGNMENT_COLUMNS
    tables = {
        "causal_alignment_window_trials.csv.gz": base.trial_table(window_rows, WINDOW_TRIAL_COLUMNS),
        "causal_alignment_window_runs.csv": runs,
        "causal_alignment_window_summary.csv": base.summarise_runs(runs, columns),
        "causal_alignment_window_trial_bins.csv": base.summarise_trial_bins(kept_trials, columns),
        "causal_alignment_window_comparisons.csv": comparison_table(runs),
    }
    if earlier is None:
        print("causal-alignment-window: no batch 7 rows, so the reproduction table is not written")
    else:
        reproduction = reproduction_table(rows, earlier)
        tables["causal_alignment_window_reproduction.csv"] = reproduction
        differences = reproduction.filter(like="_differences").to_numpy().max()
        scores = reproduction.filter(like="_largest_difference").to_numpy().max()
        missing = reproduction["rows_missing"].sum()
        print(f"causal-alignment-window: against batch 7, rows missing {missing}, prediction differences "
              f"{differences}, largest difference of a statistic {scores}")
    return tables
