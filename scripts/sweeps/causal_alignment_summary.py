"""Merged tables of the causal alignment job of batch 7 (`causal-alignment`).

The task rows have one prediction per model, alignment and trial of the
second session. The merge computes the scores of each run (one left-out
subject and one network seed) on chosen sets of trials:

- ``first_evaluated_trial`` = s: the trials s + 1 to 144 (0-based index
  s to 143). With s in (0,) + `BLOCK_SIZES`, every alignment is compared on
  the trials that the block alignment of s trials evaluates. A block of N
  trials has scores only for s >= N;
- trial bins (``causal_alignment_trial_bins.csv``): trials 1-10, 11-20,
  21-40 and 41-144, to show the first trials of the incremental alignments,
  which have almost no statistics.

Balanced accuracy is the mean recall of the classes present in the
evaluated trials (the value of scikit-learn when both classes are present).
The summaries average the 3 network seeds of each subject first, then the 9
subjects. The spread is over the 9 subject means (standard deviation with
``ddof=1``, minimum and maximum). The difference with a reference variant
(``offline_session_two`` or ``session_one_mean``) is paired over the
subjects: the summary gives its mean, its standard error (standard deviation
with ``ddof=1`` divided by the square root of the number of subjects) and
the number of subjects with a positive difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.sweeps.causal_alignment import BLOCK_SIZES

CLASSIFIERS = ("spdnet", "mdm")
EVALUATION_STARTS = (0,) + tuple(BLOCK_SIZES)
TRIAL_BINS = ((0, 10), (10, 20), (20, 40), (40, None))
RUN_KEYS = ["test_subject", "network_seed", "model_training", "alignment"]
ALIGNMENT_COLUMNS = ["alignment_kind", "causal", "block_size", "start", "prior_weight", "forgetting_step"]


def trial_columns(alignment_columns) -> list[str]:
    """Columns of the trial table, for a given list of alignment columns."""
    return (RUN_KEYS + list(alignment_columns)
            + ["trial_index", "run", "label", "evaluated", "spdnet_prediction", "mdm_prediction",
               "mean_distance_to_session_mean", "stretch_power", "job", "commit"])


TRIAL_COLUMNS = trial_columns(ALIGNMENT_COLUMNS)
TRAINING_COLUMNS = ["train_trials", "first_loss", "final_loss", "training_seconds"]
RIGHT_HAND = "right_hand"
# Pairs (model training, alignment) of this job and the rows of earlier jobs that they repeat.
REPRODUCED_ROWS = (
    ("raw", "none", "procrustes-alignment", "raw_second_session"),
    ("recentred", "session_one_mean", "procrustes-alignment", "recentred_calibration"),
    ("recentred", "offline_session_two", "procrustes-alignment", "recentred_unsupervised"),
    ("rotated", "session_one_mean", "procrustes-alignment", "rotated_calibration"),
    ("rotated", "offline_session_two", "procrustes-alignment", "rotated_unsupervised"),
    ("within", "none", "procrustes-alignment", "within_subject"),
    ("within_recentred", "offline_session_two", "within-subject-recentred", "within_subject_recentred"),
)
METRIC_COLUMNS = [f"{classifier}_{metric}" for classifier in CLASSIFIERS
                  for metric in ("accuracy", "balanced_accuracy", "right_hand_share")]


def balanced_accuracy(truth, predictions) -> float:
    """Mean recall of the classes present in ``truth``."""
    truth = np.asarray(truth)
    predictions = np.asarray(predictions)
    recalls = [float(np.mean(predictions[truth == label] == label)) for label in np.unique(truth)]
    return float(np.mean(recalls))


def trial_table(rows: pd.DataFrame, columns=TRIAL_COLUMNS) -> pd.DataFrame:
    """One row per model, alignment and trial, without the columns that repeat the task."""
    return rows[columns].sort_values(RUN_KEYS + ["trial_index"], kind="stable").reset_index(drop=True)


def run_metrics(trials: pd.DataFrame, first_trial: int, last_trial: int | None = None,
                alignment_columns=ALIGNMENT_COLUMNS) -> pd.DataFrame:
    """Scores of each run on its evaluated trials with first_trial <= index < last_trial."""
    selected = trials[trials["evaluated"] & (trials["trial_index"] >= first_trial)]
    if last_trial is not None:
        selected = selected[selected["trial_index"] < last_trial]
    rows = []
    for keys, group in selected.groupby(RUN_KEYS, sort=False):
        truth = group["label"].to_numpy()
        row = dict(zip(RUN_KEYS, keys))
        row.update({column: group[column].iloc[0] for column in alignment_columns})
        row.update({
            "first_evaluated_trial": first_trial,
            "last_trial": np.nan if last_trial is None else last_trial,
            "evaluated_trials": len(group),
            "true_right_hand_share": float(np.mean(truth == RIGHT_HAND)),
            "mean_distance_to_session_mean": float(group["mean_distance_to_session_mean"].mean()),
        })
        for classifier in CLASSIFIERS:
            predictions = group[f"{classifier}_prediction"].to_numpy()
            row[f"{classifier}_accuracy"] = float(np.mean(predictions == truth))
            row[f"{classifier}_balanced_accuracy"] = balanced_accuracy(truth, predictions)
            row[f"{classifier}_right_hand_share"] = float(np.mean(predictions == RIGHT_HAND))
        rows.append(row)
    return pd.DataFrame(rows)


def first_complete_start(table: pd.DataFrame) -> pd.Series:
    """First trial index from which every trial of an alignment is evaluated.

    This is ``block_start + block_size``. A table without the column
    ``block_start`` (batches 7 and 9) has blocks that start at trial 0.
    """
    if "block_start" in table.columns:
        return table["block_start"] + table["block_size"]
    return table["block_size"]


def all_run_metrics(trials: pd.DataFrame, alignment_columns=ALIGNMENT_COLUMNS,
                    starts=EVALUATION_STARTS) -> pd.DataFrame:
    """Scores of each run for each first evaluated trial in ``starts`` (complete evaluations only).

    A run of a block alignment is kept only for starts >= ``block_start + block_size``, so
    that every row scores the same trials for all alignments.
    """
    tables = []
    for start in starts:
        table = run_metrics(trials, start, alignment_columns=alignment_columns)
        tables.append(table[first_complete_start(table) <= start])
    return pd.concat(tables, ignore_index=True)


def _subject_means(group: pd.DataFrame, column: str) -> pd.Series:
    return group.groupby("test_subject")[column].mean()


def summarise_runs(runs: pd.DataFrame, alignment_columns=ALIGNMENT_COLUMNS) -> pd.DataFrame:
    """One row per model training, alignment and first evaluated trial: means and spread over subjects."""
    keys = ["model_training", "alignment", "first_evaluated_trial"]
    references = {}
    for reference in ("offline_session_two", "session_one_mean"):
        selected = runs[runs["alignment"] == reference]
        references[reference] = {
            (model, start, classifier): _subject_means(group, f"{classifier}_balanced_accuracy")
            for (model, start), group in selected.groupby(["model_training", "first_evaluated_trial"])
            for classifier in CLASSIFIERS
        }
    rows = []
    for (model, alignment, start), group in runs.groupby(keys, sort=False):
        row = {"model_training": model, "alignment": alignment, "first_evaluated_trial": start}
        row.update({column: group[column].iloc[0] for column in alignment_columns})
        row.update({
            "evaluated_trials": int(group["evaluated_trials"].iloc[0]),
            "runs": len(group),
            "subjects": int(group["test_subject"].nunique()),
            "true_right_hand_share": float(group["true_right_hand_share"].mean()),
            "mean_distance_to_session_mean": float(group["mean_distance_to_session_mean"].mean()),
        })
        for classifier in CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            subjects = _subject_means(group, column)
            row[column] = float(subjects.mean())
            row[f"{column}_subject_std"] = float(subjects.std())
            row[f"{column}_subject_min"] = float(subjects.min())
            row[f"{column}_subject_max"] = float(subjects.max())
            row[f"{column}_seed_std"] = float(group.groupby("network_seed")[column].mean().std())
            row[f"{classifier}_accuracy"] = float(_subject_means(group, f"{classifier}_accuracy").mean())
            share = group[f"{classifier}_right_hand_share"]
            row[f"{classifier}_right_hand_share"] = float(share.mean())
            row[f"{classifier}_bias"] = float((share - 0.5).abs().mean())
            for reference, label in (("offline_session_two", "offline"), ("session_one_mean", "session_one")):
                reference_means = references[reference].get((model, start, classifier))
                if reference_means is None or alignment == reference:
                    row[f"{classifier}_difference_with_{label}"] = np.nan
                    row[f"{classifier}_subjects_above_{label}"] = np.nan
                    row[f"{classifier}_difference_with_{label}_standard_error"] = np.nan
                    continue
                difference = subjects - reference_means.reindex(subjects.index)
                row[f"{classifier}_difference_with_{label}"] = float(difference.mean())
                row[f"{classifier}_subjects_above_{label}"] = int((difference > 0).sum())
                row[f"{classifier}_difference_with_{label}_standard_error"] = float(
                    difference.std() / np.sqrt(len(difference)))
        rows.append(row)
    return pd.DataFrame(rows)


def bin_label(first: int, last: int | None, count: int) -> str:
    """Trial numbers of a bin, from 1: ``1-10``, ``41-144``."""
    end = count if last is None else last
    return f"{first + 1}-{end}"


def summarise_trial_bins(trials: pd.DataFrame, alignment_columns=ALIGNMENT_COLUMNS) -> pd.DataFrame:
    """Accuracy of each model training and alignment on each bin of `TRIAL_BINS`.

    A bin is kept for a block alignment only when all its trials are
    evaluated. The accuracy is the mean over subjects of the seed means.
    """
    count = int(trials["trial_index"].max()) + 1
    rows = []
    for first, last in TRIAL_BINS:
        runs = run_metrics(trials, first, last, alignment_columns)
        runs = runs[first_complete_start(runs) <= first]
        for (model, alignment), group in runs.groupby(["model_training", "alignment"], sort=False):
            row = {"model_training": model, "alignment": alignment, "bin": bin_label(first, last, count),
                   "first_trial": first, "trials_per_run": int(group["evaluated_trials"].iloc[0]),
                   "runs": len(group), "causal": bool(group["causal"].iloc[0]),
                   "true_right_hand_share": float(group["true_right_hand_share"].mean()),
                   "mean_distance_to_session_mean": float(group["mean_distance_to_session_mean"].mean())}
            for classifier in CLASSIFIERS:
                subjects = _subject_means(group, f"{classifier}_accuracy")
                row[f"{classifier}_accuracy"] = float(subjects.mean())
                row[f"{classifier}_accuracy_subject_std"] = float(subjects.std())
                row[f"{classifier}_right_hand_share"] = float(group[f"{classifier}_right_hand_share"].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def reproduction_table(runs: pd.DataFrame, earlier: dict) -> pd.DataFrame:
    """Largest differences between the complete-session rows of this job and the earlier rows they repeat."""
    complete = runs[runs["first_evaluated_trial"] == 0]
    rows = []
    for model, alignment, job, variant in REPRODUCED_ROWS:
        reference = earlier.get(job)
        row = {"model_training": model, "alignment": alignment, "reference_job": job,
               "reference_variant": variant, "runs_compared": 0}
        if reference is not None:
            joined = complete[(complete["model_training"] == model) & (complete["alignment"] == alignment)].merge(
                reference[reference["variant"] == variant], on=["test_subject", "network_seed"],
                suffixes=("", "_reference"))
            row["runs_compared"] = len(joined)
            for column in METRIC_COLUMNS:
                if joined.empty:
                    row[f"{column}_largest_difference"] = np.nan
                    continue
                row[f"{column}_largest_difference"] = float(
                    (joined[column] - joined[f"{column}_reference"]).abs().max())
            for classifier in CLASSIFIERS:
                column = f"{classifier}_balanced_accuracy"
                row[f"{column}_mean"] = float(joined[column].mean()) if len(joined) else np.nan
                row[f"{column}_reference_mean"] = (float(joined[f"{column}_reference"].mean())
                                                   if len(joined) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def merge_causal_alignment(rows: pd.DataFrame, procrustes: pd.DataFrame | None,
                           within: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    trials = trial_table(rows)
    runs = all_run_metrics(trials)
    training = rows.groupby(["test_subject", "network_seed", "model_training"])[TRAINING_COLUMNS].first()
    runs = runs.merge(training.reset_index(), on=["test_subject", "network_seed", "model_training"], how="left")
    reproduction = reproduction_table(runs, {"procrustes-alignment": procrustes, "within-subject-recentred": within})
    largest = reproduction.filter(like="_largest_difference").max().max()
    print(f"causal-alignment: largest difference with the rows of jobs 10 and 14: {largest}")
    return {
        "causal_alignment_trials.csv.gz": trials,
        "causal_alignment_runs.csv": runs,
        "causal_alignment_summary.csv": summarise_runs(runs),
        "causal_alignment_trial_bins.csv": summarise_trial_bins(trials),
        "causal_alignment_reproduction.csv": reproduction,
    }
