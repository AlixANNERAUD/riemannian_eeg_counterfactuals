"""Merged tables of the late block job of batch 10 (`causal-alignment-late-block`).

The task rows have the alignments of batch 7, the sliding windows of batch 9
and the fixed block ``block_40_from_40`` (the Riemannian mean of the trials 41
to 80 of the second session, applied from trial 81). The merge reuses the
scores of `scripts.sweeps.causal_alignment_summary` (balanced accuracy of each
run on the trials s + 1 to 144, mean over the 3 network seeds, then over the 9
subjects) with the extra start s = 80, the first trial that the late block
evaluates, and adds:

- the paired comparisons on the trials 81 to 144 (64 trials per run,
  ``causal_alignment_late_block_comparisons.csv``). For each model, classifier
  and pair (``alignment`` minus ``reference``), the table gives the paired
  difference over the 9 subjects (mean of the seed means), its standard error,
  the t statistic, the 95 % interval (Student quantile with 8 degrees of
  freedom), the number of subjects with a positive and a negative difference,
  the two-sided p-value of the paired t test and the p-value with a Holm
  correction. The Holm correction is applied inside each ``holm_family``: the
  18 primary comparisons (3 pairs of alignments, 6 pairs of a model and a
  classifier) and the 18 comparisons with the incremental mean;
- the scores of each alignment on two halves of these trials, the trials 81 to
  112 and the trials 113 to 144 (``causal_alignment_late_block_halves.csv``,
  32 trials per run and half);
- the change of the score from the first half to the second half, and the
  change of the difference between a fixed block and the window of 40 trials
  (``causal_alignment_late_block_drift.csv``). A fixed block that gets worse
  with the distance in time has a negative change of this difference. The
  table has the same statistics and the same Holm correction as the
  comparisons, with one ``holm_family`` for each statistic;
- the check of the reproduction of batch 7 and batch 9
  (``causal_alignment_late_block_reproduction.csv``): the rows of the batch 7
  alignments and of the windows computed by this job are compared with the
  committed rows of batch 7 and batch 9.

The trial table keeps only the late block rows. The run and summary tables
keep the late block rows and the rows that they are compared with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import causal_alignment_summary as base
from scripts.sweeps import causal_alignment_window_summary as window_summary
from scripts.sweeps.causal_alignment import ALIGNED_MODELS, late_block_alignments

LATE_BLOCK = late_block_alignments()[0].name
FIRST_BLOCK = "block_40"
WINDOW = "window_40"
INCREMENTAL = "incremental_identity"
KEPT_ALIGNMENTS = (LATE_BLOCK, FIRST_BLOCK, "window_20", WINDOW, "window_80", INCREMENTAL,
                   "offline_session_two", "session_one_mean")
LATE_ALIGNMENT_COLUMNS = base.ALIGNMENT_COLUMNS + ["window_size", "block_start"]
LATE_TRIAL_COLUMNS = base.trial_columns(LATE_ALIGNMENT_COLUMNS)
COMPARISON_START = 80
EVALUATION_STARTS = base.EVALUATION_STARTS + (COMPARISON_START,)
# The two halves of the trials 81 to 144, as (first index, end index or None).
HALVES = ((80, 112), (112, None))
FIRST_HALF, SECOND_HALF = "81-112", "113-144"
# (alignment, reference, holm_family): the difference is alignment - reference.
COMPARISON_PAIRS = (
    (LATE_BLOCK, WINDOW, "primary"),
    (FIRST_BLOCK, WINDOW, "primary"),
    (LATE_BLOCK, FIRST_BLOCK, "primary"),
    (LATE_BLOCK, INCREMENTAL, "incremental"),
    (FIRST_BLOCK, INCREMENTAL, "incremental"),
    (WINDOW, INCREMENTAL, "incremental"),
)
# Alignments of the change from the first half to the second half.
CHANGE_ALIGNMENTS = (FIRST_BLOCK, LATE_BLOCK, WINDOW, INCREMENTAL)
# Fixed blocks whose difference with the window is followed from one half to the other.
GAP_ALIGNMENTS = (FIRST_BLOCK, LATE_BLOCK)
EARLIER_BATCHES = (("batch_seven", 7), ("batch_nine", 9))


def holm_adjust(p_values) -> np.ndarray:
    """P-values with the Holm step-down correction. A NaN stays NaN and does not count."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    finite = np.flatnonzero(~np.isnan(values))
    order = finite[np.argsort(values[finite], kind="stable")]
    running = 0.0
    for rank, position in enumerate(order):
        running = max(running, (len(order) - rank) * values[position])
        adjusted[position] = min(1.0, running)
    return adjusted


def paired_test(first: pd.Series, second: pd.Series) -> dict:
    """Paired difference of two series indexed by subject, with the two-sided p-value of the t test."""
    result = window_summary.paired_difference(first, second)
    statistic = result["t_statistic"]
    if np.isnan(statistic):
        result["p_value"] = np.nan
    else:
        result["p_value"] = float(2 * stats.t.sf(abs(statistic), result["subjects"] - 1))
    return result


def add_holm(table: pd.DataFrame, group_columns) -> pd.DataFrame:
    """Add ``p_value_holm``, computed inside each group of ``group_columns``."""
    table = table.copy()
    table["p_value_holm"] = np.nan
    for _, group in table.groupby(group_columns, sort=False):
        table.loc[group.index, "p_value_holm"] = holm_adjust(group["p_value"].to_numpy())
    return table


def subject_means(runs: pd.DataFrame, model: str, column: str) -> dict[str, pd.Series]:
    """Balanced accuracy of each alignment, mean of the seeds of each subject, for one model."""
    selected = runs[runs["model_training"] == model]
    return {alignment: group.groupby("test_subject")[column].mean()
            for alignment, group in selected.groupby("alignment")}


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired comparisons of `COMPARISON_PAIRS` on the trials after `COMPARISON_START`, with Holm."""
    selected = runs[runs["first_evaluated_trial"] == COMPARISON_START]
    rows = []
    for model in ALIGNED_MODELS:
        for classifier in base.CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            means = subject_means(selected, model, column)
            model_runs = selected[selected["model_training"] == model]
            evaluated = model_runs.groupby("alignment")["evaluated_trials"].first()
            for alignment, reference, family in COMPARISON_PAIRS:
                if alignment not in means or reference not in means:
                    continue
                row = {"model_training": model, "classifier": classifier, "alignment": alignment,
                       "reference": reference, "holm_family": family,
                       "first_evaluated_trial": COMPARISON_START,
                       "evaluated_trials": int(evaluated[alignment]),
                       "alignment_balanced_accuracy": float(means[alignment].mean()),
                       "reference_balanced_accuracy": float(means[reference].mean())}
                row.update(paired_test(means[alignment], means[reference]))
                rows.append(row)
    return add_holm(pd.DataFrame(rows), "holm_family")


def half_runs(kept_trials: pd.DataFrame) -> pd.DataFrame:
    """Scores of each run on each half of the trials 81 to 144 (complete evaluations only)."""
    tables = []
    for first, last in HALVES:
        table = base.run_metrics(kept_trials, first, last, LATE_ALIGNMENT_COLUMNS)
        table = table[base.first_complete_start(table) <= first]
        count = int(kept_trials["trial_index"].max()) + 1
        tables.append(table.assign(half=base.bin_label(first, last, count)))
    return pd.concat(tables, ignore_index=True)


def halves_table(halves: pd.DataFrame) -> pd.DataFrame:
    """Score of each model and alignment on each half: mean and spread over the subjects."""
    rows = []
    keys = ["model_training", "alignment", "half"]
    for (model, alignment, half), group in halves.groupby(keys, sort=False):
        row = {"model_training": model, "alignment": alignment, "half": half,
               "first_trial": int(group["first_evaluated_trial"].iloc[0]),
               "trials_per_run": int(group["evaluated_trials"].iloc[0]),
               "runs": len(group), "subjects": int(group["test_subject"].nunique()),
               "true_right_hand_share": float(group["true_right_hand_share"].mean())}
        for classifier in base.CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            subjects = group.groupby("test_subject")[column].mean()
            row[column] = float(subjects.mean())
            row[f"{column}_subject_std"] = float(subjects.std())
            accuracy = group.groupby("test_subject")[f"{classifier}_accuracy"].mean()
            row[f"{classifier}_accuracy"] = float(accuracy.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def drift_table(halves: pd.DataFrame) -> pd.DataFrame:
    """Change of the score from the first half to the second half, and of the gap with the window.

    ``half_change``: score on the trials 113 to 144 minus score on the
    trials 81 to 112, for each alignment of `CHANGE_ALIGNMENTS`.
    ``gap_change``: the same change for the difference between a fixed block
    and the window of 40 trials (`GAP_ALIGNMENTS`). The window is the control:
    a change of the difficulty of the trials moves the block and the window
    together and leaves the gap unchanged.
    """
    rows = []
    for model in ALIGNED_MODELS:
        for classifier in base.CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            first = subject_means(halves[halves["half"] == FIRST_HALF], model, column)
            second = subject_means(halves[halves["half"] == SECOND_HALF], model, column)
            for alignment in CHANGE_ALIGNMENTS:
                row = {"model_training": model, "classifier": classifier, "statistic": "half_change",
                       "alignment": alignment, "reference": "", "holm_family": "half_change",
                       "first_half_value": float(first[alignment].mean()),
                       "second_half_value": float(second[alignment].mean())}
                row.update(paired_test(second[alignment], first[alignment]))
                rows.append(row)
            for alignment in GAP_ALIGNMENTS:
                first_gap = first[alignment] - first[WINDOW]
                second_gap = second[alignment] - second[WINDOW]
                row = {"model_training": model, "classifier": classifier, "statistic": "gap_change",
                       "alignment": alignment, "reference": WINDOW, "holm_family": "gap_change",
                       "first_half_value": float(first_gap.mean()),
                       "second_half_value": float(second_gap.mean())}
                row.update(paired_test(second_gap, first_gap))
                rows.append(row)
    return add_holm(pd.DataFrame(rows), "holm_family")


def reproduction_tables(rows: pd.DataFrame, earlier: dict) -> pd.DataFrame | None:
    """Rows of the earlier batches compared with the rows of the same keys in this job."""
    tables = []
    for name, number in EARLIER_BATCHES:
        frame = earlier.get(name)
        if frame is None:
            print(f"causal-alignment-late-block: no batch {number} rows, so they are not compared")
            continue
        if name == "batch_nine":
            frame = frame[frame["alignment"].isin(window_summary.WINDOW_ALIGNMENTS)]
        table = window_summary.reproduction_table(rows, frame)
        table.insert(0, "reference_batch", number)
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else None


def merge_causal_alignment_late_block(rows: pd.DataFrame, batch_seven: pd.DataFrame | None,
                                      batch_nine: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    late_rows = rows[rows["alignment"] == LATE_BLOCK]
    kept = rows[rows["model_training"].isin(ALIGNED_MODELS) & rows["alignment"].isin(KEPT_ALIGNMENTS)]
    kept_trials = base.trial_table(kept, LATE_TRIAL_COLUMNS)
    runs = base.all_run_metrics(kept_trials, LATE_ALIGNMENT_COLUMNS, EVALUATION_STARTS)
    run_keys = ["test_subject", "network_seed", "model_training"]
    training = kept.groupby(run_keys)[base.TRAINING_COLUMNS].first()
    runs = runs.merge(training.reset_index(), on=run_keys, how="left")
    halves = half_runs(kept_trials)
    tables = {
        "causal_alignment_late_block_trials.csv.gz": base.trial_table(late_rows, LATE_TRIAL_COLUMNS),
        "causal_alignment_late_block_runs.csv": runs,
        "causal_alignment_late_block_summary.csv": base.summarise_runs(runs, LATE_ALIGNMENT_COLUMNS),
        "causal_alignment_late_block_comparisons.csv": comparison_table(runs),
        "causal_alignment_late_block_halves.csv": halves_table(halves),
        "causal_alignment_late_block_drift.csv": drift_table(halves),
    }
    reproduction = reproduction_tables(rows, {"batch_seven": batch_seven, "batch_nine": batch_nine})
    if reproduction is not None:
        tables["causal_alignment_late_block_reproduction.csv"] = reproduction
        differences = reproduction.filter(like="_differences").to_numpy().max()
        scores = reproduction.filter(like="_largest_difference").to_numpy().max()
        missing = reproduction["rows_missing"].sum()
        print(f"causal-alignment-late-block: against batches 7 and 9, rows missing {missing}, prediction "
              f"differences {differences}, largest difference of a statistic {scores}")
    return tables
