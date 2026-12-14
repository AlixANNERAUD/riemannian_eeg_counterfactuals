"""Merged tables of the Lee2019_MI replication (batch 11).

Job ``lee2019-mi-spdnet-cross-validation`` (protocol of job 2, RESULTS.md
section 8.2): 3-fold stratified cross-validation of each subject, both
sessions mixed, 5 network seeds. Tables:

- ``lee2019_mi_spdnet_cross_validation_folds.csv``: the task rows;
- ``lee2019_mi_spdnet_cross_validation_subjects.csv``: one row per subject
  (`merge_results.summarise_cross_validation`);
- ``lee2019_mi_spdnet_cross_validation_summary.csv``: the distribution over
  the subjects of the MDM accuracy and of the SPDNet accuracy (mean of the
  seeds), and the paired difference SPDNet - MDM over the subjects.

Job ``lee2019-mi-causal-alignment`` (protocol of job 19, RESULTS.md section
8.18, one model per task). The scores reuse
`scripts.sweeps.causal_alignment_summary`: balanced accuracy of each run on
the evaluated trials of the second session, mean over the network seeds of
a subject, then over the subjects. Tables:

- ``lee2019_mi_causal_alignment_trials.csv.gz``: the trial rows of the
  alignments in `TRIAL_ALIGNMENTS` only (size of the repository);
- ``lee2019_mi_causal_alignment_runs.csv.gz``: the scores of each run, all
  alignments;
- ``lee2019_mi_causal_alignment_summary.csv`` and
  ``lee2019_mi_causal_alignment_trial_bins.csv``: as for job 19;
- ``lee2019_mi_causal_alignment_comparisons.csv``: the paired differences
  of `COMPARISON_PAIRS` on all the trials of the second session
  (``first_evaluated_trial`` 0), for Lee2019_MI and, from the rows of job
  19, for BNCI2014_001 (column ``dataset``). For each pair, the table gives
  the mean of the subject differences, its standard error (standard
  deviation with ``ddof=1`` divided by the square root of the number of
  subjects), the t statistic and the 95 % Student interval with n - 1
  degrees of freedom (`causal_alignment_window_summary.paired_difference`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.sweeps import causal_alignment_summary as base
from scripts.sweeps import datasets
from scripts.sweeps.causal_alignment_window_summary import paired_difference

CROSS_VALIDATION_JOB = "lee2019-mi-spdnet-cross-validation"
CAUSAL_ALIGNMENT_JOB = "lee2019-mi-causal-alignment"
TRIAL_ALIGNMENTS = ("none", "session_one_mean", "offline_session_two", "incremental_identity")
COMPARISON_START = 0
# ((model, alignment), (model, alignment)): the difference is first - second.
COMPARISON_PAIRS = (
    (("recentred", "incremental_identity"), ("recentred", "offline_session_two")),
    (("rotated", "incremental_identity"), ("rotated", "offline_session_two")),
    (("within_recentred", "incremental_identity"), ("within_recentred", "offline_session_two")),
    (("recentred", "incremental_identity"), ("recentred", "session_one_mean")),
    (("rotated", "incremental_identity"), ("rotated", "session_one_mean")),
    (("recentred", "incremental_identity"), ("raw", "none")),
    (("recentred", "offline_session_two"), ("raw", "none")),
    (("rotated", "incremental_identity"), ("recentred", "incremental_identity")),
    (("within_recentred", "incremental_identity"), ("rotated", "incremental_identity")),
    (("within", "none"), ("rotated", "incremental_identity")),
    (("within_recentred", "incremental_identity"), ("within", "none")),
)


def cross_validation_summary(subjects: pd.DataFrame) -> pd.DataFrame:
    """Distribution over the subjects of each classifier, and the paired difference SPDNet - MDM."""
    columns = {"mdm": "mdm_accuracy", "spdnet": "spdnet_accuracy_mean"}
    rows = []
    for classifier, column in columns.items():
        values = subjects[column]
        rows.append({
            "classifier": classifier,
            "subjects": len(values),
            "mean": float(values.mean()),
            "subject_std": float(values.std()),
            "minimum": float(values.min()),
            "first_quartile": float(values.quantile(0.25)),
            "median": float(values.median()),
            "third_quartile": float(values.quantile(0.75)),
            "maximum": float(values.max()),
            "subjects_at_least_70_percent": int((values >= 0.7).sum()),
            "subjects_below_60_percent": int((values < 0.6).sum()),
        })
    spdnet = subjects.set_index("subject")["spdnet_accuracy_mean"]
    mdm = subjects.set_index("subject")["mdm_accuracy"]
    difference = {"classifier": "spdnet_minus_mdm"}
    difference.update(paired_difference(spdnet, mdm))
    rows.append(difference)
    return pd.DataFrame(rows)


def merge_cross_validation(folds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from scripts.sweeps.merge_results import summarise_cross_validation

    subjects = summarise_cross_validation(folds)
    return {
        "lee2019_mi_spdnet_cross_validation_folds.csv": folds,
        "lee2019_mi_spdnet_cross_validation_subjects.csv": subjects,
        "lee2019_mi_spdnet_cross_validation_summary.csv": cross_validation_summary(subjects),
    }


def subject_means(runs: pd.DataFrame, model: str, alignment: str, column: str) -> pd.Series:
    """Mean over the network seeds of each subject, for one model and one alignment."""
    selected = runs[(runs["model_training"] == model) & (runs["alignment"] == alignment)
                    & (runs["first_evaluated_trial"] == COMPARISON_START)]
    return selected.groupby("test_subject")[column].mean()


def comparison_table(runs: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Paired differences of `COMPARISON_PAIRS` over the subjects, for each classifier."""
    rows = []
    for (first_model, first_alignment), (second_model, second_alignment) in COMPARISON_PAIRS:
        for classifier in base.CLASSIFIERS:
            column = f"{classifier}_balanced_accuracy"
            first = subject_means(runs, first_model, first_alignment, column)
            second = subject_means(runs, second_model, second_alignment, column)
            if first.empty or second.empty:
                continue
            row = {"dataset": dataset, "classifier": classifier,
                   "model_training": first_model, "alignment": first_alignment,
                   "reference_model_training": second_model, "reference_alignment": second_alignment,
                   "first_evaluated_trial": COMPARISON_START,
                   "balanced_accuracy": float(first.mean()),
                   "reference_balanced_accuracy": float(second.mean())}
            row.update(paired_difference(first, second))
            rows.append(row)
    return pd.DataFrame(rows)


def causal_runs(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trial table and run scores of the rows of a causal alignment job."""
    trials = base.trial_table(rows)
    runs = base.all_run_metrics(trials)
    keys = ["test_subject", "network_seed", "model_training"]
    training = rows.groupby(keys)[base.TRAINING_COLUMNS].first()
    runs = runs.merge(training.reset_index(), on=keys, how="left")
    return trials, runs


def merge_causal_alignment(rows: pd.DataFrame, bnci_rows: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    trials, runs = causal_runs(rows)
    comparisons = [comparison_table(runs, "Lee2019_MI")]
    if bnci_rows is not None:
        _, bnci_runs = causal_runs(bnci_rows)
        comparisons.append(comparison_table(bnci_runs, "BNCI2014_001"))
    kept_trials = trials[trials["alignment"].isin(TRIAL_ALIGNMENTS)].reset_index(drop=True)
    return {
        "lee2019_mi_causal_alignment_trials.csv.gz": kept_trials,
        "lee2019_mi_causal_alignment_runs.csv.gz": runs,
        "lee2019_mi_causal_alignment_summary.csv": base.summarise_runs(runs),
        "lee2019_mi_causal_alignment_trial_bins.csv": base.summarise_trial_bins(trials),
        "lee2019_mi_causal_alignment_comparisons.csv": pd.concat(comparisons, ignore_index=True),
    }


def trial_counts(data: dict) -> pd.DataFrame:
    """Number of trials of each subject, session, run and class in a covariance file.

    ``flat_electrode_trials`` counts the trials with a flat electrode
    (`datasets.flat_electrode_trials`); it is 0 for the subjects of the task grids.
    """
    flat = datasets.flat_electrode_trials(data["covariances"])
    frame = pd.DataFrame({"subject": data["subjects"], "session": data["sessions"], "run": data["runs"],
                          "label": data["labels"], "flat_electrode_trials": flat.astype(int)})
    keys = ["subject", "session", "run", "label"]
    groups = frame.groupby(keys)
    counts = groups.size().rename("trials").to_frame()
    counts["flat_electrode_trials"] = groups["flat_electrode_trials"].sum()
    return counts.reset_index()


def main(arguments=None) -> None:
    """Write the trial counts of a covariance file (``--covariances``) to ``--output``."""
    import argparse

    from scripts.sweeps.common import load_covariances
    from scripts.sweeps.merge_results import FLOAT_FORMAT

    parser = argparse.ArgumentParser(description="Trial counts of a covariance file")
    parser.add_argument("--covariances", required=True)
    parser.add_argument("--output", default="results/sweeps/lee2019_mi_trial_counts.csv")
    options = parser.parse_args(arguments)
    data = load_covariances(options.covariances)
    table = trial_counts(data)
    table.to_csv(options.output, index=False, float_format=FLOAT_FORMAT)
    channels = len(data["channel_names"])
    subjects = len(np.unique(data["subjects"]))
    trials = len(data["labels"])
    print(f"written {options.output}: {subjects} subjects, {trials} trials, {channels} channels")


if __name__ == "__main__":
    main()
