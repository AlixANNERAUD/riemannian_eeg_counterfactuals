"""Merged tables of batch 13: the 20 sensorimotor electrodes of Lee2019_MI and Cho2017.

Batch 13 runs the protocols of batches 11 and 12 on the datasets of the 20
sensorimotor electrodes (`scripts.sweeps.datasets.SENSORIMOTOR20`), and the
3-fold cross-validation of Cho2017 with all its electrodes (the reference of
the paired comparisons). `merge_results.merge_all` calls `merge_sensorimotor20`
with the loaded jobs.

Tables of each new dataset, with ``<prefix>`` the ``file_prefix`` of the
dataset:

- ``<prefix>_spdnet_cross_validation_folds.csv``, ``..._subjects.csv``,
  ``..._summary.csv``: the tables of the cross-validation of batch 11
  (`lee2019_mi_summary.merge_cross_validation`), also for Cho2017 with all
  its electrodes (``cho2017_spdnet_cross_validation_*``);
- ``<prefix>_causal_alignment_*``: the tables of the causal alignment of
  batch 11 (`lee2019_mi_summary`), for the two Lee2019_MI subsets;
- ``<prefix>_<model>_electrode_maps_*`` and ``<prefix>_<model>_pattern_*``:
  the tables of batch 12 (`replication_electrode_maps.dataset_tables`).

Tables of all the datasets together (``sensorimotor20_*``). A row of these
tables has a ``dataset`` label: the dataset name, or the name of the subset
of 20 electrodes followed by ``-batch-11-subjects`` for the rows of the
subjects of batch 11 only (when the subset keeps more subjects):

- ``sensorimotor20_electrode_maps_subjects.csv`` and
  ``sensorimotor20_electrode_maps_comparisons.csv``: the subject table and
  the comparisons of batch 12 (pattern against random axis and against
  filter, laterality), for Lee2019_MI and Cho2017 with all their electrodes
  and with the 20 electrodes;
- ``sensorimotor20_rank_one_subjects.csv`` and
  ``sensorimotor20_rank_one_summary.csv``: flips and distance ratios of the
  gradient axis, as in batch 12, for the same datasets;
- ``sensorimotor20_montage_comparisons.csv``: paired differences over the
  subjects of `MONTAGE_COMPARISONS`, 20 electrodes minus all the electrodes
  of the dataset (reference ``all_electrodes``), or a value with the 20
  electrodes against 0 (reference ``zero``), on the subjects that have both
  values. The comparisons of Lee2019_MI use the subjects of batch 11 and, for
  the causal alignment, the subset whose cross-subject models train on the
  same subjects as in batch 11. Columns: the two means, the mean difference,
  its standard error, the t statistic, the 95 % Student interval, the
  subjects above and below 0, the two-sided p-value of the paired t test and
  its Holm correction inside each dataset and ``holm_family``.
"""

from __future__ import annotations

import pandas as pd

from scripts.sweeps import causal_alignment_summary as causal_base
from scripts.sweeps import lee2019_mi_summary
from scripts.sweeps import replication_electrode_maps as replication
from scripts.sweeps.causal_alignment_late_block_summary import add_holm, paired_test

LEE = "Lee2019_MI"
CHO = "Cho2017"
LEE_SUBSET = "Lee2019_MI-sensorimotor20"
LEE_SUBSET_BATCH_11 = "Lee2019_MI-sensorimotor20-batch-11-subjects"
CHO_SUBSET = "Cho2017-sensorimotor20"
BATCH_11_SUFFIX = "-batch-11-subjects"
MODELS = replication.MODELS
CROSS_VALIDATION_JOBS = {
    LEE: "lee2019-mi-spdnet-cross-validation",
    LEE_SUBSET: "lee2019-mi-sensorimotor20-spdnet-cross-validation",
    CHO: "cho2017-spdnet-cross-validation",
    CHO_SUBSET: "cho2017-sensorimotor20-spdnet-cross-validation",
}
# Cross-validation tables written by this module (the Lee2019_MI tables are written by batch 11).
NEW_CROSS_VALIDATION = (LEE_SUBSET, CHO, CHO_SUBSET)
CAUSAL_ALIGNMENT_JOBS = {
    LEE: "lee2019-mi-causal-alignment",
    LEE_SUBSET: "lee2019-mi-sensorimotor20-causal-alignment",
    LEE_SUBSET_BATCH_11: "lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment",
}
NEW_CAUSAL_ALIGNMENT = (LEE_SUBSET, LEE_SUBSET_BATCH_11)
ELECTRODE_MAP_JOBS = {
    LEE: replication.DATASET_JOBS[LEE],
    LEE_SUBSET: {"mdm": "lee2019-mi-sensorimotor20-mdm-electrode-maps",
                 "spdnet": "lee2019-mi-sensorimotor20-spdnet-electrode-maps"},
    CHO: replication.DATASET_JOBS[CHO],
    CHO_SUBSET: {"mdm": "cho2017-sensorimotor20-mdm-electrode-maps",
                 "spdnet": "cho2017-sensorimotor20-spdnet-electrode-maps"},
}
NEW_ELECTRODE_MAPS = (LEE_SUBSET, CHO_SUBSET)
# Dataset with all the electrodes: (subset for the jobs per subject, subset for the causal alignment).
MONTAGES = {LEE: (LEE_SUBSET, LEE_SUBSET_BATCH_11), CHO: (CHO_SUBSET, None)}
PRIMARY_FAMILY = "montage"
SECONDARY_FAMILY = "montage_other"
SUBSET_FAMILY = "subset_against_zero"
ALL_ELECTRODES = "all_electrodes"
ZERO = "zero"
# (measure, reference, holm_family, datasets): the readings of results/sweeps/README.md, section 23.
MONTAGE_COMPARISONS = (
    ("mdm_cross_validation_accuracy", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE, CHO)),
    ("spdnet_cross_validation_accuracy", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE, CHO)),
    ("spdnet_rotated_minus_recentred_offline", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE,)),
    ("spdnet_rotated_minus_recentred_incremental", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE,)),
    ("mdm_rank_one_to_gradient_median", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE, CHO)),
    ("spdnet_rank_one_to_gradient_median", ALL_ELECTRODES, PRIMARY_FAMILY, (LEE, CHO)),
    ("mdm_rotated_minus_recentred_offline", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE,)),
    ("mdm_rotated_minus_recentred_incremental", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE,)),
    ("mdm_rank_one_flip_share", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE, CHO)),
    ("spdnet_rank_one_flip_share", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE, CHO)),
    ("mdm_split_test_accuracy", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE, CHO)),
    ("spdnet_split_test_accuracy", ALL_ELECTRODES, SECONDARY_FAMILY, (LEE, CHO)),
    ("spdnet_rotated_minus_recentred_offline", ZERO, SUBSET_FAMILY, (LEE,)),
    ("spdnet_rotated_minus_recentred_incremental", ZERO, SUBSET_FAMILY, (LEE,)),
    ("mdm_rotated_minus_recentred_offline", ZERO, SUBSET_FAMILY, (LEE,)),
    ("mdm_rotated_minus_recentred_incremental", ZERO, SUBSET_FAMILY, (LEE,)),
)
ALIGNMENTS = {"offline": "offline_session_two", "incremental": "incremental_identity"}


def cross_validation_tables(dataset: str, folds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three cross-validation tables of batch 11, with the prefix of ``dataset``."""
    from scripts.sweeps import datasets

    prefix = datasets.settings(dataset).file_prefix
    tables = lee2019_mi_summary.merge_cross_validation(folds)
    renamed = {}
    for name, table in tables.items():
        new_name = name.replace("lee2019_mi_", f"{prefix}_", 1)
        renamed[new_name] = table
    return renamed


def causal_alignment_tables(dataset: str, rows: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The causal alignment tables of batch 11 for ``dataset``, and the run scores."""
    from scripts.sweeps import datasets

    prefix = datasets.settings(dataset).file_prefix
    trials, runs = lee2019_mi_summary.causal_runs(rows)
    kept_mask = trials["alignment"].isin(lee2019_mi_summary.TRIAL_ALIGNMENTS)
    kept_rows = trials[kept_mask]
    kept_trials = kept_rows.reset_index(drop=True)
    tables = {
        f"{prefix}_causal_alignment_trials.csv.gz": kept_trials,
        f"{prefix}_causal_alignment_runs.csv.gz": runs,
        f"{prefix}_causal_alignment_summary.csv": causal_base.summarise_runs(runs),
        f"{prefix}_causal_alignment_trial_bins.csv": causal_base.summarise_trial_bins(trials),
        f"{prefix}_causal_alignment_comparisons.csv": lee2019_mi_summary.comparison_table(runs, dataset),
    }
    return tables, runs


def batch_11_trials(trials: pd.DataFrame, subjects) -> pd.DataFrame:
    """Rows of the subjects ``subjects`` only."""
    kept = trials["subject"].isin(subjects)
    return trials[kept].reset_index(drop=True)


def electrode_map_trials(loaded: dict) -> dict:
    """Trial rows of the electrode map jobs by (dataset label, model).

    When the Lee2019_MI subset keeps more subjects than batch 11, the rows of
    the subjects of batch 11 also get the label ``<subset>-batch-11-subjects``.
    """
    from scripts.sweeps import datasets

    batch_11_subjects = datasets.settings(LEE).subjects
    trials_by_label = {}
    for dataset, jobs in ELECTRODE_MAP_JOBS.items():
        for model in MODELS:
            trials = loaded.get(jobs[model])
            if trials is None:
                continue
            trials_by_label[(dataset, model)] = trials
            if dataset != LEE_SUBSET:
                continue
            subjects = set(trials["subject"].unique())
            if subjects == set(batch_11_subjects):
                continue
            label = f"{dataset}{BATCH_11_SUFFIX}"
            trials_by_label[(label, model)] = batch_11_trials(trials, batch_11_subjects)
    return trials_by_label


def rotation_measures(runs: pd.DataFrame) -> dict[str, pd.Series]:
    """Rotated minus recentred balanced accuracy of each subject (mean of the seeds), per classifier."""
    measures = {}
    for classifier in causal_base.CLASSIFIERS:
        column = f"{classifier}_balanced_accuracy"
        for name, alignment in ALIGNMENTS.items():
            rotated = lee2019_mi_summary.subject_means(runs, "rotated", alignment, column)
            recentred = lee2019_mi_summary.subject_means(runs, "recentred", alignment, column)
            measures[f"{classifier}_rotated_minus_recentred_{name}"] = rotated - recentred
    return measures


def subject_measures(dataset: str, causal_dataset: str | None, cross_validation: dict, causal_runs: dict,
                     rank_one: pd.DataFrame) -> dict[str, pd.Series]:
    """Every measure of `MONTAGE_COMPARISONS` for one dataset label, indexed by subject."""
    measures = {}
    subjects = cross_validation.get(dataset)
    if subjects is not None:
        indexed = subjects.set_index("subject")
        measures["mdm_cross_validation_accuracy"] = indexed["mdm_accuracy"].astype(float)
        measures["spdnet_cross_validation_accuracy"] = indexed["spdnet_accuracy_mean"].astype(float)
    if causal_dataset is not None and causal_dataset in causal_runs:
        measures.update(rotation_measures(causal_runs[causal_dataset]))
    if not rank_one.empty:
        selected_dataset = rank_one[rank_one["dataset"] == dataset]
        for model in MODELS:
            selected = selected_dataset[selected_dataset["model"] == model].set_index("subject")
            if selected.empty:
                continue
            measures[f"{model}_rank_one_to_gradient_median"] = selected["rank_one_to_gradient_median"]
            measures[f"{model}_rank_one_flip_share"] = selected["rank_one_flip_share"]
            measures[f"{model}_split_test_accuracy"] = selected["test_accuracy"]
    return measures


def montage_comparisons(cross_validation: dict, causal_runs: dict, rank_one: pd.DataFrame) -> pd.DataFrame:
    """Paired differences of `MONTAGE_COMPARISONS`, Holm correction per dataset and family."""
    rows = []
    for dataset, (subset, causal_subset) in MONTAGES.items():
        full = subject_measures(dataset, dataset, cross_validation, causal_runs, rank_one)
        reduced = subject_measures(subset, causal_subset, cross_validation, causal_runs, rank_one)
        for measure, reference, family, names in MONTAGE_COMPARISONS:
            if dataset not in names or measure not in reduced:
                continue
            first = reduced[measure]
            if reference == ALL_ELECTRODES:
                if measure not in full:
                    continue
                second = full[measure]
                common = first.index.intersection(second.index)
                first = first.loc[common]
                second = second.loc[common]
            else:
                if measure in full:
                    first = first.loc[first.index.intersection(full[measure].index)]
                second = pd.Series(0.0, index=first.index)
            row = {"dataset": dataset, "subset": subset, "measure": measure, "reference": reference,
                   "holm_family": family, "mean": float(first.mean()), "reference_mean": float(second.mean())}
            row.update(paired_test(first, second))
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return add_holm(table, ["dataset", "holm_family"])


def merge_sensorimotor20(loaded: dict) -> dict[str, pd.DataFrame]:
    """All the tables of batch 13 from the loaded jobs (a job without results is skipped)."""
    from scripts.sweeps.merge_results import summarise_cross_validation

    tables = {}
    cross_validation = {}
    for dataset, job in CROSS_VALIDATION_JOBS.items():
        folds = loaded.get(job)
        if folds is None:
            continue
        cross_validation[dataset] = summarise_cross_validation(folds)
        if dataset in NEW_CROSS_VALIDATION:
            tables.update(cross_validation_tables(dataset, folds))
    causal_runs = {}
    for dataset, job in CAUSAL_ALIGNMENT_JOBS.items():
        rows = loaded.get(job)
        if rows is None:
            continue
        if dataset in NEW_CAUSAL_ALIGNMENT:
            dataset_tables, runs = causal_alignment_tables(dataset, rows)
            tables.update(dataset_tables)
        else:
            _, runs = lee2019_mi_summary.causal_runs(rows)
        causal_runs[dataset] = runs
    trials_by_label = electrode_map_trials(loaded)
    for (label, model), trials in trials_by_label.items():
        if label in NEW_ELECTRODE_MAPS:
            job = ELECTRODE_MAP_JOBS[label][model]
            tables.update(replication.dataset_tables(label, model, trials, job=job))
    new_jobs = [job for dataset, job in CROSS_VALIDATION_JOBS.items() if dataset in NEW_CROSS_VALIDATION]
    new_jobs += [job for dataset, job in CAUSAL_ALIGNMENT_JOBS.items() if dataset in NEW_CAUSAL_ALIGNMENT]
    for dataset in NEW_ELECTRODE_MAPS:
        new_jobs += list(ELECTRODE_MAP_JOBS[dataset].values())
    if all(loaded.get(job) is None for job in new_jobs):
        return tables
    rank_one = pd.DataFrame()
    if trials_by_label:
        labels = []
        for label, _ in trials_by_label:
            if label not in labels:
                labels.append(label)
        subjects = replication.subject_table(trials_by_label)
        rank_one = replication.rank_one_subject_table(trials_by_label)
        tables["sensorimotor20_electrode_maps_subjects.csv"] = subjects
        comparisons = replication.comparison_table(subjects, labels)
        rank_one_summary = replication.rank_one_summary(trials_by_label, rank_one)
        tables["sensorimotor20_electrode_maps_comparisons.csv"] = comparisons
        tables["sensorimotor20_rank_one_subjects.csv"] = rank_one
        tables["sensorimotor20_rank_one_summary.csv"] = rank_one_summary
    tables["sensorimotor20_montage_comparisons.csv"] = montage_comparisons(cross_validation, causal_runs,
                                                                           rank_one)
    return tables
