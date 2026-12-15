"""Merged tables of batch 14: the control montage of 20 electrodes away from the motor cortex.

Batch 14 runs the protocols of batch 13 on the datasets of the control
montage (`scripts.sweeps.datasets.CONTROL20`). `merge_results.merge_all`
calls `merge_control20` with the loaded jobs.

Tables of each new dataset, with ``<prefix>`` the ``file_prefix`` of the
dataset:

- ``<prefix>_spdnet_cross_validation_folds.csv``, ``..._subjects.csv``,
  ``..._summary.csv``: the tables of the cross-validation of batch 11;
- ``<prefix>_causal_alignment_*``: the tables of the causal alignment of
  batch 11, for ``Lee2019_MI-control20-batch-11-subjects``;
- ``<prefix>_<model>_electrode_maps_summary.csv``: flips, distance ratios
  and checks of each direction (`electrode_map_summary.summarise_directions`);
- ``<prefix>_<model>_electrode_maps_trials.csv.gz``: the trial rows without
  the columns per electrode and per whitened coordinate. The energy shares
  of the motor electrodes are not computed: the control montage has none.

Tables of all the montages together (``control20_*``):

- ``control20_rank_one_subjects.csv`` and ``control20_rank_one_summary.csv``:
  flips and distance ratios of the gradient axis, as in batches 12 and 13,
  for the datasets of the control montage. The rows of the subjects of
  batch 11 also get the label ``Lee2019_MI-control20-batch-11-subjects`` when
  the Lee2019_MI control dataset keeps more subjects;
- ``control20_montage_comparisons.csv``: paired differences over the
  subjects of `COMPARISONS` (``montage`` minus ``reference``). For each
  dataset and measure, every comparison uses the same subjects: the subjects
  that have the measure for each montage that has it. Lee2019_MI: also only
  the subjects of batch 11. Columns: the two means, the mean difference, its
  standard error, the t statistic, the 95 % Student interval, the subjects
  above and below 0, the two-sided p-value of the paired t test and its Holm
  correction inside each dataset and ``holm_family``;
- ``control20_readings.csv``: one row per dataset and measure of
  `PRIMARY_MEASURES`, the reading of `reading` (results/sweeps/README.md,
  section 24) from the three differences of the families
  `SENSORIMOTOR_FAMILY` and `PRIMARY_FAMILY`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.sweeps import electrode_map_summary
from scripts.sweeps import lee2019_mi_summary
from scripts.sweeps import replication_electrode_maps as replication
from scripts.sweeps import sensorimotor20_summary as sensorimotor
from scripts.sweeps.causal_alignment_late_block_summary import add_holm, paired_test

LEE = "Lee2019_MI"
CHO = "Cho2017"
LEE_SENSORIMOTOR = sensorimotor.LEE_SUBSET
LEE_SENSORIMOTOR_BATCH_11 = sensorimotor.LEE_SUBSET_BATCH_11
CHO_SENSORIMOTOR = sensorimotor.CHO_SUBSET
LEE_CONTROL = "Lee2019_MI-control20"
LEE_CONTROL_BATCH_11 = "Lee2019_MI-control20-batch-11-subjects"
CHO_CONTROL = "Cho2017-control20"
BATCH_11_SUFFIX = sensorimotor.BATCH_11_SUFFIX
MODELS = replication.MODELS
CROSS_VALIDATION_JOBS = {
    **sensorimotor.CROSS_VALIDATION_JOBS,
    LEE_CONTROL: "lee2019-mi-control20-spdnet-cross-validation",
    CHO_CONTROL: "cho2017-control20-spdnet-cross-validation",
}
CAUSAL_ALIGNMENT_JOBS = {
    LEE: sensorimotor.CAUSAL_ALIGNMENT_JOBS[LEE],
    LEE_SENSORIMOTOR_BATCH_11: sensorimotor.CAUSAL_ALIGNMENT_JOBS[LEE_SENSORIMOTOR_BATCH_11],
    LEE_CONTROL_BATCH_11: "lee2019-mi-control20-batch-11-subjects-causal-alignment",
}
ELECTRODE_MAP_JOBS = {
    **sensorimotor.ELECTRODE_MAP_JOBS,
    LEE_CONTROL: {"mdm": "lee2019-mi-control20-mdm-electrode-maps",
                  "spdnet": "lee2019-mi-control20-spdnet-electrode-maps"},
    CHO_CONTROL: {"mdm": "cho2017-control20-mdm-electrode-maps",
                  "spdnet": "cho2017-control20-spdnet-electrode-maps"},
}
NEW_CROSS_VALIDATION = (LEE_CONTROL, CHO_CONTROL)
NEW_CAUSAL_ALIGNMENT = (LEE_CONTROL_BATCH_11,)
NEW_ELECTRODE_MAPS = (LEE_CONTROL, CHO_CONTROL)
ALL = "all_electrodes"
SENSORIMOTOR = "sensorimotor20"
CONTROL = "control20"
ZERO = "zero"
# Labels of each montage: (dataset of the jobs per subject, dataset of the causal alignment).
MONTAGES = {
    LEE: {ALL: (LEE, LEE), SENSORIMOTOR: (LEE_SENSORIMOTOR, LEE_SENSORIMOTOR_BATCH_11),
          CONTROL: (LEE_CONTROL, LEE_CONTROL_BATCH_11)},
    CHO: {ALL: (CHO, None), SENSORIMOTOR: (CHO_SENSORIMOTOR, None), CONTROL: (CHO_CONTROL, None)},
}
PRIMARY_FAMILY = "control_montage"
SECONDARY_FAMILY = "control_montage_other"
SENSORIMOTOR_FAMILY = "sensorimotor_same_subjects"
ZERO_FAMILY = "control_against_zero"
# (measure, datasets): the measures of the readings of results/sweeps/README.md, section 24.
PRIMARY_MEASURES = (
    ("mdm_cross_validation_accuracy", (LEE, CHO)),
    ("spdnet_cross_validation_accuracy", (LEE, CHO)),
    ("spdnet_rotated_minus_recentred_offline", (LEE,)),
    ("spdnet_rotated_minus_recentred_incremental", (LEE,)),
    ("mdm_rank_one_to_gradient_median", (LEE, CHO)),
    ("spdnet_rank_one_to_gradient_median", (LEE, CHO)),
)
SECONDARY_MEASURES = (
    ("mdm_rotated_minus_recentred_offline", (LEE,)),
    ("mdm_rotated_minus_recentred_incremental", (LEE,)),
    ("mdm_rank_one_flip_share", (LEE, CHO)),
    ("spdnet_rank_one_flip_share", (LEE, CHO)),
    ("mdm_split_test_accuracy", (LEE, CHO)),
    ("spdnet_split_test_accuracy", (LEE, CHO)),
)
ROTATION_MEASURES = (
    ("spdnet_rotated_minus_recentred_offline", (LEE,)),
    ("spdnet_rotated_minus_recentred_incremental", (LEE,)),
    ("mdm_rotated_minus_recentred_offline", (LEE,)),
    ("mdm_rotated_minus_recentred_incremental", (LEE,)),
)


def comparison_plan() -> tuple:
    """(measure, montage, reference, holm_family, datasets) of every comparison, in the order of the table."""
    plan = []
    for measure, names in PRIMARY_MEASURES:
        plan.append((measure, CONTROL, ALL, PRIMARY_FAMILY, names))
        plan.append((measure, CONTROL, SENSORIMOTOR, PRIMARY_FAMILY, names))
    for measure, names in SECONDARY_MEASURES:
        plan.append((measure, CONTROL, ALL, SECONDARY_FAMILY, names))
        plan.append((measure, CONTROL, SENSORIMOTOR, SECONDARY_FAMILY, names))
    for measure, names in PRIMARY_MEASURES:
        plan.append((measure, SENSORIMOTOR, ALL, SENSORIMOTOR_FAMILY, names))
    for measure, names in ROTATION_MEASURES:
        plan.append((measure, CONTROL, ZERO, ZERO_FAMILY, names))
    return tuple(plan)


COMPARISONS = comparison_plan()
SIGNIFICANCE = 0.05
# Readings of results/sweeps/README.md, section 24.
DIMENSION = "dimension"
POSITION = "position"
INTERMEDIATE = "intermediate"
NOT_SHOWN = "not_shown"
NO_SENSORIMOTOR_EFFECT = "no_sensorimotor_effect"


def compact_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Trial rows without the columns per electrode and per whitened coordinate."""
    names = electrode_map_summary.electrode_names(trials)
    coordinates = electrode_map_summary.axis_names(trials)
    removed = []
    for prefix in replication.ELECTRODE_PREFIXES:
        removed += [f"{prefix}_{name}" for name in names]
    for prefix in replication.AXIS_PREFIXES:
        removed += [f"{prefix}_{label}" for label in coordinates]
    return trials.drop(columns=removed)


def electrode_map_tables(dataset: str, model: str, trials: pd.DataFrame, job: str) -> dict[str, pd.DataFrame]:
    """Direction summary and compact trial table of one control dataset and model."""
    from scripts.sweeps import datasets
    from scripts.sweeps.merge_results import require_ok_status

    prefix = datasets.settings(dataset).file_prefix
    require_ok_status(trials, job)
    summary = electrode_map_summary.summarise_directions(trials, model)
    return {
        f"{prefix}_{model}_electrode_maps_trials.csv.gz": compact_trials(trials),
        f"{prefix}_{model}_electrode_maps_summary.csv": summary,
    }


def electrode_map_trials(loaded: dict) -> dict:
    """Trial rows of the electrode map jobs by (dataset label, model), every montage.

    When the Lee2019_MI control dataset keeps more subjects than batch 11,
    the rows of the subjects of batch 11 also get the label
    ``<dataset>-batch-11-subjects``.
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
            if dataset != LEE_CONTROL:
                continue
            subjects = set(trials["subject"].unique())
            if subjects == set(batch_11_subjects):
                continue
            label = f"{dataset}{BATCH_11_SUFFIX}"
            trials_by_label[(label, model)] = sensorimotor.batch_11_trials(trials, batch_11_subjects)
    return trials_by_label


def montage_measures(cross_validation: dict, causal_runs: dict, rank_one: pd.DataFrame) -> dict:
    """Measures of each dataset and montage by subject: ``{dataset: {montage: {measure: Series}}}``."""
    measures = {}
    for dataset, montages in MONTAGES.items():
        measures[dataset] = {}
        for montage, (label, causal_label) in montages.items():
            values = sensorimotor.subject_measures(label, causal_label, cross_validation, causal_runs,
                                                   rank_one)
            measures[dataset][montage] = values
    return measures


def common_subjects(dataset: str, measure: str, montages: dict) -> pd.Index:
    """Subjects that have ``measure`` for every montage that has it (and of batch 11 for Lee2019_MI)."""
    from scripts.sweeps import datasets

    common = None
    for values in montages.values():
        if measure not in values:
            continue
        found = values[measure].dropna()
        index = found.index
        if common is None:
            common = index
        else:
            common = common.intersection(index)
    if common is None:
        return pd.Index([])
    if dataset == LEE:
        batch_11 = pd.Index(datasets.settings(LEE).subjects)
        common = common.intersection(batch_11)
    return common.sort_values()


def montage_comparisons(cross_validation: dict, causal_runs: dict, rank_one: pd.DataFrame) -> pd.DataFrame:
    """Paired differences of `COMPARISONS`, Holm correction per dataset and family."""
    measures = montage_measures(cross_validation, causal_runs, rank_one)
    rows = []
    for dataset, montages in measures.items():
        for measure, montage, reference, family, names in COMPARISONS:
            if dataset not in names:
                continue
            first_values = montages[montage]
            if measure not in first_values:
                continue
            subjects = common_subjects(dataset, measure, montages)
            first_measure = first_values[measure]
            first = first_measure.loc[subjects]
            if reference == ZERO:
                second = pd.Series(0.0, index=subjects)
            else:
                reference_values = montages[reference]
                if measure not in reference_values:
                    continue
                reference_measure = reference_values[measure]
                second = reference_measure.loc[subjects]
            label = MONTAGES[dataset][montage][0]
            row = {"dataset": dataset, "montage": montage, "montage_dataset": label, "measure": measure,
                   "reference": reference, "holm_family": family, "mean": float(first.mean()),
                   "reference_mean": float(second.mean())}
            row.update(paired_test(first, second))
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return add_holm(table, ["dataset", "holm_family"])


def shown_sign(row) -> int:
    """Sign of a difference shown by its Holm-corrected p-value (0 when it is not shown or absent)."""
    if row is None:
        return 0
    holm = row["p_value_holm"]
    if np.isnan(holm) or holm >= SIGNIFICANCE:
        return 0
    return int(np.sign(row["difference"]))


def reading(sensorimotor_sign: int, control_sign: int, between_sign: int) -> str:
    """Reading of one measure from three signs (+1, -1, or 0 when the difference is not shown).

    ``sensorimotor_sign``: sensorimotor20 minus all the electrodes;
    ``control_sign``: control20 minus all the electrodes;
    ``between_sign``: control20 minus sensorimotor20.
    """
    if sensorimotor_sign == 0:
        return NO_SENSORIMOTOR_EFFECT
    if control_sign == sensorimotor_sign:
        if between_sign == -sensorimotor_sign:
            return INTERMEDIATE
        return DIMENSION
    if between_sign == -sensorimotor_sign:
        return POSITION
    return NOT_SHOWN


def find_row(comparisons: pd.DataFrame, dataset: str, measure: str, montage: str, reference: str):
    """The comparison row of ``montage`` against ``reference`` for one measure, or None."""
    dataset_mask = comparisons["dataset"] == dataset
    measure_mask = comparisons["measure"] == measure
    montage_mask = comparisons["montage"] == montage
    reference_mask = comparisons["reference"] == reference
    mask = dataset_mask & measure_mask & montage_mask & reference_mask
    selected = comparisons[mask]
    if selected.empty:
        return None
    return selected.iloc[0]


def readings_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset and primary measure: the three differences, their Holm p-values and the reading.

    ``control_share_of_sensorimotor_effect`` is (control20 - all) / (sensorimotor20 - all), without
    an interval.
    """
    rows = []
    for dataset in MONTAGES:
        for measure, names in PRIMARY_MEASURES:
            if dataset not in names:
                continue
            sensorimotor_row = find_row(comparisons, dataset, measure, SENSORIMOTOR, ALL)
            control_row = find_row(comparisons, dataset, measure, CONTROL, ALL)
            between_row = find_row(comparisons, dataset, measure, CONTROL, SENSORIMOTOR)
            if sensorimotor_row is None or control_row is None or between_row is None:
                continue
            row = {"dataset": dataset, "measure": measure, "subjects": int(control_row["subjects"])}
            pairs = (("sensorimotor_minus_all", sensorimotor_row), ("control_minus_all", control_row),
                     ("control_minus_sensorimotor", between_row))
            for name, found in pairs:
                row[f"{name}_difference"] = float(found["difference"])
                row[f"{name}_lower_95"] = float(found["lower_95"])
                row[f"{name}_upper_95"] = float(found["upper_95"])
                row[f"{name}_p_value_holm"] = float(found["p_value_holm"])
                row[f"{name}_shown_sign"] = shown_sign(found)
            effect = row["sensorimotor_minus_all_difference"]
            share = np.nan
            if effect != 0:
                share = row["control_minus_all_difference"] / effect
            row["control_share_of_sensorimotor_effect"] = share
            sensorimotor_sign = row["sensorimotor_minus_all_shown_sign"]
            control_sign = row["control_minus_all_shown_sign"]
            between_sign = row["control_minus_sensorimotor_shown_sign"]
            row["reading"] = reading(sensorimotor_sign, control_sign, between_sign)
            rows.append(row)
    return pd.DataFrame(rows)


def merge_control20(loaded: dict) -> dict[str, pd.DataFrame]:
    """All the tables of batch 14 from the loaded jobs (no table when no job of batch 14 has results)."""
    from scripts.sweeps.merge_results import summarise_cross_validation

    new_jobs = [CROSS_VALIDATION_JOBS[dataset] for dataset in NEW_CROSS_VALIDATION]
    new_jobs += [CAUSAL_ALIGNMENT_JOBS[dataset] for dataset in NEW_CAUSAL_ALIGNMENT]
    for dataset in NEW_ELECTRODE_MAPS:
        new_jobs += list(ELECTRODE_MAP_JOBS[dataset].values())
    if all(loaded.get(job) is None for job in new_jobs):
        return {}
    tables = {}
    cross_validation = {}
    for dataset, job in CROSS_VALIDATION_JOBS.items():
        folds = loaded.get(job)
        if folds is None:
            continue
        cross_validation[dataset] = summarise_cross_validation(folds)
        if dataset in NEW_CROSS_VALIDATION:
            tables.update(sensorimotor.cross_validation_tables(dataset, folds))
    causal_runs = {}
    for dataset, job in CAUSAL_ALIGNMENT_JOBS.items():
        rows = loaded.get(job)
        if rows is None:
            continue
        if dataset in NEW_CAUSAL_ALIGNMENT:
            dataset_tables, runs = sensorimotor.causal_alignment_tables(dataset, rows)
            tables.update(dataset_tables)
        else:
            _, runs = lee2019_mi_summary.causal_runs(rows)
        causal_runs[dataset] = runs
    trials_by_label = electrode_map_trials(loaded)
    for (label, model), trials in trials_by_label.items():
        if label in NEW_ELECTRODE_MAPS:
            job = ELECTRODE_MAP_JOBS[label][model]
            tables.update(electrode_map_tables(label, model, trials, job))
    rank_one = pd.DataFrame()
    if trials_by_label:
        rank_one = replication.rank_one_subject_table(trials_by_label)
        control_labels = [key for key in trials_by_label if key[0].startswith(NEW_ELECTRODE_MAPS)]
        control_trials = {key: trials_by_label[key] for key in control_labels}
        if control_trials:
            dataset_names = rank_one["dataset"].str
            control_mask = dataset_names.startswith(NEW_ELECTRODE_MAPS)
            control_rank_one = rank_one[control_mask].reset_index(drop=True)
            summary = replication.rank_one_summary(control_trials, control_rank_one)
            tables["control20_rank_one_subjects.csv"] = control_rank_one
            tables["control20_rank_one_summary.csv"] = summary
    comparisons = montage_comparisons(cross_validation, causal_runs, rank_one)
    tables["control20_montage_comparisons.csv"] = comparisons
    if not comparisons.empty:
        tables["control20_readings.csv"] = readings_table(comparisons)
    return tables
