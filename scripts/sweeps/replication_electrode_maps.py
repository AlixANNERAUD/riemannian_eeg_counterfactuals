"""Merged tables of batch 12: electrode maps and rank-one counterfactuals on Lee2019_MI and Cho2017.

The jobs of batch 12 run the modules of jobs 20 and 21 (`mdm_electrode_maps`,
`spdnet_electrode_maps`) on two more datasets, with the splits, network
seeds, trials and budget of BNCI2014_001. `merge_results.merge_all` calls
`merge_replication` with the loaded jobs.

Tables of each new dataset, with ``<prefix>`` the ``file_prefix`` of the
dataset (`scripts.sweeps.datasets`) and ``<model>`` = ``mdm`` or ``spdnet``:

- ``<prefix>_<model>_electrode_maps_summary.csv``,
  ``<prefix>_<model>_electrode_maps_electrodes.csv``,
  ``<prefix>_<model>_pattern_maps.csv`` and
  ``<prefix>_<model>_pattern_agreement.csv``: the tables of section 18
  (`scripts.sweeps.electrode_map_summary`), for the new dataset;
- ``<prefix>_<model>_electrode_maps_trials.csv.gz``: the trial rows without
  the columns per electrode and per whitened coordinate (size of the
  repository), with the energy shares of `TRIAL_REGIONS` added for the
  normalised pattern, the normalised filter and the pattern of the random
  axis. The complete rows stay in the result files of the tasks.

Tables of the three datasets together (BNCI2014_001 from jobs 20 and 21):

- ``replication_electrode_maps_subjects.csv``: one row per dataset, model,
  subject and source (``pattern``: normalised pattern of method 1,
  ``filter``: normalised filter of method 1, ``random``: normalised pattern
  of the random axis). The energy map of a subject is the mean of ``x_i^2``
  over its successful rank-one counterfactuals (both target classes, every
  split and network seed), for the unit vectors ``x`` of the source. Columns:
  the energy shares of the motor areas, the ranks of C3 and C4, the first
  electrode, and the explained share of the leading pattern;
- ``replication_electrode_maps_comparisons.csv``: paired differences over
  the subjects of `COMPARISONS` (for example the motor share of the pattern
  minus the motor share of the filter), with the 95 % Student interval, the
  two-sided p-value of the paired t test and its Holm correction inside each
  dataset and ``holm_family``;
- ``replication_rank_one_subjects.csv``: one row per dataset, model and
  subject: flips and distance ratios of the gradient axis (method 1);
- ``replication_rank_one_summary.csv``: one row per dataset and model:
  pooled flips and distance ratios (as sections 1 and 3 of
  results/sweeps/README.md), and the mean over the subjects of the flip share
  of the gradient axis with its 95 % Student interval.

Distance ratios of one trial: ``rank_one_to_reference`` (MDM only), the flip
distance of the gradient axis divided by the flip distance of the reference
geodesic (an infinite ratio when the gradient axis fails, as in section 1);
``rank_one_to_budget``, the flip distance divided by the budget (infinite on
failure, as in section 3); ``rank_one_to_gradient``, divided by the flip
distance of the full gradient (only the trials where both flip, as in
section 17).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import datasets, electrode_map_summary
from scripts.sweeps.causal_alignment_late_block_summary import holm_adjust, paired_test

MODELS = ("mdm", "spdnet")
DATASET_JOBS = {
    "BNCI2014_001": {"mdm": "mdm-electrode-maps", "spdnet": "spdnet-electrode-maps"},
    "Lee2019_MI": {"mdm": "lee2019-mi-mdm-electrode-maps", "spdnet": "lee2019-mi-spdnet-electrode-maps"},
    "Cho2017": {"mdm": "cho2017-mdm-electrode-maps", "spdnet": "cho2017-spdnet-electrode-maps"},
}
NEW_DATASETS = ("Lee2019_MI", "Cho2017")
TRIAL_KEYS = {"mdm": ["subject", "split_seed", "trial_index"],
              "spdnet": ["subject", "split_seed", "network_seed", "trial_index"]}
# Unit vectors of method 1 and of the random axis, by source name: the prefix of their columns.
SOURCES = {"pattern": "pattern", "filter": "filter", "random": "random_pattern"}
# Columns per electrode or per whitened coordinate, removed from the compact trial tables.
ELECTRODE_PREFIXES = ("riemannian_share", "power_change_db", "pattern", "raw_pattern", "filter",
                      "random_pattern", "random_raw_pattern")
AXIS_PREFIXES = ("whitened_axis", "random_whitened_axis")
REGIONS = {
    "central": electrode_map_summary.CENTRAL,
    "c3_c4": ("C3", "C4"),
    "left_central": electrode_map_summary.LEFT_CENTRAL,
    "right_central": electrode_map_summary.RIGHT_CENTRAL,
}
TRIAL_REGIONS = ("central", "c3_c4")
PATTERN_FAMILY = "pattern_location"
LATERALITY_FAMILY = "laterality"
# (measure, source, reference source or region, holm_family). The difference is
# measure(source) - measure(reference source) for a source comparison, and
# the share of the right motor area minus the share of the left one for the laterality.
COMPARISONS = (
    ("central_energy_share", "pattern", "random", PATTERN_FAMILY),
    ("central_energy_share", "pattern", "filter", PATTERN_FAMILY),
    ("c3_c4_energy_share", "pattern", "random", PATTERN_FAMILY),
    ("c3_c4_energy_share", "pattern", "filter", PATTERN_FAMILY),
    ("right_minus_left_central_energy_share", "pattern", "none", LATERALITY_FAMILY),
)
CONFIDENCE = 0.95


def rank_one_rows(trials: pd.DataFrame) -> pd.DataFrame:
    """Successful rank-one rows (method 1), the rows with a counterfactual and its maps."""
    rank_one = trials["direction"] == "gradient_rank1"
    success = trials["success"].astype(bool)
    return trials[rank_one & success]


def energy_map(rows: pd.DataFrame, prefix: str, names) -> np.ndarray:
    """Mean of ``x_i^2`` over the unit vectors ``x`` of the rows (columns ``<prefix>_<electrode>``)."""
    vectors = electrode_map_summary.electrode_matrix(rows, prefix, names)
    return np.mean(vectors ** 2, axis=0)


def region_shares(energy: np.ndarray, names) -> dict:
    """Share of an energy map on each region of `REGIONS`, ``<region>_energy_share``."""
    shares = {}
    for region, electrodes in REGIONS.items():
        shares[f"{region}_energy_share"] = electrode_map_summary.region_share(energy, names, electrodes)
    return shares


def source_row(rows: pd.DataFrame, prefix: str, names) -> dict:
    """Energy shares, ranks of C3 and C4, first electrode and explained share of one source."""
    names = np.asarray(names)
    energy = energy_map(rows, prefix, names)
    vectors = electrode_map_summary.electrode_matrix(rows, prefix, names)
    _, eigenvalues = electrode_map_summary.leading_pattern(vectors)
    energy_ranks = electrode_map_summary.ranks(energy)
    row = {"trials": len(rows), "electrodes": len(names), **region_shares(energy, names)}
    uniform_central = len(electrode_map_summary.CENTRAL) / len(names)
    row["uniform_central_energy_share"] = uniform_central
    row["right_minus_left_central_energy_share"] = (row["right_central_energy_share"]
                                                    - row["left_central_energy_share"])
    for electrode in ("C3", "C4"):
        position = int(np.flatnonzero(names == electrode)[0])
        lower_name = electrode.lower()
        row[f"{lower_name}_energy_rank"] = int(energy_ranks[position])
    row["best_c3_c4_rank"] = min(row["c3_energy_rank"], row["c4_energy_rank"])
    top_position = int(np.argmax(energy))
    row["top_electrode"] = str(names[top_position])
    row["explained_share"] = float(eigenvalues[0])
    return row


def subject_table(trials_by_dataset: dict) -> pd.DataFrame:
    """One row per dataset, model, subject and source (`SOURCES`), from the successful rank-one rows."""
    rows = []
    for (dataset, model), trials in trials_by_dataset.items():
        names = electrode_map_summary.electrode_names(trials)
        found = rank_one_rows(trials)
        for subject, group in found.groupby("subject"):
            for source, prefix in SOURCES.items():
                summary = source_row(group, prefix, names)
                rows.append({"dataset": dataset, "model": model, "subject": int(subject), "source": source,
                             **summary})
    return pd.DataFrame(rows)


def subject_values(subjects: pd.DataFrame, dataset: str, model: str, source: str, measure: str) -> pd.Series:
    """One measure of one source, indexed by subject."""
    selected = subjects[(subjects["dataset"] == dataset) & (subjects["model"] == model)
                        & (subjects["source"] == source)]
    values = selected.set_index("subject")[measure]
    return values.astype(float)


def comparison_table(subjects: pd.DataFrame, dataset_names=None) -> pd.DataFrame:
    """Paired differences of `COMPARISONS` over the subjects, Holm correction per dataset and family.

    ``dataset_names`` gives the values of the column ``dataset`` to compare
    (default: the datasets of `DATASET_JOBS`), in the order of the rows.
    """
    if dataset_names is None:
        dataset_names = tuple(DATASET_JOBS)
    rows = []
    for dataset in dataset_names:
        for model in MODELS:
            for measure, source, reference, family in COMPARISONS:
                first = subject_values(subjects, dataset, model, source, measure)
                if first.empty:
                    continue
                if reference == "none":
                    second = pd.Series(0.0, index=first.index)
                else:
                    second = subject_values(subjects, dataset, model, reference, measure)
                result = paired_test(first, second)
                row = {"dataset": dataset, "model": model, "measure": measure, "source": source,
                       "reference_source": reference, "holm_family": family,
                       "mean": float(first.mean()), "reference_mean": float(second.mean()), **result}
                rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["p_value_holm"] = np.nan
    for _, group in table.groupby(["dataset", "holm_family"], sort=False):
        adjusted = holm_adjust(group["p_value"].to_numpy())
        table.loc[group.index, "p_value_holm"] = adjusted
    return table


def rank_one_trials(trials: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per trial: success and distances of each direction, and the ratios of the module docstring."""
    from scripts.sweeps.merge_results import failure_aware_ratio

    keys = TRIAL_KEYS[model]
    wide = trials.pivot(index=keys, columns="direction", values=["success", "distance", "budget"])
    table = pd.DataFrame(index=wide.index)
    directions = electrode_map_summary.DIRECTIONS[model]
    for direction in directions:
        success = wide[("success", direction)].astype(bool)
        distance = wide[("distance", direction)].astype(float)
        distance = distance.where(success, np.inf)
        table[f"{direction}_success"] = success
        table[f"{direction}_distance"] = distance
    budget = wide[("budget", "gradient_rank1")].astype(float)
    table["budget"] = budget
    rank_one = table["gradient_rank1_distance"]
    table["rank_one_to_budget"] = failure_aware_ratio(rank_one, budget)
    table["gradient_to_budget"] = failure_aware_ratio(table["gradient_distance"], budget)
    both = np.isfinite(rank_one) & np.isfinite(table["gradient_distance"])
    ratio_to_gradient = rank_one / table["gradient_distance"]
    table["rank_one_to_gradient"] = ratio_to_gradient.where(both, np.nan)
    if model == "mdm":
        table["rank_one_to_reference"] = failure_aware_ratio(rank_one, table["reference_distance"])
    return table.reset_index()


def accuracy_column(model: str) -> str:
    """Column of the test accuracy of the model in the trial rows of jobs 20 and 21."""
    if model == "mdm":
        return "test_accuracy"
    return "spdnet_accuracy"


def ratio_columns(model: str) -> list[str]:
    columns = ["rank_one_to_budget", "gradient_to_budget", "rank_one_to_gradient"]
    if model == "mdm":
        columns.insert(0, "rank_one_to_reference")
    return columns


def rank_one_subject_table(trials_by_dataset: dict) -> pd.DataFrame:
    """One row per dataset, model and subject: flips and median distance ratios."""
    from scripts.sweeps.merge_results import quantile

    rows = []
    for (dataset, model), trials in trials_by_dataset.items():
        per_trial = rank_one_trials(trials, model)
        task_keys = electrode_map_summary.TASK_KEYS[model]
        task_rows = trials.drop_duplicates(task_keys)
        accuracy = task_rows.groupby("subject")[accuracy_column(model)].mean()
        for subject, group in per_trial.groupby("subject"):
            row = {"dataset": dataset, "model": model, "subject": int(subject), "trials": len(group),
                   "test_accuracy": float(accuracy.loc[subject]),
                   "rank_one_flip_share": float(group["gradient_rank1_success"].mean()),
                   "gradient_flip_share": float(group["gradient_success"].mean())}
            for column in ratio_columns(model):
                row[f"{column}_median"] = quantile(group[column].dropna(), 0.5)
            rows.append(row)
    return pd.DataFrame(rows)


def mean_interval(values: pd.Series) -> dict:
    """Mean over the subjects, standard error and 95 % Student interval."""
    count = len(values)
    mean = float(values.mean())
    standard_error = float(values.std() / np.sqrt(count))
    factor = float(stats.t.ppf(0.5 + CONFIDENCE / 2, count - 1))
    margin = factor * standard_error
    return {"subjects": count, "subject_mean": mean, "standard_error": standard_error,
            "lower_95": mean - margin, "upper_95": mean + margin}


def rank_one_summary(trials_by_dataset: dict, subjects: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset and model: pooled flips and ratios, and the subject mean of the flip share."""
    from scripts.sweeps.merge_results import quantiles

    rows = []
    for (dataset, model), trials in trials_by_dataset.items():
        per_trial = rank_one_trials(trials, model)
        row = {"dataset": dataset, "model": model, "trials": len(per_trial),
               "rank_one_flips": int(per_trial["gradient_rank1_success"].sum()),
               "rank_one_flip_share": float(per_trial["gradient_rank1_success"].mean()),
               "gradient_flip_share": float(per_trial["gradient_success"].mean())}
        for column in ratio_columns(model):
            row.update(quantiles(per_trial[column].dropna(), column))
        selected = subjects[(subjects["dataset"] == dataset) & (subjects["model"] == model)]
        interval = mean_interval(selected["rank_one_flip_share"])
        for name, value in interval.items():
            row[f"flip_share_{name}"] = value
        row["subjects_all_flips"] = int((selected["rank_one_flip_share"] == 1).sum())
        row["minimum_subject_flip_share"] = float(selected["rank_one_flip_share"].min())
        rows.append(row)
    return pd.DataFrame(rows)


def compact_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Trial rows without the columns per electrode and per coordinate, with the region shares added."""
    names = electrode_map_summary.electrode_names(trials)
    coordinates = electrode_map_summary.axis_names(trials)
    removed = []
    for prefix in ELECTRODE_PREFIXES:
        removed += [f"{prefix}_{name}" for name in names]
    for prefix in AXIS_PREFIXES:
        removed += [f"{prefix}_{label}" for label in coordinates]
    compact = trials.drop(columns=removed)
    names = np.asarray(names)
    for source, prefix in SOURCES.items():
        vectors = electrode_map_summary.electrode_matrix(trials, prefix, names)
        energy = vectors ** 2
        total = energy.sum(axis=1)
        for region in TRIAL_REGIONS:
            mask = np.isin(names, REGIONS[region])
            share = energy[:, mask].sum(axis=1) / total
            compact[f"{source}_{region}_energy_share"] = share
    return compact


def dataset_tables(dataset: str, model: str, trials: pd.DataFrame,
                   job: str | None = None) -> dict[str, pd.DataFrame]:
    """The tables of section 18 for one new dataset and model, and its compact trial table.

    ``job`` names the job of the rows in the error messages (default: the job of `DATASET_JOBS`).
    """
    from scripts.sweeps.merge_results import require_ok_status

    prefix = datasets.settings(dataset).file_prefix
    if job is None:
        job = DATASET_JOBS[dataset][model]
    require_ok_status(trials, job)
    summary = electrode_map_summary.summarise_directions(trials, model)
    electrodes = electrode_map_summary.summarise_electrodes(trials, model)
    patterns = electrode_map_summary.summarise_patterns(trials)
    agreement = electrode_map_summary.summarise_agreement(trials, model)
    return {
        f"{prefix}_{model}_electrode_maps_trials.csv.gz": compact_trials(trials),
        f"{prefix}_{model}_electrode_maps_summary.csv": summary,
        f"{prefix}_{model}_electrode_maps_electrodes.csv": electrodes,
        f"{prefix}_{model}_pattern_maps.csv": patterns,
        f"{prefix}_{model}_pattern_agreement.csv": agreement,
    }


def merge_replication(loaded: dict) -> dict[str, pd.DataFrame]:
    """All the tables of batch 12 from the loaded jobs (a job without results is skipped)."""
    tables = {}
    trials_by_dataset = {}
    for dataset, jobs in DATASET_JOBS.items():
        for model in MODELS:
            trials = loaded.get(jobs[model])
            if trials is None:
                continue
            trials_by_dataset[(dataset, model)] = trials
            if dataset in NEW_DATASETS:
                tables.update(dataset_tables(dataset, model, trials))
    new_datasets = [key for key in trials_by_dataset if key[0] in NEW_DATASETS]
    if not new_datasets:
        return tables
    subjects = subject_table(trials_by_dataset)
    rank_one_subjects = rank_one_subject_table(trials_by_dataset)
    tables["replication_electrode_maps_subjects.csv"] = subjects
    tables["replication_electrode_maps_comparisons.csv"] = comparison_table(subjects)
    tables["replication_rank_one_subjects.csv"] = rank_one_subjects
    tables["replication_rank_one_summary.csv"] = rank_one_summary(trials_by_dataset, rank_one_subjects)
    return tables
