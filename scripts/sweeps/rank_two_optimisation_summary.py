"""Merged tables of the rank-two optimisation jobs of batch 8 (MDM and SPDNet).

The jobs are `mdm-rank-two-optimisation` and `spdnet-rank-two-optimisation`.

`merge_results.merge_all` calls `merge_rank_two_optimisation` for each model.
Tables, with ``<model>`` = ``mdm`` or ``spdnet``:

- ``<model>_rank_two_optimisation_trials.csv.gz``: the rows of the tasks,
  with ``rank_one_optimised_distance``, the optimised rank-one distance of the
  same trial from batch 2 (MDM: job ``mdm-minimum-margin``, kappa = 0, axis
  ``optimised``; SPDNet: job ``spdnet-axis-optimisation``, start ``gradient``);
- ``<model>_rank_two_optimisation_summary.csv``: one row per scope (``all`` or
  one subject);
- ``<model>_rank_two_optimisation_agreement.csv``: the paired comparison of
  the fixed directions and of the budget with the earlier jobs.

Conventions: a failed search counts as an infinite distance and is never
dropped. A ratio is ``inf`` when its numerator is infinite, and 0 when only
its denominator is infinite (`failure_aware_ratio`), so a median is ``inf``
when more than half of the trials fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRIAL_KEYS = {"mdm": ["subject", "split_seed", "subject_trial_index"],
              "spdnet": ["subject", "split_seed", "network_seed", "trial_index"]}
FIXED_DIRECTIONS = ("gradient", "first_axis", "rank_two")
STOP_REASONS = ("max_iterations", "stationary", "no_decrease", "non_positive_slope", "initial_failure")
GAIN_THRESHOLDS = (0.01, 0.05)


def distance_column(table: pd.DataFrame, column: str, success: str | None = None) -> pd.Series:
    """A distance column as floats, ``inf`` for a failure (NaN or ``success`` false)."""
    distance = table[column].astype(float).copy()
    if success is not None:
        distance[~table[success].astype(bool)] = np.nan
    return distance.fillna(np.inf)


def rank_one_optimised(model: str, earlier: dict) -> pd.DataFrame | None:
    """Optimised rank-one distance of each trial from batch 2, with the trial keys."""
    if model == "mdm":
        table = earlier.get("mdm-minimum-margin")
        if table is None:
            return None
        table = table[table["minimum_margin"].astype(float) == 0.0]
        columns = {"optimised_distance": "rank_one_optimised_distance",
                   "gradient_distance": "rank_one_gradient_inner_distance"}
    else:
        table = earlier.get("spdnet-axis-optimisation")
        if table is None:
            return None
        columns = {"gradient_distance": "rank_one_optimised_distance",
                   "gradient_initial_distance": "rank_one_gradient_inner_distance"}
    keys = TRIAL_KEYS[model]
    selected = table[keys + list(columns)].rename(columns=columns)
    if selected.duplicated(keys).any():
        raise ValueError(f"{model}: the rank-one optimisation has duplicated trials")
    return selected


def add_rank_one(model: str, trials: pd.DataFrame, earlier: dict) -> pd.DataFrame:
    """Join the optimised rank-one distance of batch 2 to the rows of the job."""
    selected = rank_one_optimised(model, earlier)
    if selected is None:
        trials = trials.copy()
        trials["rank_one_optimised_distance"] = np.nan
        trials["rank_one_gradient_inner_distance"] = np.nan
        return trials
    keys = TRIAL_KEYS[model]
    joined = trials.merge(selected, on=keys, how="left", validate="one_to_one")
    missing = int(joined["rank_one_optimised_distance"].isna().sum())
    if missing:
        raise ValueError(f"{model}: {missing} trials have no optimised rank-one distance in batch 2")
    return joined


def quantile_columns(values: pd.Series, prefix: str) -> dict:
    """Median, quartiles, minimum and maximum of a series that may contain ``inf``."""
    from scripts.sweeps.merge_results import quantiles

    values = values.astype(float)
    smallest = float(values.min())
    largest = float(values.max())
    return {**quantiles(values, prefix), f"{prefix}_min": smallest, f"{prefix}_max": largest}


def summarise(group: pd.DataFrame, model: str) -> list[dict]:
    """One summary row (see the module docstring)."""
    from scripts.sweeps.merge_results import failure_aware_ratio, quantile

    optimised = distance_column(group, "optimised_distance")
    start = distance_column(group, "optimised_initial_distance")
    rank_one = distance_column(group, "rank_one_optimised_distance")
    full = distance_column(group, "gradient_distance", "gradient_success")
    first_axis = distance_column(group, "first_axis_distance", "first_axis_success")
    rank_two = distance_column(group, "rank_two_distance", "rank_two_success")
    to_rank_one = failure_aware_ratio(optimised, rank_one)
    to_start = failure_aware_ratio(optimised, start)
    to_full = failure_aware_ratio(optimised, full)
    flipped = group[np.isfinite(optimised)]
    initial_ratio = (flipped["initial_small_eigenvalue"].abs() / flipped["initial_large_eigenvalue"].abs())
    final_ratio = (flipped["optimised_small_eigenvalue"].abs() / flipped["optimised_large_eigenvalue"].abs())
    angle_change = np.degrees(flipped["angle_change"].astype(float).abs())
    checked = flipped["check_passed"].astype(bool)
    row = {
        "trials": len(group),
        "optimised_flip_rate": float(np.isfinite(optimised).mean()),
        "rank_two_flip_rate": float(np.isfinite(rank_two).mean()),
        "rank_one_optimised_flip_rate": float(np.isfinite(rank_one).mean()),
        "first_axis_flip_rate": float(np.isfinite(first_axis).mean()),
        "gradient_flip_rate": float(np.isfinite(full).mean()),
        **quantile_columns(to_rank_one, "optimised_to_rank_one_optimised"),
        **quantile_columns(to_start, "optimised_to_rank_two"),
        **quantile_columns(to_full, "optimised_to_gradient"),
        **quantile_columns(failure_aware_ratio(rank_two, rank_one), "rank_two_to_rank_one_optimised"),
        **quantile_columns(failure_aware_ratio(full, rank_one), "gradient_to_rank_one_optimised"),
        **quantile_columns(failure_aware_ratio(first_axis, rank_one), "first_axis_to_rank_one_optimised"),
        "optimised_closer_than_rank_one_optimised_share": float((to_rank_one < 1).mean()),
        "optimised_closer_than_gradient_share": float((to_full < 1).mean()),
        **quantile_columns(flipped["principal_angle_small"], "principal_angle_small"),
        **quantile_columns(flipped["principal_angle_large"], "principal_angle_large"),
        **quantile_columns(angle_change, "angle_change_degrees"),
        **quantile_columns(initial_ratio, "initial_eigenvalue_ratio"),
        **quantile_columns(final_ratio, "optimised_eigenvalue_ratio"),
        "initial_opposite_signs_share": float(group["opposite_signs"].astype(bool).mean()),
        "optimised_opposite_signs_share": float(flipped["optimised_opposite_signs"].astype(bool).mean()),
        "iterations_median": quantile(flipped["optimised_iterations"], 0.5),
        "gradient_norm_median": quantile(flipped["optimised_gradient_norm"].dropna(), 0.5),
        "checked": len(flipped),
        "check_passed": int(checked.sum()),
        "check_change_rank_two": int((flipped["check_change_rank"].astype(float) == 2).sum()),
        "check_predicted_target": int(flipped["check_predicted_target"].astype(bool).sum()),
        "check_distance_error_max": float(flipped["check_distance_error"].astype(float).max()),
        "check_margin_min": float(flipped["check_margin"].astype(float).min()),
    }
    for threshold in GAIN_THRESHOLDS:
        percent = int(round(100 * threshold))
        label = f"{percent}_percent"
        row[f"gain_over_rank_two_above_{label}_share"] = float((to_start < 1 - threshold).mean())
    for reason in STOP_REASONS:
        row[f"stop_{reason}_share"] = float((group["optimised_stop_reason"] == reason).mean())
    if model == "spdnet":
        float32_target = flipped["check_float32_predicted_target"].astype(bool)
        row["check_float32_predicted_target"] = int(float32_target.sum())
    derivatives = group.dropna(subset=["derivative_check_distance"])
    row["derivative_checks"] = len(derivatives)
    for name in ("distance", "angle", "plane"):
        for suffix in ("", "_absolute"):
            differences = derivatives[f"derivative_check_{name}{suffix}"].astype(float)
            row[f"derivative_check_{name}{suffix}_max"] = float(differences.max())
    return [row]


def compare(
    trials: pd.DataFrame, earlier: pd.DataFrame | None, keys: list, pairs: dict, job: str,
) -> list[dict]:
    """Paired comparison of distance columns with an earlier job.

    ``pairs`` maps a column of the job to a column of the earlier job. NaN and
    ``inf`` mean a failure. Each row gives the trials of the job missing from
    the earlier job, the trials with the same success, and the largest
    absolute difference where both succeed.
    """
    rows = []
    if earlier is None:
        return rows
    columns = list(dict.fromkeys(pairs.values()))
    renamed = earlier[keys + columns].rename(columns={column: f"{column}_earlier" for column in columns})
    joined = trials.merge(renamed, on=keys, how="left", validate="one_to_one", indicator=True)
    found = joined["_merge"] == "both"
    for column, earlier_column in pairs.items():
        ours = joined.loc[found, column].astype(float).replace(np.inf, np.nan)
        theirs = joined.loc[found, f"{earlier_column}_earlier"].astype(float).replace(np.inf, np.nan)
        both = ours.notna() & theirs.notna()
        difference = (ours[both] - theirs[both]).abs()
        rows.append({
            "column": column, "earlier_job": job, "earlier_column": earlier_column, "trials": len(joined),
            "missing_in_earlier_job": int((~found).sum()),
            "same_successes": int((ours.notna() == theirs.notna()).sum()),
            "both_successes": int(both.sum()),
            "largest_difference": float(difference.max()) if len(difference) else np.nan,
        })
    return rows


def agreement(model: str, trials: pd.DataFrame, earlier: dict) -> pd.DataFrame:
    """Fixed directions, budget and rank-one start against the jobs of batches 1, 2 and 5."""
    keys = TRIAL_KEYS[model]
    rows = []
    if model == "mdm":
        directions = earlier.get("mdm-directions")
        if directions is not None:
            directions = directions.copy()
            for name in ("gradient", "gradient_rank1"):
                directions.loc[~directions[f"{name}_success"].astype(bool), f"{name}_distance"] = np.nan
            rows += compare(trials, directions, keys, {"gradient_distance": "gradient_distance",
                                                       "first_axis_distance": "gradient_rank1_distance"},
                            "mdm-directions")
        minimal = earlier.get("mdm-minimal-rank")
        if minimal is not None:
            minimal = minimal[minimal["minimum_margin"].astype(float) == 0.0].copy()
            within = minimal["gradient_k02_distance"].astype(float) <= minimal["budget"].astype(float)
            minimal.loc[~within, "gradient_k02_distance"] = np.nan
            rows += compare(trials, minimal, keys, {"rank_two_distance": "gradient_k02_distance",
                                                    "budget": "budget"}, "mdm-minimal-rank")
        rows += compare(trials, rank_one_optimised(model, earlier), keys,
                        {"first_axis_distance": "rank_one_gradient_inner_distance"}, "mdm-minimum-margin")
    else:
        rank_two = earlier.get("spdnet-rank-two")
        if rank_two is not None:
            rank_two = rank_two.copy()
            for name in FIXED_DIRECTIONS:
                rank_two.loc[~rank_two[f"{name}_success"].astype(bool), f"{name}_distance"] = np.nan
            rows += compare(trials, rank_two, keys, {f"{name}_distance": f"{name}_distance"
                                                     for name in FIXED_DIRECTIONS} | {"budget": "budget"},
                            "spdnet-rank-two")
        rows += compare(trials, rank_one_optimised(model, earlier), keys,
                        {"first_axis_distance": "rank_one_gradient_inner_distance"},
                        "spdnet-axis-optimisation")
    return pd.DataFrame(rows)


def merge_rank_two_optimisation(model: str, trials: pd.DataFrame, earlier: dict) -> dict[str, pd.DataFrame]:
    """The three tables of one model (see the module docstring)."""
    from scripts.sweeps.merge_results import require_ok_status, with_scopes

    require_ok_status(trials, f"{model}-rank-two-optimisation")
    joined = add_rank_one(model, trials, earlier)
    summary = with_scopes(joined, lambda group: summarise(group, model))
    return {
        f"{model}_rank_two_optimisation_trials.csv.gz": joined,
        f"{model}_rank_two_optimisation_summary.csv": summary,
        f"{model}_rank_two_optimisation_agreement.csv": agreement(model, trials, earlier),
    }
