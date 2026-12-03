"""Merge the result files of the sweep tasks into the CSV tables of `results/sweeps/`.

Usage, from the repository root::

    python -m scripts.sweeps.merge_results --results-directory sweep-results --output-directory results/sweeps

A job without result files is skipped. A job with missing tasks is merged,
and the number of missing tasks is printed.

Conventions of the summaries (the same as notebooks 05 and 07):

- A failed search counts as an infinite distance. Failed trials are never
  dropped, so a median is ``inf`` when more than half of the trials fail.
- For the random rank-one directions, the success rate is the mean over
  trials of the fraction of the 20 directions that flip the model, and the
  distance of a trial is the median distance of its successful directions.
- Standard deviations use ``ddof=1`` (pandas default).

The output directory also gets ``manifest.json``: for each job, the number
of tasks with a result, the number of rows, the code commits found in the
``commit`` column of the rows (``not recorded`` for the jobs computed before
this column existed) and the merged tables of the job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import tasks

MDM_DIRECTIONS = ("reference", "dominant", "dominant_flipped", "gradient", "gradient_rank1", "random")
SPDNET_DIRECTIONS = ("reference", "gradient", "gradient_rank1", "gradient_rank1_flipped", "random")
FLOAT_FORMAT = "%.8g"
AT_LEAST_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def read_job(results_directory, job: str) -> tuple[pd.DataFrame | None, int]:
    """Concatenate the result files of one job. Returns (table or None, number of missing tasks)."""
    frames = []
    missing = 0
    for index in range(tasks.task_count(job)):
        path = tasks.result_path(results_directory, job, index)
        if not path.exists():
            missing += 1
            continue
        try:
            frames.append(pd.read_csv(path))
        except pd.errors.EmptyDataError:
            # A task without any row (for example no correctly classified trial).
            continue
    if not frames:
        return None, missing
    return pd.concat(frames, ignore_index=True), missing


def direction_success(table: pd.DataFrame, direction: str) -> pd.Series:
    """Success of each trial as a float (random: fraction of the random directions that flip)."""
    if direction == "random":
        return table["random_success_fraction"].astype(float)
    return table[f"{direction}_success"].astype(bool).astype(float)


def direction_distance(table: pd.DataFrame, direction: str) -> pd.Series:
    """Flip distance of each trial, ``inf`` on failure."""
    column = "random_median_distance" if direction == "random" else f"{direction}_distance"
    distance = table[column].astype(float).copy()
    if direction != "random":
        distance[~table[f"{direction}_success"].astype(bool)] = np.nan
    return distance.fillna(np.inf)


def failure_aware_ratio(distance: pd.Series, denominator: pd.Series) -> pd.Series:
    """``distance / denominator``, with ``inf`` wherever the distance is ``inf`` (a failure)."""
    ratio = distance / denominator
    ratio[np.isinf(distance)] = np.inf
    return ratio


def require_ok_status(trials: pd.DataFrame, job: str) -> None:
    """Stop the merge if a task wrote rows with a numerical error (``status`` other than ``ok``)."""
    errors = int((~trials["status"].eq("ok")).sum())
    if errors:
        raise ValueError(f"{job}: {errors} trials with numerical errors; inspect them before merging")


def both_success_ratio(distance: pd.Series, reference: pd.Series) -> pd.Series:
    """``distance / reference`` on the trials where both distances are finite (failures removed)."""
    distance = distance.astype(float)
    reference = reference.astype(float)
    both = np.isfinite(distance) & np.isfinite(reference)
    return distance[both] / reference[both]


def quantile(values, fraction: float) -> float:
    """Linear-interpolation quantile that accepts ``inf`` values.

    `np.quantile` returns NaN when it interpolates next to an infinite value
    (it multiplies ``inf`` by a zero weight). Here an exact position returns
    its value, and an interpolation toward ``inf`` returns ``inf``.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    if ordered.size == 0 or np.isnan(ordered).any():
        return np.nan
    position = fraction * (ordered.size - 1)
    lower, upper = int(np.floor(position)), int(np.ceil(position))
    if lower == upper or ordered[lower] == ordered[upper]:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] + weight * (ordered[upper] - ordered[lower]))


def quantiles(values: pd.Series, prefix: str) -> dict:
    """Median and quartiles of a series that may contain ``inf``."""
    return {
        f"{prefix}_median": quantile(values, 0.5),
        f"{prefix}_q1": quantile(values, 0.25),
        f"{prefix}_q3": quantile(values, 0.75),
    }


def with_scopes(table: pd.DataFrame, summarise, by: str = "subject") -> pd.DataFrame:
    """Apply ``summarise`` to all rows (scope ``all``) and to each subject."""
    rows = []
    for scope, group in [("all", table), *table.groupby(by)]:
        for row in summarise(group):
            rows.append({"scope": str(scope), **row})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Job 1: MDM directions
# ---------------------------------------------------------------------------

def summarise_mdm_directions(trials: pd.DataFrame) -> list[dict]:
    """One row per direction: flip rate, distance / reference distance, distance / margin floor."""
    rows = []
    for direction in MDM_DIRECTIONS:
        success = direction_success(trials, direction)
        distance = direction_distance(trials, direction)
        split_rates = success.groupby([trials["subject"], trials["split_seed"]]).mean()
        rows.append({
            "direction": direction,
            "splits": len(split_rates),
            "trials": len(trials),
            "flip_rate": success.mean(),
            "flip_rate_split_mean": split_rates.mean(),
            "flip_rate_split_std": split_rates.std(),
            **quantiles(failure_aware_ratio(distance, trials["reference_distance"]), "ratio_to_reference"),
            **quantiles(failure_aware_ratio(distance, trials["margin_floor"]), "ratio_to_floor"),
        })
    return rows


def merge_mdm_directions(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "mdm-directions")
    if not (trials["initial_margin"] < 0).all():
        raise ValueError("mdm-directions: every initial margin must be negative")
    return {
        "mdm_directions_trials.csv": trials,
        "mdm_directions_summary.csv": with_scopes(trials, summarise_mdm_directions),
    }


# ---------------------------------------------------------------------------
# Job 2: SPDNet cross-validation
# ---------------------------------------------------------------------------

def summarise_cross_validation(folds: pd.DataFrame) -> pd.DataFrame:
    """One row per subject: MDM and SPDNet accuracy (mean of the 3 folds), over the network seeds."""
    by_seed = folds.groupby(["subject", "network_seed"])[["spdnet_accuracy", "mdm_accuracy"]].mean()
    rows = []
    for subject, group in by_seed.groupby(level="subject"):
        spdnet = group["spdnet_accuracy"]
        mdm_values = group["mdm_accuracy"].unique()
        if len(mdm_values) != 1:
            raise ValueError(f"subject {subject}: the MDM accuracy differs between network seeds")
        mdm = float(mdm_values[0])
        row = {
            "subject": subject,
            "seeds": len(spdnet),
            "mdm_accuracy": mdm,
            "spdnet_accuracy_mean": spdnet.mean(),
            "spdnet_accuracy_std": spdnet.std(),
            "spdnet_accuracy_min": spdnet.min(),
            "spdnet_accuracy_max": spdnet.max(),
            "difference_mean": spdnet.mean() - mdm,
            "seeds_spdnet_at_least_mdm": int((spdnet >= mdm - AT_LEAST_TOLERANCE).sum()),
        }
        for (_, seed), value in spdnet.items():
            row[f"spdnet_accuracy_seed_{seed}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def merge_cross_validation(folds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "spdnet_cross_validation_folds.csv": folds,
        "spdnet_cross_validation_subjects.csv": summarise_cross_validation(folds),
    }


# ---------------------------------------------------------------------------
# Job 3: SPDNet directions
# ---------------------------------------------------------------------------

def summarise_spdnet_directions(trials: pd.DataFrame) -> list[dict]:
    """One row per direction: flip rate and distance / budget; |cos| with the MDM axis."""
    task_keys = [trials["subject"], trials["split_seed"], trials["network_seed"]]
    cosine = trials.loc[trials["mdm_correct"].astype(bool), "cosine_first_axis"]
    rows = []
    for direction in SPDNET_DIRECTIONS:
        success = direction_success(trials, direction)
        task_rates = success.groupby(task_keys).mean()
        rows.append({
            "direction": direction,
            "tasks": len(task_rates),
            "trials": len(trials),
            "flip_rate": success.mean(),
            "flip_rate_task_mean": task_rates.mean(),
            "flip_rate_task_std": task_rates.std(),
            **quantiles(failure_aware_ratio(direction_distance(trials, direction), trials["budget"]), "budget_fraction"),
            "cosine_trials": len(cosine),
            **quantiles(cosine, "cosine_first_axis"),
        })
    return rows


def summarise_spdnet_tasks(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per task (subject, split, network seed): accuracy and the gradient-axis results."""
    rows = []
    for (subject, split_seed, network_seed), group in trials.groupby(["subject", "split_seed", "network_seed"]):
        cosine = group.loc[group["mdm_correct"].astype(bool), "cosine_first_axis"]
        rows.append({
            "subject": subject, "split_seed": split_seed, "network_seed": network_seed,
            "spdnet_accuracy": group["spdnet_accuracy"].iloc[0],
            "mdm_accuracy": group["mdm_accuracy"].iloc[0],
            "trials": len(group),
            "gradient_rank1_flip_rate": direction_success(group, "gradient_rank1").mean(),
            "gradient_rank1_budget_fraction_median": quantile(
                failure_aware_ratio(direction_distance(group, "gradient_rank1"), group["budget"]), 0.5),
            "cosine_trials": len(cosine),
            "cosine_first_axis_median": quantile(cosine, 0.5),
        })
    return pd.DataFrame(rows)


def mdm_gradient_axis_on_same_splits(mdm_trials: pd.DataFrame, split_seeds) -> pd.DataFrame:
    """MDM gradient axis on the splits of job 3: flip rate and distance / budget, per subject and overall."""
    selected = mdm_trials[mdm_trials["split_seed"].isin(list(split_seeds))]

    def summarise(group):
        fraction = failure_aware_ratio(direction_distance(group, "gradient_rank1"), group["budget"])
        return [{"model": "mdm", "direction": "gradient_rank1", "trials": len(group),
                 "flip_rate": direction_success(group, "gradient_rank1").mean(),
                 **quantiles(fraction, "budget_fraction")}]

    return with_scopes(selected, summarise)


def merge_spdnet_directions(trials: pd.DataFrame, mdm_trials: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "spdnet-directions")
    tables = {
        "spdnet_directions_trials.csv": trials,
        "spdnet_directions_summary.csv": with_scopes(trials, summarise_spdnet_directions),
        "spdnet_directions_tasks.csv": summarise_spdnet_tasks(trials),
    }
    if mdm_trials is not None:
        split_seeds = tasks.JOBS["spdnet-directions"]["parameters"]["split_seed"]
        tables["mdm_gradient_axis_same_splits.csv"] = mdm_gradient_axis_on_same_splits(mdm_trials, split_seeds)
    return tables


# ---------------------------------------------------------------------------
# Job 4: leave one subject out
# ---------------------------------------------------------------------------

def summarise_leave_one_subject_out(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per test subject: mean over the network seeds, then one row for all subjects."""
    columns = ["spdnet_accuracy", "spdnet_balanced_accuracy", "spdnet_right_hand_share",
               "mdm_accuracy", "mdm_balanced_accuracy", "mdm_right_hand_share"]
    grouped = rows.groupby("test_subject")
    table = grouped[columns].mean()
    table.insert(0, "seeds", grouped.size())
    table["spdnet_accuracy_std"] = grouped["spdnet_accuracy"].std()
    table = table.reset_index()
    table["test_subject"] = table["test_subject"].astype(str)
    overall = {"test_subject": "all", "seeds": int(table["seeds"].min()), **table[columns].mean().to_dict(),
               "spdnet_accuracy_std": rows.groupby("network_seed")["spdnet_accuracy"].mean().std()}
    return pd.concat([table, pd.DataFrame([overall])], ignore_index=True)


# ---------------------------------------------------------------------------
# Job 5: leave one subject out with recentring
# ---------------------------------------------------------------------------

LOSO_COLUMNS = ["spdnet_accuracy", "spdnet_balanced_accuracy", "spdnet_right_hand_share",
                "mdm_accuracy", "mdm_balanced_accuracy", "mdm_right_hand_share"]
LOSO_VARIANTS = ("raw_all", "raw_second_session", "recentred_unsupervised", "recentred_calibration")


def summarise_leave_one_subject_out_recentred(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per variant and test subject (mean over the network seeds), then ``all`` per variant."""
    tables = []
    for variant in LOSO_VARIANTS:
        selected = rows[rows["variant"] == variant]
        if selected.empty:
            continue
        table = summarise_leave_one_subject_out(selected)
        table.insert(0, "variant", variant)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def compare_with_batch_one(recentred: pd.DataFrame, batch_one: pd.DataFrame | None) -> float:
    """Largest absolute difference between ``raw_all`` and job 4 (0 when the training is reproducible)."""
    if batch_one is None:
        return np.nan
    raw = recentred[recentred["variant"] == "raw_all"]
    joined = raw.merge(batch_one, on=["test_subject", "network_seed"], suffixes=("", "_batch_one"))
    if joined.empty:
        return np.nan
    return float(max((joined[column] - joined[f"{column}_batch_one"]).abs().max() for column in LOSO_COLUMNS))


# ---------------------------------------------------------------------------
# Job 6: SPDNet signed axes and rank two
# ---------------------------------------------------------------------------

RANK_TWO_DIRECTIONS = ("gradient", "first_axis", "second_axis", "rank_two")
AXIS_COLUMNS = ("first_axis", "second_axis", "mdm_axis")
TASK_KEYS = ["subject", "split_seed", "network_seed"]


def summarise_rank_two(trials: pd.DataFrame) -> list[dict]:
    """One row per direction: flip rate, distance / budget, distance / first-axis distance; sign statistics."""
    first = direction_distance(trials, "first_axis")
    matched = trials[trials["mdm_correct"].astype(bool)]
    signs = {
        "opposite_signs_share": trials["opposite_signs"].astype(bool).mean(),
        "mdm_correct_trials": len(matched),
        "matching_first_axis_share": (matched["matching_axis"] == 1).mean(),
        "matching_axis_same_sign_share": matched["matching_axis_same_sign"].astype(bool).mean(),
        "first_axis_same_sign_share": matched["first_axis_same_sign"].astype(bool).mean(),
        "cosine_plane_median": quantile(matched["cosine_plane"], 0.5),
    }
    rows = []
    for direction in RANK_TWO_DIRECTIONS:
        success = direction_success(trials, direction)
        distance = direction_distance(trials, direction)
        rows.append({
            "direction": direction,
            "tasks": trials.groupby(TASK_KEYS).ngroups,
            "trials": len(trials),
            "flip_rate": success.mean(),
            **quantiles(failure_aware_ratio(distance, trials["budget"]), "budget_fraction"),
            **quantiles(failure_aware_ratio(distance, first), "ratio_to_first_axis"),
            **quantiles(trials[f"{direction}_slope"], "slope"),
            **signs,
        })
    return rows


def sign_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Trials that both models classify correctly, by matching axis and by sign agreement with the MDM."""
    matched = trials[trials["mdm_correct"].astype(bool)].copy()
    matched["matching_cosine"] = np.where(matched["matching_axis"] == 1, matched["cosine_first_axis"],
                                          matched["cosine_second_axis"])
    rows = []
    for threshold in (0.0, 0.5):
        selected = matched[matched["matching_cosine"] > threshold]
        for (axis, same_sign), group in selected.groupby(["matching_axis", "matching_axis_same_sign"]):
            rows.append({"minimum_matching_cosine": threshold, "matching_axis": int(axis),
                         "matching_axis_same_sign": bool(same_sign), "trials": len(group),
                         "share": len(group) / len(selected),
                         "matching_cosine_median": quantile(group["matching_cosine"], 0.5)})
    return pd.DataFrame(rows)


def compare_first_axis_with_batch_one(trials: pd.DataFrame, batch_one: pd.DataFrame | None) -> dict:
    """Paired check: the first axis of job 6 is the ``gradient_rank1`` direction of job 3."""
    if batch_one is None:
        return {}
    keys = TASK_KEYS + ["subject_trial_index"]
    joined = trials.merge(batch_one[keys + ["gradient_rank1_distance", "cosine_first_axis"]], on=keys,
                          suffixes=("", "_batch_one"))
    distance = (joined["first_axis_distance"] - joined["gradient_rank1_distance"]).abs()
    cosine = (joined["cosine_first_axis"] - joined["cosine_first_axis_batch_one"]).abs()
    return {"paired_trials": len(joined), "batch_one_trials": len(batch_one),
            "max_distance_difference": float(distance.max()), "max_cosine_difference": float(cosine.max())}


def merge_rank_two(trials: pd.DataFrame, batch_one: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "spdnet-rank-two")
    check = compare_first_axis_with_batch_one(trials, batch_one)
    if check:
        print("spdnet-rank-two: comparison with spdnet-directions:", check)
    keys = TASK_KEYS + ["subject_trial_index"]
    return {
        "spdnet_rank_two_trials.csv.gz": trials.drop(columns=list(AXIS_COLUMNS)),
        "spdnet_rank_two_axes.csv.gz": trials[keys + list(AXIS_COLUMNS)],
        "spdnet_rank_two_summary.csv": with_scopes(trials, summarise_rank_two),
        "spdnet_rank_two_signs.csv": sign_table(trials),
    }


# ---------------------------------------------------------------------------
# Job 7: SPDNet axis optimisation
# ---------------------------------------------------------------------------

def summarise_axis_optimisation(trials: pd.DataFrame) -> list[dict]:
    """Optimised / gradient-axis distance, rotation of the axis, second start."""
    gradient_axis = trials["gradient_initial_distance"].astype(float)
    optimised = trials["gradient_distance"].astype(float)
    second = trials["second_distance"].astype(float)
    best = np.minimum(optimised, second)
    ratio = failure_aware_ratio(optimised, gradient_axis)
    matched = trials[trials["mdm_correct"].astype(bool)]
    return [{
        "trials": len(trials),
        "gradient_axis_flip_rate": np.isfinite(gradient_axis).mean(),
        "optimised_verified_rate": trials["gradient_verified"].astype(bool).mean(),
        **quantiles(ratio, "optimised_to_gradient"),
        "gain_above_5_percent_share": (ratio < 0.95).mean(),
        "optimised_to_gradient_min": float(ratio.min()),
        **quantiles(trials["gradient_cosine"], "cosine_to_start"),
        "cosine_to_start_min": float(trials["gradient_cosine"].min()),
        "iterations_median": quantile(trials["gradient_iterations"], 0.5),
        "stop_max_iterations_share": (trials["gradient_stop_reason"] == "max_iterations").mean(),
        "second_start_flip_rate": np.isfinite(trials["second_initial_distance"].astype(float)).mean(),
        "second_optimised_better_share": (second < optimised * (1 - 1e-3)).mean(),
        **quantiles(failure_aware_ratio(best, gradient_axis), "best_of_both_to_gradient"),
        "cosine_trials": len(matched),
        **quantiles(matched["cosine_gradient_mdm"], "cosine_gradient_mdm"),
        **quantiles(matched["cosine_optimised_mdm"], "cosine_optimised_mdm"),
    }]


def merge_axis_optimisation(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "spdnet-axis-optimisation")
    return {
        "spdnet_axis_optimisation_trials.csv.gz": trials,
        "spdnet_axis_optimisation_summary.csv": with_scopes(trials, summarise_axis_optimisation),
    }


# ---------------------------------------------------------------------------
# Job 8: MDM minimum margin
# ---------------------------------------------------------------------------

MINIMUM_MARGIN_KEYS = ["subject", "split_seed", "subject_trial_index"]


def add_zero_margin_distance(trials: pd.DataFrame) -> pd.DataFrame:
    """Add ``gradient_distance_at_zero``: the gradient-axis distance of the same trial for kappa = 0."""
    zero = trials.loc[trials["minimum_margin"] == 0, MINIMUM_MARGIN_KEYS + ["gradient_distance"]]
    zero = zero.rename(columns={"gradient_distance": "gradient_distance_at_zero"})
    return trials.merge(zero, on=MINIMUM_MARGIN_KEYS, how="left")


def summarise_minimum_margin(trials: pd.DataFrame) -> list[dict]:
    """One row per kappa: flip rates, distances, optimisation gain and probabilities."""
    rows = []
    for kappa, group in trials.groupby("minimum_margin"):
        gradient = group["gradient_distance"].astype(float)
        optimised = group["optimised_distance"].astype(float)
        row = {
            "minimum_margin": kappa,
            "trials": len(group),
            "gradient_flip_rate": np.isfinite(gradient).mean(),
            "optimised_flip_rate": np.isfinite(optimised).mean(),
            "gradient_verified_rate": group["gradient_verified"].astype(bool).mean(),
            "optimised_verified_rate": group["optimised_verified"].astype(bool).mean(),
            **quantiles(failure_aware_ratio(gradient, group["budget"]), "gradient_budget_fraction"),
            **quantiles(failure_aware_ratio(optimised, group["budget"]), "optimised_budget_fraction"),
            # Both axes fail on the same trials: compare them only where both succeed.
            "both_success_trials": int((np.isfinite(gradient) & np.isfinite(optimised)).sum()),
            **quantiles(both_success_ratio(optimised, gradient), "optimised_to_gradient"),
            "optimised_gain_over_five_percent_share": (both_success_ratio(optimised, gradient) < 0.95).mean(),
            **quantiles(both_success_ratio(gradient, group["gradient_distance_at_zero"]),
                        "gradient_to_zero_margin_both_success"),
            **quantiles(failure_aware_ratio(gradient, group["gradient_distance_at_zero"]), "gradient_to_zero_margin"),
            **quantiles(failure_aware_ratio(optimised, group["margin_floor"]), "optimised_to_floor"),
            "initial_probability_median": quantile(group["initial_probability"], 0.5),
        }
        for axis in ("gradient", "optimised"):
            probability = group.loc[np.isfinite(group[f"{axis}_distance"].astype(float)), f"{axis}_probability"]
            row.update({
                **quantiles(probability, f"{axis}_probability"),
                f"{axis}_probability_p05": quantile(probability, 0.05),
                f"{axis}_probability_p95": quantile(probability, 0.95),
                f"{axis}_probability_linear_median": quantile(
                    group.loc[np.isfinite(group[f"{axis}_distance"].astype(float)), f"{axis}_probability_linear"], 0.5),
            })
        rows.append(row)
    return rows


def merge_minimum_margin(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "mdm-minimum-margin")
    for axis in ("gradient", "optimised"):
        distance = trials[f"{axis}_distance"].astype(float)
        if not trials.loc[np.isfinite(distance), f"{axis}_verified"].astype(bool).all():
            print(f"mdm-minimum-margin: {axis} counterfactuals that fail the pyRiemann check")
    trials = add_zero_margin_distance(trials)
    return {
        "mdm_minimum_margin_trials.csv.gz": trials,
        "mdm_minimum_margin_summary.csv": with_scopes(trials, summarise_minimum_margin),
    }


# ---------------------------------------------------------------------------
# Job 9: recentring with unbalanced test classes
# ---------------------------------------------------------------------------

UNBALANCED_VARIANTS = ("raw_all_trials", "unsupervised_all_trials", "calibration_full_second_session",
                       "raw_all_sessions", "unsupervised_all_sessions", "raw_second_session",
                       "unsupervised_second_session", "calibration_second_session")
# Rows of job 9 on the complete test sets, and the rows of job 5 that they repeat.
UNBALANCED_REPEATS = {"raw_all_trials": "raw_all", "unsupervised_all_trials": "recentred_unsupervised",
                      "calibration_full_second_session": "recentred_calibration"}
MODELS = ("spdnet", "mdm")


def share_label(value) -> str:
    """``all`` for the complete test sets (no requested share), else the share (``0.25``)."""
    return "all" if pd.isna(value) else f"{float(value):g}"


def summarise_unbalanced(rows: pd.DataFrame) -> list[dict]:
    """One row per variant and requested share: means over subjects, seeds and draws."""
    summary = []
    for (variant, share), group in rows.groupby(["variant", rows["requested_share"].map(share_label)], sort=False):
        row = {"variant": variant, "requested_share": share, "runs": len(group),
               "test_trials": int(group["test_trials"].iloc[0]),
               "test_right_hand_share_mean": group["test_right_hand_share"].mean(),
               "recentring_mean_distance_mean": group["recentring_mean_distance"].mean()}
        # The MDM does not depend on the network seed: the rows of the 3 seeds repeat the same result.
        # Its standard deviation uses each (test subject, draw) once.
        distinct_mdm = group.drop_duplicates(["test_subject", "draw"])
        row["mdm_distinct_runs"] = len(distinct_mdm)
        for model in MODELS:
            predicted = group[f"{model}_right_hand_share"]
            bias = predicted - group["test_right_hand_share"]
            spread = distinct_mdm if model == "mdm" else group
            row.update({
                f"{model}_accuracy": group[f"{model}_accuracy"].mean(),
                f"{model}_balanced_accuracy": group[f"{model}_balanced_accuracy"].mean(),
                f"{model}_balanced_accuracy_std": spread[f"{model}_balanced_accuracy"].std(),
                f"{model}_right_hand_share": predicted.mean(),
                f"{model}_share_error": bias.mean(),
                f"{model}_absolute_share_error": bias.abs().mean(),
            })
        summary.append(row)
    order = {variant: position for position, variant in enumerate(UNBALANCED_VARIANTS)}
    return sorted(summary, key=lambda row: (order.get(row["variant"], len(order)), row["requested_share"]))


def compare_unbalanced_with_job_five(rows: pd.DataFrame, recentred: pd.DataFrame | None) -> float:
    """Largest difference between the complete-set rows of job 9 and the rows of job 5 they repeat."""
    if recentred is None:
        return np.nan
    largest = 0.0
    for variant, original in UNBALANCED_REPEATS.items():
        joined = rows[rows["variant"] == variant].merge(
            recentred[recentred["variant"] == original], on=["test_subject", "network_seed"],
            suffixes=("", "_job_five"))
        if joined.empty:
            return np.nan
        for column in LOSO_COLUMNS:
            largest = max(largest, float((joined[column] - joined[f"{column}_job_five"]).abs().max()))
    return largest


def merge_unbalanced(rows: pd.DataFrame, recentred: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    difference = compare_unbalanced_with_job_five(rows, recentred)
    print(f"unbalanced-recentring: largest difference of the complete test sets with job 5: {difference}")
    return {
        "unbalanced_recentring_runs.csv.gz": rows,
        "unbalanced_recentring_summary.csv": with_scopes(rows, summarise_unbalanced, by="test_subject"),
    }


# ---------------------------------------------------------------------------
# Job 10: Riemannian Procrustes analysis
# ---------------------------------------------------------------------------

PROCRUSTES_VARIANTS = ("raw_second_session", "recentred_calibration", "recentred_unsupervised",
                       "stretched_calibration", "stretched_unsupervised", "rotated_calibration",
                       "rotated_unsupervised", "within_subject")


def summarise_procrustes(rows: pd.DataFrame, variants=PROCRUSTES_VARIANTS) -> pd.DataFrame:
    """Per variant: mean over the seeds for each test subject, then ``all``; with the class bias."""
    tables = []
    for variant in variants:
        selected = rows[rows["variant"] == variant]
        if selected.empty:
            continue
        table = summarise_leave_one_subject_out(selected)
        for model in MODELS:
            bias = (selected[f"{model}_right_hand_share"] - 0.5).abs()
            per_subject = bias.groupby(selected["test_subject"]).mean()
            table[f"{model}_bias"] = list(per_subject.values) + [bias.mean()]
            table[f"{model}_balanced_accuracy_std"] = list(
                selected.groupby("test_subject")[f"{model}_balanced_accuracy"].std().values) + [
                selected.groupby("network_seed")[f"{model}_balanced_accuracy"].mean().std()]
        table.insert(0, "variant", variant)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def compare_procrustes_with_job_five(rows: pd.DataFrame, recentred: pd.DataFrame | None) -> float:
    """Largest difference of ``raw_second_session`` and ``recentred_calibration`` with job 5."""
    if recentred is None:
        return np.nan
    largest = 0.0
    for variant in ("raw_second_session", "recentred_calibration"):
        joined = rows[rows["variant"] == variant].merge(
            recentred[recentred["variant"] == variant], on=["test_subject", "network_seed"],
            suffixes=("", "_job_five"))
        if joined.empty:
            return np.nan
        for column in LOSO_COLUMNS:
            largest = max(largest, float((joined[column] - joined[f"{column}_job_five"]).abs().max()))
    return largest


def merge_procrustes(rows: pd.DataFrame, recentred: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    difference = compare_procrustes_with_job_five(rows, recentred)
    print(f"procrustes-alignment: largest difference with job 5: {difference}")
    return {
        "procrustes_alignment_runs.csv": rows,
        "procrustes_alignment_summary.csv": summarise_procrustes(rows),
    }


# ---------------------------------------------------------------------------
# Job 14: within-subject control of job 10
# ---------------------------------------------------------------------------

WITHIN_VARIANTS = ("within_subject", "within_subject_recentred", "within_subject_stretched")


def compare_within_with_job_ten(rows: pd.DataFrame, procrustes: pd.DataFrame | None) -> float:
    """Largest difference of ``within_subject`` with job 10 (0 when the training is reproducible)."""
    if procrustes is None:
        return np.nan
    joined = rows[rows["variant"] == "within_subject"].merge(
        procrustes[procrustes["variant"] == "within_subject"], on=["test_subject", "network_seed"],
        suffixes=("", "_job_ten"))
    if joined.empty:
        return np.nan
    return max(float((joined[column] - joined[f"{column}_job_ten"]).abs().max()) for column in LOSO_COLUMNS)


def merge_within(rows: pd.DataFrame, procrustes: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    difference = compare_within_with_job_ten(rows, procrustes)
    print(f"within-subject-recentred: largest difference of within_subject with job 10: {difference}")
    return {
        "within_subject_recentred_runs.csv": rows,
        "within_subject_recentred_summary.csv": summarise_procrustes(rows, WITHIN_VARIANTS),
    }


# ---------------------------------------------------------------------------
# Job 11: MDM minimum margin with larger budgets
# ---------------------------------------------------------------------------

BUDGET_KEYS = ["subject", "split_seed", "subject_trial_index", "minimum_margin"]


def add_one_budget_distance(trials: pd.DataFrame) -> pd.DataFrame:
    """Add ``<axis>_distance_at_one``: the distance of the same trial and kappa with the 1x budget."""
    one = trials.loc[trials["budget_multiplier"] == 1, BUDGET_KEYS + ["gradient_distance", "optimised_distance"]]
    one = one.rename(columns={"gradient_distance": "gradient_distance_at_one",
                              "optimised_distance": "optimised_distance_at_one"})
    return trials.merge(one, on=BUDGET_KEYS, how="left")


def summarise_budget(trials: pd.DataFrame) -> list[dict]:
    """One row per kappa and budget multiplier: flip rates, distances, gain, floor and probabilities."""
    rows = []
    for (kappa, multiplier), group in trials.groupby(["minimum_margin", "budget_multiplier"]):
        gradient = group["gradient_distance"].astype(float)
        optimised = group["optimised_distance"].astype(float)
        flipped = np.isfinite(optimised)
        at_one = group["gradient_distance_at_one"].astype(float)
        new = flipped & ~np.isfinite(at_one)
        row = {
            "minimum_margin": kappa,
            "budget_multiplier": multiplier,
            "trials": len(group),
            "gradient_flip_rate": np.isfinite(gradient).mean(),
            "optimised_flip_rate": flipped.mean(),
            "gradient_verified_rate": group["gradient_verified"].astype(bool).mean(),
            "optimised_verified_rate": group["optimised_verified"].astype(bool).mean(),
            **quantiles(failure_aware_ratio(gradient, group["budget"]), "gradient_budget_fraction"),
            **quantiles(failure_aware_ratio(optimised, group["budget"]), "optimised_budget_fraction"),
            "flipped_trials": int(flipped.sum()),
            **quantiles((optimised / group["budget"])[flipped], "optimised_budget_fraction_flipped"),
            "both_success_trials": int((np.isfinite(gradient) & flipped).sum()),
            **quantiles(both_success_ratio(optimised, gradient), "optimised_to_gradient"),
            "optimised_gain_over_five_percent_share": (both_success_ratio(optimised, gradient) < 0.95).mean(),
            **quantiles(failure_aware_ratio(optimised, group["margin_floor"]), "optimised_to_floor"),
            **quantiles((optimised / group["margin_floor"])[flipped], "optimised_to_floor_flipped"),
            "new_flips": int(new.sum()),
            **quantiles((optimised / group["budget"])[new], "new_flips_budget_fraction"),
            "gradient_same_as_one_budget_trials": int((np.isfinite(gradient) & np.isfinite(at_one)).sum()),
            "gradient_largest_difference_with_one_budget": float(
                (gradient - at_one)[np.isfinite(gradient) & np.isfinite(at_one)].abs().max())
            if (np.isfinite(gradient) & np.isfinite(at_one)).any() else np.nan,
        }
        probability = group.loc[flipped, "optimised_probability"]
        row.update({**quantiles(probability, "optimised_probability"),
                    "optimised_probability_p05": quantile(probability, 0.05),
                    "optimised_probability_p95": quantile(probability, 0.95)})
        rows.append(row)
    return rows


def compare_budget_with_job_eight(trials: pd.DataFrame, minimum_margin: pd.DataFrame | None) -> dict:
    """Paired check: the 1x budget rows of job 11 repeat job 8."""
    if minimum_margin is None:
        return {}
    keys = ["subject", "split_seed", "subject_trial_index", "minimum_margin"]
    one = trials[trials["budget_multiplier"] == 1]
    joined = one.merge(minimum_margin[keys + ["gradient_distance", "optimised_distance"]], on=keys,
                       suffixes=("", "_job_eight"))
    check = {"paired_trials": len(joined), "rows_with_one_budget": len(one)}
    for axis in ("gradient", "optimised"):
        first, second = joined[f"{axis}_distance"].astype(float), joined[f"{axis}_distance_job_eight"].astype(float)
        check[f"{axis}_same_failures"] = bool((np.isfinite(first) == np.isfinite(second)).all())
        finite = np.isfinite(first) & np.isfinite(second)
        check[f"{axis}_largest_difference"] = float((first - second)[finite].abs().max()) if finite.any() else np.nan
    return check


def merge_budget(trials: pd.DataFrame, minimum_margin: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "mdm-minimum-margin-budget")
    check = compare_budget_with_job_eight(trials, minimum_margin)
    if check:
        print("mdm-minimum-margin-budget: comparison with mdm-minimum-margin:", check)
    trials = add_one_budget_distance(trials)
    return {
        "mdm_minimum_margin_budget_trials.csv.gz": trials,
        "mdm_minimum_margin_budget_summary.csv": with_scopes(trials, summarise_budget),
    }


# ---------------------------------------------------------------------------
# Jobs 12 and 13: rank-one axes of the cross-subject and within-subject models
# ---------------------------------------------------------------------------

AXIS_PROTOCOLS = ("other_session", "split_0")
SPDNET_AXES = ("first", "positive", "negative")
REGION_NAMES = ("c3", "c4", "cz", "other")


def parse_vectors(column: pd.Series) -> np.ndarray:
    """Space-separated numbers of each row as one matrix (one row per vector)."""
    return np.array([np.array(text.split(), dtype=float) for text in column])


def shuffled_cosine(trials: pd.DataFrame, first: str, second: str) -> pd.Series:
    """``|cos|`` between the ``first`` pattern of a trial and the ``second`` pattern of another trial.

    Baseline for the pattern cosines. Inside each group of trials with the
    same subject, protocol and target class (and network seed, if present),
    each trial is paired with the previous trial of the group (the first with
    the last). The result has the index of ``trials``; it is NaN for a group
    with one trial.
    """
    keys = [key for key in ("test_subject", "network_seed", "protocol", "target_class") if key in trials.columns]
    values = pd.Series(np.nan, index=trials.index, dtype=float)
    for _, group in trials.groupby(keys):
        if len(group) < 2:
            continue
        own = parse_vectors(group[first])
        other = np.roll(parse_vectors(group[second]), 1, axis=0)
        values[group.index] = np.abs(np.sum(own * other, axis=1)) / (
            np.linalg.norm(own, axis=1) * np.linalg.norm(other, axis=1))
    return values


def baseline_columns(group: pd.DataFrame, cosine: str, first: str, second: str, prefix: str) -> dict:
    """Shuffled baseline of a pattern cosine, and the paired comparison on the same trials."""
    shuffled = shuffled_cosine(group, first, second)
    paired = shuffled.notna()
    difference = group.loc[paired, cosine] - shuffled[paired]
    return {
        **quantiles(shuffled[paired], f"{prefix}_shuffled"),
        f"{prefix}_paired_trials": int(paired.sum()),
        f"{prefix}_minus_shuffled_median": quantile(difference, 0.5),
        f"{prefix}_above_shuffled_share": float((difference > 0).mean()) if paired.any() else np.nan,
    }


def region_means(group: pd.DataFrame, prefix: str) -> dict:
    return {f"{prefix}_share_{region}_mean": group[f"{prefix}_share_{region}"].mean() for region in REGION_NAMES}


def summarise_mdm_axes(trials: pd.DataFrame) -> list[dict]:
    """One row per protocol: cosines, signs, electrodes and transfer of the axes."""
    rows = []
    for protocol, group in trials.groupby("protocol"):
        within_own = group["within_own_distance"].astype(float)
        within_cross = group["within_cross_axis_distance"].astype(float)
        cross_own = group["cross_own_distance"].astype(float)
        cross_within = group["cross_within_axis_distance"].astype(float)
        rows.append({
            "protocol": protocol,
            "trials": len(group),
            **quantiles(group["cosine_pattern"], "cosine_pattern"),
            **baseline_columns(group, "cosine_pattern", "cross_pattern", "within_pattern", "cosine_pattern"),
            **quantiles(group["cosine_axis"], "cosine_axis"),
            "cosine_axis_without_mapping_median": quantile(group["cosine_axis_without_mapping"], 0.5),
            "cosine_pattern_above_half_share": (group["cosine_pattern"] > 0.5).mean(),
            "same_sign_share": group["same_sign"].astype(bool).mean(),
            "top_electrode_agreement_share": group["top_electrode_agreement"].astype(bool).mean(),
            **region_means(group, "cross"),
            **region_means(group, "within"),
            "within_own_flip_rate": np.isfinite(within_own).mean(),
            "within_cross_axis_flip_rate": np.isfinite(within_cross).mean(),
            "within_transfer_trials": int((np.isfinite(within_own) & np.isfinite(within_cross)).sum()),
            **quantiles(both_success_ratio(within_cross, within_own), "within_cross_to_own"),
            "cross_own_flip_rate": np.isfinite(cross_own).mean(),
            "cross_within_axis_flip_rate": np.isfinite(cross_within).mean(),
            "cross_transfer_trials": int((np.isfinite(cross_own) & np.isfinite(cross_within)).sum()),
            **quantiles(both_success_ratio(cross_within, cross_own), "cross_within_to_own"),
            "rotation_orthogonality_error_max": float(group["rotation_orthogonality_error"].max()),
        })
    return rows


def summarise_spdnet_axes(trials: pd.DataFrame) -> list[dict]:
    """One row per protocol: cosines of the first, positive and negative axes, signs and electrodes."""
    rows = []
    for protocol, group in trials.groupby("protocol"):
        row = {"protocol": protocol, "trials": len(group),
               "first_same_sign_share": group["first_same_sign"].astype(bool).mean(),
               **quantiles(group["cosine_plane"], "cosine_plane")}
        for axis in SPDNET_AXES:
            row.update(baseline_columns(group, f"cosine_{axis}_pattern", f"cross_{axis}_pattern",
                                        f"within_{axis}_pattern", f"cosine_{axis}_pattern"))
            row.update(quantiles(group[f"cosine_{axis}_axis"], f"cosine_{axis}_axis"))
            row.update(quantiles(group[f"cosine_{axis}_pattern"], f"cosine_{axis}_pattern"))
            row[f"{axis}_top_electrode_agreement_share"] = (
                group[f"cross_{axis}_top_electrode"] == group[f"within_{axis}_top_electrode"]).mean()
            row.update(region_means(group, f"cross_{axis}"))
            row.update(region_means(group, f"within_{axis}"))
        row["rotation_orthogonality_error_max"] = float(group["rotation_orthogonality_error"].max())
        rows.append(row)
    return rows


def axis_accuracies(trials: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of the cross and within models, and the number of trials kept, per within-subject model.

    ``within_model`` is ``split_0``, or ``trained_on_<session>`` for the
    ``other_session`` protocol (the session that is not the session of the trials).
    """
    sessions = sorted(trials["session"].unique())
    other = {session: next((name for name in sessions if name != session), session) for session in sessions}
    within_model = np.where(trials["protocol"] == "split_0", "split_0",
                            "trained_on_" + trials["session"].map(other))
    trials = trials.assign(within_model=within_model)
    keys = [key for key in ("test_subject", "network_seed", "protocol", "within_model") if key in trials.columns]
    return trials.groupby(keys).agg(cross_accuracy=("cross_accuracy", "first"),
                                    within_accuracy=("within_accuracy", "first"),
                                    protocol_trials=("protocol_trials", "first"),
                                    both_correct_trials=("both_correct_trials", "first")).reset_index()


def merge_mdm_axes(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "cross-subject-axes-mdm")
    keys = ["test_subject", "protocol", "subject_trial_index"]
    return {
        "cross_subject_axes_mdm_trials.csv.gz": trials.drop(columns=["cross_pattern", "within_pattern"]),
        "cross_subject_axes_mdm_patterns.csv.gz": trials[keys + ["cross_pattern", "within_pattern"]],
        "cross_subject_axes_mdm_summary.csv": with_scopes(trials, summarise_mdm_axes, by="test_subject"),
        "cross_subject_axes_mdm_accuracy.csv": axis_accuracies(trials),
    }


def merge_spdnet_axes(trials: pd.DataFrame) -> dict[str, pd.DataFrame]:
    require_ok_status(trials, "cross-subject-axes-spdnet")
    keys = ["test_subject", "network_seed", "protocol", "subject_trial_index"]
    patterns = [f"{model}_{axis}_pattern" for axis in SPDNET_AXES for model in ("cross", "within")]
    return {
        "cross_subject_axes_spdnet_trials.csv.gz": trials.drop(columns=patterns),
        "cross_subject_axes_spdnet_patterns.csv.gz": trials[keys + patterns],
        "cross_subject_axes_spdnet_summary.csv": with_scopes(trials, summarise_spdnet_axes, by="test_subject"),
        "cross_subject_axes_spdnet_accuracy.csv": axis_accuracies(trials),
    }


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def job_manifest(job: str, table: pd.DataFrame | None, missing: int) -> dict:
    """Tasks, rows and code commits of one job (``commit`` column of the result files)."""
    entry = {"tasks": tasks.task_count(job), "tasks_with_result": tasks.task_count(job) - missing,
             "rows": 0 if table is None else len(table), "commits": {}}
    if table is not None:
        if "commit" in table.columns:
            counts = table["commit"].fillna("unknown").astype(str).value_counts()
            entry["commits"] = {commit: int(count) for commit, count in counts.items()}
        else:
            entry["commits"] = {"not recorded": len(table)}
    return entry


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def merge_all(results_directory) -> tuple[dict[str, pd.DataFrame], dict]:
    """Merged tables by file name, and the manifest (one entry per job)."""
    tables = {}
    loaded = {}
    manifest = {}
    for job in tasks.JOBS:
        table, missing = read_job(results_directory, job)
        total = tasks.task_count(job)
        print(f"{job}: {total - missing} / {total} tasks")
        loaded[job] = table
        manifest[job] = job_manifest(job, table, missing)
    if loaded["mdm-directions"] is not None:
        tables.update(merge_mdm_directions(loaded["mdm-directions"]))
    if loaded["spdnet-cross-validation"] is not None:
        tables.update(merge_cross_validation(loaded["spdnet-cross-validation"]))
    if loaded["spdnet-directions"] is not None:
        tables.update(merge_spdnet_directions(loaded["spdnet-directions"], loaded["mdm-directions"]))
    if loaded["leave-one-subject-out"] is not None:
        tables["leave_one_subject_out_runs.csv"] = loaded["leave-one-subject-out"]
        tables["leave_one_subject_out.csv"] = summarise_leave_one_subject_out(loaded["leave-one-subject-out"])
    recentred = loaded["leave-one-subject-out-recentred"]
    if recentred is not None:
        difference = compare_with_batch_one(recentred, loaded["leave-one-subject-out"])
        print(f"leave-one-subject-out-recentred: largest difference of raw_all with job 4: {difference}")
        tables["leave_one_subject_out_recentred_runs.csv"] = recentred
        tables["leave_one_subject_out_recentred.csv"] = summarise_leave_one_subject_out_recentred(recentred)
    if loaded["spdnet-rank-two"] is not None:
        tables.update(merge_rank_two(loaded["spdnet-rank-two"], loaded["spdnet-directions"]))
    if loaded["spdnet-axis-optimisation"] is not None:
        tables.update(merge_axis_optimisation(loaded["spdnet-axis-optimisation"]))
    if loaded["mdm-minimum-margin"] is not None:
        tables.update(merge_minimum_margin(loaded["mdm-minimum-margin"]))
    if loaded["unbalanced-recentring"] is not None:
        tables.update(merge_unbalanced(loaded["unbalanced-recentring"], recentred))
    if loaded["procrustes-alignment"] is not None:
        tables.update(merge_procrustes(loaded["procrustes-alignment"], recentred))
    if loaded["within-subject-recentred"] is not None:
        tables.update(merge_within(loaded["within-subject-recentred"], loaded["procrustes-alignment"]))
    if loaded["mdm-minimum-margin-budget"] is not None:
        tables.update(merge_budget(loaded["mdm-minimum-margin-budget"], loaded["mdm-minimum-margin"]))
    if loaded["cross-subject-axes-mdm"] is not None:
        tables.update(merge_mdm_axes(loaded["cross-subject-axes-mdm"]))
    if loaded["cross-subject-axes-spdnet"] is not None:
        tables.update(merge_spdnet_axes(loaded["cross-subject-axes-spdnet"]))
    for job, entry in manifest.items():
        entry["outputs"] = sorted(name for name in tables if _output_job(name) == job)
    return tables, manifest


_OUTPUT_PREFIXES = {
    "mdm_directions_": "mdm-directions",
    "mdm_gradient_axis_same_splits": "spdnet-directions",
    "spdnet_cross_validation_": "spdnet-cross-validation",
    "spdnet_directions_": "spdnet-directions",
    "leave_one_subject_out_recentred": "leave-one-subject-out-recentred",
    "leave_one_subject_out": "leave-one-subject-out",
    "spdnet_rank_two_": "spdnet-rank-two",
    "spdnet_axis_optimisation_": "spdnet-axis-optimisation",
    "unbalanced_recentring_": "unbalanced-recentring",
    "procrustes_alignment_": "procrustes-alignment",
    "within_subject_recentred_": "within-subject-recentred",
    # Before "mdm_minimum_margin_": the first matching prefix wins.
    "mdm_minimum_margin_budget_": "mdm-minimum-margin-budget",
    "mdm_minimum_margin_": "mdm-minimum-margin",
    "cross_subject_axes_mdm_": "cross-subject-axes-mdm",
    "cross_subject_axes_spdnet_": "cross-subject-axes-spdnet",
}


def _output_job(name: str) -> str | None:
    """Job that produces a merged table (the first matching prefix)."""
    for prefix, job in _OUTPUT_PREFIXES.items():
        if name.startswith(prefix):
            return job
    return None


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="sweep-results")
    parser.add_argument("--output-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    output = Path(options.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    tables, manifest = merge_all(options.results_directory)
    for name, table in tables.items():
        # Fixed gzip time stamp, so that the same table gives the same file.
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        table.to_csv(output / name, index=False, float_format=FLOAT_FORMAT, compression=compression)
        print(f"written {output / name} ({len(table)} rows)")
    with open(output / "manifest.json", "w") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"written {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
