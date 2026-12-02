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
"""

from __future__ import annotations

import argparse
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
    if not trials["status"].eq("ok").all():
        print("mdm-directions: trials with numerical errors:", (~trials["status"].eq("ok")).sum())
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
    if not trials["status"].eq("ok").all():
        print("spdnet-directions: trials with numerical errors:", (~trials["status"].eq("ok")).sum())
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
# Main
# ---------------------------------------------------------------------------

def merge_all(results_directory) -> dict[str, pd.DataFrame]:
    tables = {}
    loaded = {}
    for job in tasks.JOBS:
        table, missing = read_job(results_directory, job)
        total = tasks.task_count(job)
        print(f"{job}: {total - missing} / {total} tasks")
        loaded[job] = table
    if loaded["mdm-directions"] is not None:
        tables.update(merge_mdm_directions(loaded["mdm-directions"]))
    if loaded["spdnet-cross-validation"] is not None:
        tables.update(merge_cross_validation(loaded["spdnet-cross-validation"]))
    if loaded["spdnet-directions"] is not None:
        tables.update(merge_spdnet_directions(loaded["spdnet-directions"], loaded["mdm-directions"]))
    if loaded["leave-one-subject-out"] is not None:
        tables["leave_one_subject_out_runs.csv"] = loaded["leave-one-subject-out"]
        tables["leave_one_subject_out.csv"] = summarise_leave_one_subject_out(loaded["leave-one-subject-out"])
    return tables


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="sweep-results")
    parser.add_argument("--output-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    output = Path(options.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in merge_all(options.results_directory).items():
        table.to_csv(output / name, index=False, float_format=FLOAT_FORMAT)
        print(f"written {output / name} ({len(table)} rows)")


if __name__ == "__main__":
    main()
