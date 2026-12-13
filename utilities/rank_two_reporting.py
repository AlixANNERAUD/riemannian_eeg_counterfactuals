"""Summaries and checks of the rank-two comparison (notebook 09).

The functions use the helpers of `utilities/rank_two.py`. They do not change
these helpers.
"""

import numpy as np
import pandas as pd

from utilities.counterfactuals import tangent_ray
from utilities.rank_two import rank_two_directions, ratio_with_failures, verify_counterfactual


def direction_table(table: pd.DataFrame, directions) -> pd.DataFrame:
    """Success rate, relative distances and slope of each direction.

    `table` is the result of `compare_rank_two_directions` as a `DataFrame`.
    `directions` is a list of `(column name, label, rank)`. A failed search has
    an infinite distance and stays in the medians. The ratio `inf / inf` is
    undefined and ignored.
    """
    rows = []
    for name, label, rank in directions:
        success_percent = 100 * table[f"{name}_success"].astype(float).mean()
        distance = table[f"{name}_distance"]
        to_budget = ratio_with_failures(distance, table["budget"])
        to_first = ratio_with_failures(distance, table["first_axis_distance"])
        rows.append(
            {
                "direction": label,
                "rang": rank,
                "bascule (%)": success_percent,
                "distance / budget (médiane)": np.nanmedian(to_budget),
                "distance / axe 1 (médiane)": np.nanmedian(to_first),
                "pente de la marge (médiane)": table[f"{name}_slope"].median(),
            }
        )
    return pd.DataFrame(rows).set_index("direction")


def ratio_summary(numerator, denominator) -> dict:
    """Describe the ratio of two distance columns, trial by trial.

    A failed search is an infinite distance. The result has the keys
    `n_defined` (trials where the ratio is defined), `n_undefined` (both
    searches failed), `n_infinite` (only the numerator failed), `median`,
    `minimum`, `maximum` (over the defined ratios) and `n_closer` (ratios
    below 1).
    """
    ratio = ratio_with_failures(numerator, denominator)
    is_undefined = np.isnan(ratio)
    defined = ratio[~is_undefined]
    return {
        "n_defined": len(defined),
        "n_undefined": int(is_undefined.sum()),
        "n_infinite": int(np.isposinf(defined).sum()),
        "median": float(np.median(defined)),
        "minimum": float(defined.min()),
        "maximum": float(defined.max()),
        "n_closer": int(np.sum(defined < 1)),
    }


def task_statistics(table: pd.DataFrame) -> dict:
    """Statistics that the notebook compares with the sweep tables (same column names in both)."""
    to_first = ratio_with_failures(table["rank_two_distance"], table["first_axis_distance"])
    second_to_first = ratio_with_failures(table["second_axis_distance"], table["first_axis_distance"])
    rank_two_to_budget = ratio_with_failures(table["rank_two_distance"], table["budget"])
    first_to_budget = ratio_with_failures(table["first_axis_distance"], table["budget"])
    return {
        "essais": len(table),
        "rang 2 / rang 1 (médiane)": np.nanmedian(to_first),
        "rang 2 / rang 1 (minimum)": np.nanmin(to_first),
        "rang 2 / rang 1 (maximum)": np.nanmax(to_first),
        "axe 2 / axe 1 (médiane)": np.nanmedian(second_to_first),
        "distance / budget, rang 2": np.nanmedian(rank_two_to_budget),
        "distance / budget, rang 1": np.nanmedian(first_to_budget),
        "pente, axe 1": table["first_axis_slope"].median(),
        "pente, rang 2": table["rank_two_slope"].median(),
        "écart relatif des valeurs propres": table["spectral_gap"].median(),
    }


def rebuild_counterfactuals(table: pd.DataFrame, matrices, gradients, name: str):
    """Rebuild the matrix of each trial that flips, on the ray of the direction `name`.

    Return the positions of these trials in the table and the matrices.
    """
    flipped = np.flatnonzero(table[f"{name}_success"].to_numpy())
    distances = table[f"{name}_distance"].to_numpy()
    rebuilt = []
    for position in flipped:
        position_directions, _ = rank_two_directions(gradients[position])
        counterfactual = tangent_ray(matrices[position], position_directions[name], float(distances[position]))
        rebuilt.append(counterfactual)
    return flipped, rebuilt


def check_direction(table, matrices, targets, gradients, name, predict_function, *, expected_rank, tolerance) -> dict:
    """Verify every counterfactual of one direction (see `verify_counterfactual`).

    The result has the keys `flipped` and `rebuilt` (see
    `rebuild_counterfactuals`), `n_independent_ok` (SPD, rank, budget and
    distance checks), `n_same_path_ok` (prediction check, which follows the
    path of the search), `max_rank`, `max_distance_gap`, `failed` (list of
    trial indices that fail a check) and the final margins `margins`.
    """
    flipped, rebuilt = rebuild_counterfactuals(table, matrices, gradients, name)
    distances = table[f"{name}_distance"].to_numpy()
    budgets = table["budget"].to_numpy()
    trial_ids = table["trial_index"].to_numpy()
    n_independent_ok = 0
    n_same_path_ok = 0
    max_rank = 0
    max_distance_gap = 0.0
    failed = []
    for position, counterfactual in zip(flipped, rebuilt):
        reported_distance = float(distances[position])
        result = verify_counterfactual(
            matrices[position], counterfactual, targets[position], predict_function,
            budget=float(budgets[position]), expected_rank=expected_rank,
            reported_distance=reported_distance, tolerance=tolerance,
        )
        independent_checks = [result["spd"], result["rank_ok"], result["within_budget"], result["distance_ok"]]
        n_independent_ok += int(all(independent_checks))
        n_same_path_ok += int(result["flipped"])
        max_rank = max(max_rank, result["change_rank"])
        max_distance_gap = max(max_distance_gap, abs(result["airm_distance"] - reported_distance))
        if not result["passed"]:
            failed.append(int(trial_ids[position]))
    return {
        "flipped": flipped,
        "rebuilt": rebuilt,
        "n_independent_ok": n_independent_ok,
        "n_same_path_ok": n_same_path_ok,
        "max_rank": max_rank,
        "max_distance_gap": max_distance_gap,
        "failed": failed,
        "margins": table[f"{name}_margin"].to_numpy()[flipped],
    }
