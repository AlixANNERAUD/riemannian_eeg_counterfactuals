"""Job 17: SPDNet margin along rank-one and rank-two rays at large distances.

Same networks, splits, trials and budget as job 6 (`spdnet_rank_two`): the
SPDNet is trained on the CPU, frozen in float64, and each test trial that the
frozen network classifies correctly gets the directions of job 6 (lambda_1,
lambda_2: the two eigenvalues of largest ``|lambda|`` of the margin gradient
G, with axes u_1, u_2):

- ``first_axis``: sign(lambda_1) u_1 u_1ᵀ;
- ``second_axis``: sign(lambda_2) u_2 u_2ᵀ;
- ``rank_two``: (lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ) / sqrt(lambda_1^2 + lambda_2^2).

Along C(r) = C^1/2 exp(r D) C^1/2 (D one of these unit directions, r the AIRM
distance to C), C(r) = C + sum_i (e^(r a_i) - 1) v_i v_iᵀ with v_i = C^1/2 u_i
and a_i the weights of D. Expected behaviour (derivation, checked by the
columns below): after the BiMap layer (W^T X W) and the batch normalisation
(a congruence in evaluation mode), an axis with a positive weight gives one
eigenvalue that grows like e^(r a_i); LogEig turns it into a term
r a_i p pᵀ, and the linear layer into a margin that becomes linear in r, with
a slope that can be positive or negative. An axis with a negative weight
gives an eigenvalue of C(r) that tends to 0, but W^T C(r) W stays positive
definite, so the margin tends to the margin of the limit matrix
C - sum_{a_i < 0} v_i v_iᵀ.

Columns, for each direction (prefix ``<direction>_``):

- ``margin_at_budget_<m>``: margin at m = 1, 2 and 5 times the budget;
- ``margin_at_<r>``: margin at r = 5, 10, 15 and 20. Above r = 20, e^r makes
  the small eigenvalues of W^T C(r) W inaccurate in float64, so a growing
  direction is not evaluated further;
- for a direction with a positive weight: ``slope`` = (m(20) - m(15)) / 5,
  ``slope_previous`` = (m(15) - m(10)) / 5 (equal when the margin is
  linear) and ``intercept`` = m(20) - 20 slope;
- for a direction without positive weight: ``margin_at_50``,
  ``margin_at_100`` and ``limit`` (margin of the limit matrix);
- ``supremum``: largest margin on 201 points of [0, 20] (and the limit, if
  any), and ``supremum_distance``.

``rank_two_positive_weight`` is the weight of the axis with a positive
eigenvalue, and ``rank_two_predicted_slope`` its weight times the slope of
that axis alone (NaN when lambda_1 and lambda_2 have the same sign).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_directions import prepare_spdnet_task
from scripts.sweeps.spdnet_rank_two import signed_axes

DIRECTIONS = ("first_axis", "second_axis", "rank_two")
BUDGET_MULTIPLIERS = (1, 2, 5)
FIXED_DISTANCES = (5, 10, 15, 20)
STABLE_DISTANCES = (50, 100)
SUPREMUM_GRID = np.linspace(0, 20, 201)


def ray_matrices(C, axes, weights, distances) -> np.ndarray:
    """C(r) = C + sum_i expm1(r a_i) v_i v_iᵀ for orthonormal axes u_i (v_i = C^1/2 u_i)."""
    from pyriemann.geometry.base import sqrtm

    root = sqrtm(np.asarray(C, dtype=float))
    distances = np.atleast_1d(np.asarray(distances, dtype=float))
    matrices = np.repeat(np.asarray(C, dtype=float)[None], len(distances), axis=0)
    for axis, weight in zip(axes, weights):
        v = root @ np.asarray(axis, dtype=float)
        matrices = matrices + np.expm1(weight * distances)[:, None, None] * np.outer(v, v)[None]
    return (matrices + np.swapaxes(matrices, 1, 2)) / 2


def limit_matrix(C, axes, weights) -> np.ndarray:
    """Limit of C(r) when every weight is negative: C - sum_i v_i v_iᵀ."""
    from pyriemann.geometry.base import sqrtm

    if any(weight >= 0 for weight in weights):
        raise ValueError("the limit matrix exists only when every weight is negative")
    root = sqrtm(np.asarray(C, dtype=float))
    matrix = np.asarray(C, dtype=float).copy()
    for axis in axes:
        v = root @ np.asarray(axis, dtype=float)
        matrix = matrix - np.outer(v, v)
    return (matrix + matrix.T) / 2


def margins(model, matrices, target: int) -> np.ndarray:
    from utilities.spdnet_counterfactuals import spdnet_logits

    logits = spdnet_logits(model, matrices)
    return logits[:, target] - logits[:, 1 - target]


def direction_columns(model, C, target: int, axes, weights, budget: float) -> dict:
    """Margins at large distances, slope or limit, and supremum of one direction."""
    columns = {}
    budget_distances = [multiplier * budget for multiplier in BUDGET_MULTIPLIERS]
    values = margins(model, ray_matrices(C, axes, weights, budget_distances), target)
    for multiplier, value in zip(BUDGET_MULTIPLIERS, values):
        columns[f"margin_at_budget_{multiplier}"] = float(value)
    fixed = dict(zip(FIXED_DISTANCES, margins(model, ray_matrices(C, axes, weights, FIXED_DISTANCES), target)))
    for distance, value in fixed.items():
        columns[f"margin_at_{distance}"] = float(value)
    grid = margins(model, ray_matrices(C, axes, weights, SUPREMUM_GRID), target)
    best = int(np.argmax(grid))
    supremum, supremum_distance = float(grid[best]), float(SUPREMUM_GRID[best])
    growing = any(weight > 0 for weight in weights)
    columns["growing"] = growing
    if growing:
        slope = (fixed[20] - fixed[15]) / 5
        columns.update(slope=float(slope), slope_previous=float((fixed[15] - fixed[10]) / 5),
                       intercept=float(fixed[20] - 20 * slope), limit=np.nan)
        for distance in STABLE_DISTANCES:
            columns[f"margin_at_{distance}"] = np.nan
        if slope > 0:
            supremum, supremum_distance = np.inf, np.inf
    else:
        stable = margins(model, ray_matrices(C, axes, weights, STABLE_DISTANCES), target)
        for distance, value in zip(STABLE_DISTANCES, stable):
            columns[f"margin_at_{distance}"] = float(value)
        limit = float(margins(model, limit_matrix(C, axes, weights)[None], target)[0])
        columns.update(slope=np.nan, slope_previous=np.nan, intercept=np.nan, limit=limit)
        if limit > supremum:
            supremum, supremum_distance = limit, np.inf
    columns.update(supremum=supremum, supremum_distance=supremum_distance)
    return columns


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import whitened_log
    from utilities.spdnet_counterfactuals import spdnet_margin, spdnet_margin_gradient

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, X_test, y_test_int = task["model"], task["X_test"], task["y_test_int"]
    predictions = task["float64_predictions"]

    rows = []
    for index in np.flatnonzero(predictions == y_test_int):
        C, target = X_test[index], 1 - int(predictions[index])
        row = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
               "initial_class": int(predictions[index]), "target_class": target, "status": "ok", "error": ""}
        try:
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))
            eigenvalues, vectors = signed_axes(spdnet_margin_gradient(model, C, target))
            first, second = vectors[:, 0], vectors[:, 1]
            norm = float(np.hypot(eigenvalues[0], eigenvalues[1]))
            directions = {
                "first_axis": ([first], [float(np.sign(eigenvalues[0]))]),
                "second_axis": ([second], [float(np.sign(eigenvalues[1]))]),
                "rank_two": ([first, second], [float(eigenvalues[0] / norm), float(eigenvalues[1] / norm)]),
            }
            row.update(budget=budget, initial_margin=spdnet_margin(model, C, target),
                       first_eigenvalue=float(eigenvalues[0]), second_eigenvalue=float(eigenvalues[1]),
                       opposite_signs=bool(np.sign(eigenvalues[0]) != np.sign(eigenvalues[1])))
            for name, (axes, weights) in directions.items():
                columns = direction_columns(model, C, target, axes, weights, budget)
                row.update({f"{name}_{key}": value for key, value in columns.items()})
            row["rank_two_positive_weight"] = np.nan
            row["rank_two_predicted_slope"] = np.nan
            if row["opposite_signs"]:
                positive = "first_axis" if eigenvalues[0] > 0 else "second_axis"
                weight = float(max(eigenvalues[0], eigenvalues[1]) / norm)
                row["rank_two_positive_weight"] = weight
                row["rank_two_predicted_slope"] = weight * row[f"{positive}_slope"]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(task["task_columns"])
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-margin-limit", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
