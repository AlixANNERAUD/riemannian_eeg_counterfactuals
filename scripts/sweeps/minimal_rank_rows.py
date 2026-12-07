"""Result row of one trial for the minimal-rank jobs (MDM and SPDNet).

The jobs `mdm-minimal-rank` and `spdnet-minimal-rank` ask how many rank-one
components a counterfactual needs. This module does the computation of one
trial and does not depend on the model: the job gives the margin function,
the gradient function and an independent check of a counterfactual.

Notation: C is the trial, G the margin gradient at C in the whitened
coordinates of C, ``G = sum_i lambda_i u_i u_i^T`` its eigen-decomposition
with signed eigenvalues, n the number of electrodes (22), kappa the minimum
margin. Every search follows the ray ``C(r) = C^1/2 exp(r S / ||S||) C^1/2``
on a grid with the step of the 65-point grid of the budget, up to 3 times the
budget, then a bisection to 1e-6. The budget is the AIRM distance from C to
the MDM centre of the target class. A distance at most the budget is the
result of the 1x search of batches 1 and 2 (same grid points and bisection).

Three methods give a profile of flip distances for k = 1, ..., n components:

- ``gradient``: ``S_k`` keeps the k components of G with the largest
  ``|lambda_i|``. k = 1 is the gradient axis of batch 1 (``gradient_rank1``),
  k = 2 the rank-two direction of batch 2, k = n the full gradient.
- ``magnitude`` and ``contribution``: first an iterative full-rank
  counterfactual X* (`margin_ascent`, step ``STEP``), then
  ``S* = whitened_log(C, X*)`` and its components. ``S*_k`` keeps the k
  components with the largest ``|lambda_i|`` (``magnitude``) or with the
  largest first-order contribution ``lambda_i u_i^T G u_i`` (``contribution``).

Columns of a method (``<method>`` is one of the three names):

- ``<method>_k<kk>_distance``: flip distance of the truncation to kk
  components, NaN when the ray does not reach kappa within 3 budgets;
- ``<method>_kmin_1x``, ``<method>_kmin_3x``: smallest k that reaches kappa
  within 1 and 3 budgets (NaN when no k does);
- ``<method>_k_within_10_percent``, ``<method>_k_within_25_percent``: smallest
  k whose distance is at most 1.1 and 1.25 times the distance of k = n.

Checks of a reported counterfactual (``<method>_kmin_1x``, ``<method>_kmin_3x``
and ``ascent``), columns ``<name>_check_<field>``: the matrix is rebuilt
without a matrix exponential (`rebuild_on_ray`), then `verify_counterfactual`
checks it (SPD, rank of the change at most k, AIRM distance equal to the
reported distance to 1e-6, prediction of the independent model), and the job
gives the margin of the rebuilt matrix (``independent_margin``) and, for the
SPDNet, the margin of the original float32 network. ``passed`` needs all
these checks and a margin above kappa. The ascent counterfactual is checked
as it is (no rebuild, its change has full rank).
"""

from __future__ import annotations

import math

import numpy as np

STEP = 0.005
FINE_STEP = STEP / 4
BUDGET_MULTIPLIER = 3
NEAR_FULL_RATIOS = {"10_percent": 1.1, "25_percent": 1.25}
METHODS = ("gradient", "magnitude", "contribution")
CHECK_FIELDS = ("passed", "spd", "change_rank", "rank_ok", "distance_error", "within_budget",
                "predicted_target", "search_margin", "independent_margin", "rebuild_difference")


def format_vector(vector) -> str:
    """Vector as space-separated numbers with 10 significant digits."""
    return " ".join(f"{value:.10g}" for value in np.asarray(vector, dtype=float))


def empty_check(name: str, extra_fields=()) -> dict:
    """Check columns of a counterfactual that does not exist."""
    columns = {f"{name}_check_{field}": np.nan for field in (*CHECK_FIELDS, *extra_fields)}
    columns[f"{name}_check_passed"] = False
    return columns


def check_counterfactual(name, C, matrix, *, target, distance, rank, budget, search_margin, search_covariance,
                         minimum_margin, independent_check) -> dict:
    """Independent checks of one counterfactual, as ``<name>_check_<field>`` columns.

    ``independent_check(matrix)`` returns ``predicted_target`` (bool) and
    ``independent_margin``, and can add other fields (for example the margin
    of the float32 network). The rank check allows at most ``rank``
    components; the distance check compares the AIRM distance of ``matrix``
    with ``distance``.
    """
    from utilities.rank_two import verify_counterfactual

    independent = independent_check(matrix)
    verified = verify_counterfactual(
        C, matrix, True, lambda _: bool(independent["predicted_target"]), budget=BUDGET_MULTIPLIER * budget,
        expected_rank=rank, reported_distance=distance,
    )
    margin = float(independent["independent_margin"])
    columns = {
        "passed": bool(verified["passed"] and margin > minimum_margin),
        "spd": verified["spd"], "change_rank": verified["change_rank"], "rank_ok": verified["rank_ok"],
        "distance_error": float(abs(verified["airm_distance"] - distance)),
        "within_budget": verified["within_budget"],
        "predicted_target": bool(independent["predicted_target"]),
        "search_margin": float(search_margin), "independent_margin": margin,
        "rebuild_difference": float(np.max(np.abs(matrix - search_covariance)) / np.max(np.abs(C))),
    }
    for field, value in independent.items():
        if field not in columns:
            columns[field] = value
    return {f"{name}_check_{field}": value for field, value in columns.items()}


def truncation_profile(method, C, eigenvalues, vectors, order, *, margin_function, grid, budget, minimum_margin,
                       tolerance, cache) -> tuple[dict, list]:
    """Flip distances of the truncations to 1, ..., n components of one order.

    ``cache`` maps a set of component indices to its search result, so that
    two orders of the same components search a direction once.
    Returns the columns and the search results (index k - 1).
    """
    from utilities.minimal_rank import first_crossing, smallest_rank, smallest_rank_near_full, truncated_direction

    count = len(eigenvalues)
    columns, results = {}, []
    for rank in range(1, count + 1):
        key = tuple(sorted(int(index) for index in order[:rank]))
        if key not in cache:
            direction = truncated_direction(eigenvalues, vectors, order, rank)
            cache[key] = first_crossing(margin_function, C, direction, grid, minimum_margin=minimum_margin,
                                        tolerance=tolerance)
        results.append(cache[key])
        columns[f"{method}_k{rank:02d}_distance"] = cache[key]["distance"]
    distances = np.array([result["distance"] for result in results], dtype=float)
    columns[f"{method}_kmin_1x"] = smallest_rank(distances, budget)
    columns[f"{method}_kmin_3x"] = smallest_rank(distances)
    for label, ratio in NEAR_FULL_RATIOS.items():
        columns[f"{method}_k_within_{label}"] = smallest_rank_near_full(distances, ratio)
    return columns, results


def check_smallest_ranks(method, columns, results, C, eigenvalues, vectors, order, *, target, budget,
                         minimum_margin, independent_check, extra_fields) -> dict:
    """Checks of the counterfactuals at ``<method>_kmin_1x`` and ``<method>_kmin_3x``."""
    from utilities.minimal_rank import rebuild_on_ray

    checks = {}
    for limit in ("1x", "3x"):
        name = f"{method}_kmin_{limit}"
        rank = columns[name]
        if not np.isfinite(rank):
            checks.update(empty_check(name, extra_fields))
            continue
        rank = int(rank)
        result = results[rank - 1]
        kept = np.asarray(order)[:rank]
        matrix = rebuild_on_ray(C, np.asarray(eigenvalues)[kept], np.asarray(vectors)[:, kept], result["distance"])
        checks.update(check_counterfactual(
            name, C, matrix, target=target, distance=result["distance"], rank=rank, budget=budget,
            search_margin=result["margin"], search_covariance=result["covariance"], minimum_margin=minimum_margin,
            independent_check=independent_check))
    return checks


def trial_row(C, target, budget, gradient, *, margin_function, gradient_function, independent_check,
              minimum_margin=0.0, grid_size=65, tolerance=1e-6, step=STEP, fine_step=FINE_STEP,
              extra_check_fields=()) -> dict:
    """All the columns of one trial (without the task and trial identifiers).

    ``gradient`` is the margin gradient at C, ``margin_function(matrices)``
    the margins of a stack of matrices, ``gradient_function(X)`` the margin
    gradient at X in the whitened coordinates of X.
    """
    from utilities.counterfactuals import whitened_log
    from utilities.minimal_rank import (
        contribution_order, contributions, effective_ranks, magnitude_order, margin_ascent, ray_grid,
        symmetric_components,
    )

    grid = ray_grid(budget, grid_size, BUDGET_MULTIPLIER)
    search = dict(margin_function=margin_function, grid=grid, budget=budget, minimum_margin=minimum_margin,
                  tolerance=tolerance)
    checks = dict(target=target, budget=budget, minimum_margin=minimum_margin, independent_check=independent_check,
                  extra_fields=extra_check_fields)
    row = {}

    # 1. Truncated gradient.
    gradient_values, gradient_vectors = symmetric_components(gradient)
    gradient_order = magnitude_order(gradient_values)
    ordered = gradient_values[gradient_order]
    row.update(
        gradient_norm=float(np.linalg.norm(ordered)),
        gradient_first_share=float(abs(ordered[0]) / np.linalg.norm(ordered)),
        gradient_first_eigenvalue=float(ordered[0]),
        gradient_second_eigenvalue=float(ordered[1]),
        gradient_eigenvalues=format_vector(ordered),
    )
    columns, results = truncation_profile("gradient", C, gradient_values, gradient_vectors, gradient_order,
                                          cache={}, **search)
    row.update(columns)
    row.update(check_smallest_ranks("gradient", columns, results, C, gradient_values, gradient_vectors,
                                    gradient_order, **checks))

    # 2. Iterative full-rank counterfactual, with two step sizes.
    max_steps = int(math.ceil(BUDGET_MULTIPLIER * budget / step))
    fine_max_steps = int(math.ceil(BUDGET_MULTIPLIER * budget / fine_step))
    ascent = margin_ascent(margin_function, gradient_function, C, step=step, max_steps=max_steps,
                           minimum_margin=minimum_margin, tolerance=tolerance)
    fine = margin_ascent(margin_function, gradient_function, C, step=fine_step, max_steps=fine_max_steps,
                         minimum_margin=minimum_margin, tolerance=tolerance)
    row.update(
        ascent_step=step, ascent_max_steps=max_steps, ascent_success=ascent["success"],
        ascent_distance=ascent["distance"], ascent_path_length=ascent["path_length"], ascent_steps=ascent["steps"],
        ascent_margin=ascent["margin"],
        ascent_fine_step=fine_step, ascent_fine_success=fine["success"], ascent_fine_distance=fine["distance"],
        ascent_fine_steps=fine["steps"], ascent_fine_first_axis_cosine=np.nan,
        ascent_fine_effective_rank_entropy=np.nan,
    )
    empty = {name: np.nan for name in ("counterfactual_effective_rank_entropy", "counterfactual_effective_rank_threshold",
                                       "counterfactual_first_share", "counterfactual_first_axis_gradient_cosine",
                                       "counterfactual_gradient_cosine", "counterfactual_negative_contributions",
                                       "orderings_same_first_axis")}
    row.update(empty, counterfactual_eigenvalues="")
    if not ascent["success"]:
        for method in ("magnitude", "contribution"):
            count = len(gradient_values)
            row.update({f"{method}_k{rank:02d}_distance": np.nan for rank in range(1, count + 1)})
            row.update({f"{method}_kmin_1x": np.nan, f"{method}_kmin_3x": np.nan})
            row.update({f"{method}_k_within_{label}": np.nan for label in NEAR_FULL_RATIOS})
            for limit in ("1x", "3x"):
                row.update(empty_check(f"{method}_kmin_{limit}", extra_check_fields))
        row.update(empty_check("ascent", extra_check_fields))
        return row

    step_direction = whitened_log(C, ascent["covariance"])
    values, vectors = symmetric_components(step_direction)
    by_magnitude = magnitude_order(values)
    by_contribution = contribution_order(values, vectors, gradient)
    ranks = effective_ranks(values)
    first_axis = vectors[:, by_magnitude[0]]
    row.update(
        counterfactual_effective_rank_entropy=ranks["entropy"],
        counterfactual_effective_rank_threshold=ranks["threshold"],
        counterfactual_first_share=ranks["first_share"],
        counterfactual_first_axis_gradient_cosine=float(abs(first_axis @ gradient_vectors[:, gradient_order[0]])),
        counterfactual_gradient_cosine=float(np.sum(step_direction * gradient)
                                             / (np.linalg.norm(step_direction) * np.linalg.norm(gradient))),
        counterfactual_negative_contributions=int(np.sum(contributions(values, vectors, gradient) < 0)),
        orderings_same_first_axis=bool(by_magnitude[0] == by_contribution[0]),
        counterfactual_eigenvalues=format_vector(values[by_magnitude]),
    )
    if fine["success"]:
        fine_values, fine_vectors = symmetric_components(whitened_log(C, fine["covariance"]))
        fine_first = fine_vectors[:, magnitude_order(fine_values)[0]]
        row["ascent_fine_first_axis_cosine"] = float(abs(fine_first @ first_axis))
        row["ascent_fine_effective_rank_entropy"] = effective_ranks(fine_values)["entropy"]
    row.update(check_counterfactual(
        "ascent", C, ascent["covariance"], target=target, distance=ascent["distance"], rank=len(C), budget=budget,
        search_margin=ascent["margin"], search_covariance=ascent["covariance"], minimum_margin=minimum_margin,
        independent_check=independent_check))

    # 3. Truncations of the iterative counterfactual, with two orders.
    cache = {}
    for method, order in (("magnitude", by_magnitude), ("contribution", by_contribution)):
        columns, results = truncation_profile(method, C, values, vectors, order, cache=cache, **search)
        row.update(columns)
        row.update(check_smallest_ranks(method, columns, results, C, values, vectors, order, **checks))
    return row
