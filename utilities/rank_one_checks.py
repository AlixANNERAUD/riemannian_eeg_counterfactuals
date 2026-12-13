"""Checks and tables for the optimised rank-one axes of the MDM (notebook 08).

The functions use `utilities/rank_one_optimization.py` and
`utilities/counterfactuals.py`. They do not change these modules.
"""

import numpy as np
import pandas as pd
from pyriemann.geometry.distance import distance_riemann

from utilities.counterfactual_protocol import centres_by_label, distance_to_centre
from utilities.counterfactuals import mdm_margin, mdm_margin_gradient, search_target_on_ray
from utilities.covariances import is_positive_definite
from utilities.rank_one_optimization import (
    flip_distance_gradient,
    gradient_axis,
    margin_floor,
    prepare_rank_one_problem,
    project_on_sphere_tangent,
    rank_one_counterfactual,
    rank_one_flip_distance,
    rank_one_ray_margin_derivatives,
    retract_on_sphere,
)


def target_budget(mdm, C, target) -> float:
    """Budget of a trial: the AIRM distance between the trial and the centre of the target class."""
    centre = centres_by_label(mdm)[target]
    return distance_to_centre(C, centre)


def verify_rank_one_counterfactual(mdm, C, u, sign, target, budget, *, grid_size, tolerance) -> dict:
    """Check an optimised axis with the search of notebook 05 and with the MDM of pyRiemann.

    The function searches the first flip on the ray of the axis, builds the
    counterfactual and checks four things: the matrix is SPD, the MDM
    predicts the target class with a positive margin, the change has rank 1,
    and the AIRM distance, computed again, respects the budget. The result has
    the keys `verified`, `checked_distance` and `airm_distance`. The two
    distances are `nan` when the search finds no flip.
    """
    direction = sign * np.outer(u, u)
    check = search_target_on_ray(mdm, C, direction, target, budget, grid_size=grid_size, tolerance=tolerance)
    if not check["success"]:
        return {"verified": False, "checked_distance": np.nan, "airm_distance": np.nan}
    checked_distance = check["distance"]
    counterfactual = rank_one_counterfactual(C, u, sign, checked_distance)
    is_spd = is_positive_definite(counterfactual)
    prediction = mdm.predict(counterfactual[None])[0]
    final_margin = mdm_margin(mdm, counterfactual, target)
    rank_tolerance = 1e-10 * np.linalg.norm(C, 2)
    change_rank = np.linalg.matrix_rank(counterfactual - C, tol=rank_tolerance)
    airm_distance = distance_riemann(C, counterfactual)
    within_budget = airm_distance <= budget + 2 * tolerance
    verified = bool(is_spd and prediction == target and final_margin > 0 and change_rank == 1 and within_budget)
    return {"verified": verified, "checked_distance": checked_distance, "airm_distance": airm_distance}


def margin_derivative_check(mdm, C, target, step: float) -> dict:
    """Compare the fast derivatives of the margin with finite differences on the MDM of pyRiemann.

    The point is the middle of the budget, on the ray of the gradient axis.
    The result has the keys `margin_error` (fast margin against the MDM),
    `derivative_r`, `error_r` (relative error of the derivative along the
    ray), `derivative_u` and `error_u` (relative error of the slope along the
    descent direction on the sphere).
    """
    problem = prepare_rank_one_problem(mdm, C, target)
    u, sign = gradient_axis(mdm, C, target)
    r = 0.5 * target_budget(mdm, C, target)
    fast_margin, gradient_u, derivative_r = rank_one_ray_margin_derivatives(problem, u, sign, r)

    model_margin = mdm_margin(mdm, rank_one_counterfactual(C, u, sign, r), target)
    margin_error = abs(fast_margin - model_margin)

    forward = mdm_margin(mdm, rank_one_counterfactual(C, u, sign, r + step), target)
    backward = mdm_margin(mdm, rank_one_counterfactual(C, u, sign, r - step), target)
    measured_r = (forward - backward) / (2 * step)
    error_r = abs(measured_r - derivative_r) / abs(derivative_r)

    tangent = project_on_sphere_tangent(u, gradient_u)
    tangent = tangent / np.linalg.norm(tangent)
    predicted_u = float(gradient_u @ tangent)
    moved_forward = retract_on_sphere(u, step * tangent)
    moved_backward = retract_on_sphere(u, -step * tangent)
    forward = mdm_margin(mdm, rank_one_counterfactual(C, moved_forward, sign, r), target)
    backward = mdm_margin(mdm, rank_one_counterfactual(C, moved_backward, sign, r), target)
    measured_u = (forward - backward) / (2 * step)
    error_u = abs(measured_u - predicted_u) / abs(predicted_u)
    return {
        "margin_error": margin_error,
        "derivative_r": derivative_r,
        "error_r": error_r,
        "derivative_u": predicted_u,
        "error_u": error_u,
    }


def flip_distance_gradient_check(mdm, C, target, rng, steps, *, grid_size, tolerance) -> list:
    """Compare the gradient of the flip distance with finite differences.

    The check runs at the gradient axis. It tests two directions on the
    sphere: the descent direction (`descente`) and a random tangent direction
    (`hasard`). Each result is a dict with the keys `direction`, `predicted`
    (predicted slope) and `errors` (relative error for each step in `steps`).
    """
    budget = target_budget(mdm, C, target)
    problem = prepare_rank_one_problem(mdm, C, target)
    u, sign = gradient_axis(mdm, C, target)
    found = rank_one_flip_distance(problem, u, sign, budget, grid_size=grid_size, tolerance=tolerance)
    gradient, _ = flip_distance_gradient(problem, u, sign, found["distance"])

    descent = -gradient / np.linalg.norm(gradient)
    random_direction = project_on_sphere_tangent(u, rng.standard_normal(len(u)))
    random_direction = random_direction / np.linalg.norm(random_direction)
    results = []
    for label, tangent in (("descente", descent), ("hasard", random_direction)):
        predicted = float(gradient @ tangent)
        errors = {}
        for step in steps:
            moved_forward = retract_on_sphere(u, step * tangent)
            moved_backward = retract_on_sphere(u, -step * tangent)
            forward = rank_one_flip_distance(problem, moved_forward, sign, budget, grid_size=grid_size, tolerance=tolerance)
            backward = rank_one_flip_distance(problem, moved_backward, sign, budget, grid_size=grid_size, tolerance=tolerance)
            measured = (forward["distance"] - backward["distance"]) / (2 * step)
            errors[step] = abs(measured - predicted) / abs(predicted)
        results.append({"direction": label, "predicted": predicted, "errors": errors})
    return results


def floor_table(mdm, X_test, directions: pd.DataFrame) -> pd.DataFrame:
    """Floor `|m0| / 2` and local slopes of each trial, with the ratios of notebook 08 (section 3).

    `directions` is the table of `compare_rank_one_directions`, as a
    `DataFrame`. A failed search counts as an infinite distance. The ratio
    columns are `gradient_rank1_floor_ratio`, `gradient_floor_ratio` and
    `first_order_ratio` (distance of the gradient axis divided by
    `|m0| / |lambda_max(G)|`).
    """
    rows = []
    for row in directions.itertuples():
        C = X_test[row.trial_index]
        start_margin = mdm_margin(mdm, C, row.target_class)
        floor = margin_floor(mdm, C, row.target_class)
        gradient = mdm_margin_gradient(mdm, C, row.target_class)
        gradient_norm = float(np.linalg.norm(gradient))
        rank_one_slope = float(np.max(np.abs(np.linalg.eigvalsh(gradient))))
        rows.append(
            {
                "trial_index": row.trial_index,
                "initial_class": row.initial_class,
                "start_margin": start_margin,
                "floor": floor,
                "gradient_norm": gradient_norm,
                "rank_one_slope": rank_one_slope,
                "first_order_estimate": abs(start_margin) / rank_one_slope,
                "gradient_rank1_distance": row.gradient_rank1_distance,
                "gradient_distance": row.gradient_distance,
            }
        )
    floors = pd.DataFrame(rows)
    floors["gradient_rank1_floor_ratio"] = floors["gradient_rank1_distance"].fillna(np.inf) / floors["floor"]
    floors["gradient_floor_ratio"] = floors["gradient_distance"].fillna(np.inf) / floors["floor"]
    floors["first_order_ratio"] = floors["gradient_rank1_distance"] / floors["first_order_estimate"]
    return floors
