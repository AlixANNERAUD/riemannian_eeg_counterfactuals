"""Result row of one trial for the rank-two optimisation jobs (MDM and SPDNet).

The jobs `mdm-rank-two-optimisation` and `spdnet-rank-two-optimisation` ask
whether an optimised rank-two direction flips the model clearly closer than
the optimised rank-one axis. This module does the computation of one trial
and does not depend on the model: the job gives the model functions in a
`ModelFunctions`.

Notation: C is the trial, G the margin gradient at C in the whitened
coordinates of C, (lambda_1, u_1), (lambda_2, u_2) its two eigenpairs of
largest ``|lambda|``. A rank-two direction is S(U, theta) =
U diag(cos theta, sin theta) Uᵀ, with U an n x 2 matrix with orthonormal
columns (see `utilities/rank_two_optimization.py`). The budget is the AIRM
distance from C to the MDM centre of the target class.

Fixed directions (search of batches 1 and 2: grid of 65 points, bisection to
1e-6), columns ``<direction>_success`` and ``<direction>_distance`` (NaN on
failure):

- ``gradient``: G, all axes (rank n);
- ``first_axis``: lambda_1 u_1 u_1ᵀ, the gradient axis (rank one);
- ``rank_two``: lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ, the rank-two direction
  of the gradient.

Optimised rank-two direction (``optimised_*``): the descent of
`descend_on_rank_two` from U = [u_1, u_2] and theta = atan2(lambda_2, lambda_1),
with at most ``MAX_ITERATIONS`` accepted steps, first step ``INITIAL_STEP``,
largest step ``MAX_STEP``, flip distance to ``INNER_TOLERANCE`` (the settings
of the rank-one optimisation of batch 2). Columns:

- ``optimised_initial_distance`` (r* of the start, to 1e-9),
  ``optimised_distance`` (``inf`` on failure), ``optimised_success``,
  ``optimised_iterations``, ``optimised_evaluations``,
  ``optimised_stop_reason``, ``optimised_gradient_norm`` (norm of the
  Riemannian gradient of r* at the end);
- ``initial_angle``, ``optimised_angle`` and ``angle_change`` (radians, along
  the path of the descent);
- ``initial_large_eigenvalue``, ``initial_small_eigenvalue``,
  ``optimised_large_eigenvalue``, ``optimised_small_eigenvalue``: the two
  eigenvalues of S, the larger magnitude first (`canonical_eigenvalues`);
  ``optimised_opposite_signs``;
- ``principal_angle_small``, ``principal_angle_large`` (degrees): the
  principal angles between the start plane and the optimised plane;
- ``optimised_first_axis``, ``optimised_second_axis``: the columns of the
  optimised U, as 22 space-separated numbers.

Independent check of the optimised counterfactual (``check_*``): the matrix
is rebuilt with a matrix exponential (`rank_two_counterfactual`, not the
closed form of the search), then `verify_counterfactual` checks it: SPD
matrix, rank of the change at most 2 (``check_change_rank`` gives the rank),
AIRM distance within the budget and equal to the reported distance to 1e-6,
prediction of the target class. The job gives the prediction and the margin
(``check_margin``) of the rebuilt matrix, and the SPDNet job also the
prediction and the margin of the original float32 network.

Derivative check (``derivative_check_*``), on the first ``DERIVATIVE_CHECKS``
trials of a task: at the start point and its flip distance, relative and
absolute differences between the derivatives of the margin (exact for the
MDM, automatic differentiation for the SPDNet) and central finite differences
with the step ``FINITE_DIFFERENCE_STEP``, for r, theta and U (U along the
normalised tangent gradient, through the polar retraction), and the value of
each derivative (see `derivative_check`). NaN on the other trials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from scripts.sweeps import common

MAX_ITERATIONS = 100
INNER_TOLERANCE = 1e-9
INITIAL_STEP = 0.1
MAX_STEP = 0.5
DERIVATIVE_CHECKS = 2
FINITE_DIFFERENCE_STEP = 1e-6
FIXED_DIRECTIONS = ("gradient", "first_axis", "rank_two")
DERIVATIVE_NAMES = ("distance", "angle", "plane")
CHECK_FIELDS = ("passed", "spd", "rank_ok", "change_rank", "within_budget", "distance_error",
                "predicted_target", "margin")


@dataclass
class ModelFunctions:
    """Functions of one trial and one model.

    - ``search(direction)``: the search of batches 1 and 2 on the ray of a
      symmetric direction, a dictionary with ``success`` and ``distance``;
    - ``optimise(U, angle)``: the rank-two descent from (U, angle), the result
      of `descend_on_rank_two`;
    - ``margin(U, angle, distance)``: the margin on the rank-two ray;
    - ``derivatives(U, angle, distance)``: the partial derivatives of the
      margin (keys of `rank_two_ray_margin_derivatives`);
    - ``predict(matrix)``: the class that the model predicts for one matrix;
    - ``check(matrix)``: other values of the rebuilt counterfactual, a
      dictionary with ``margin`` (the margin of the model) and other keys if
      the job has more checks.
    """

    search: Callable
    optimise: Callable
    margin: Callable
    derivatives: Callable
    predict: Callable
    check: Callable


def format_vector(vector) -> str:
    """Vector as space-separated numbers with 10 significant digits."""
    return " ".join(f"{value:.10g}" for value in np.asarray(vector, dtype=float))


def relative_difference(exact: float, numeric: float) -> float:
    """|exact - numeric| / max(|numeric|, 1e-8)."""
    scale = max(abs(numeric), 1e-8)
    return float(abs(exact - numeric) / scale)


def derivative_check(functions: ModelFunctions, U, angle, distance) -> dict:
    """Differences between the derivatives of the margin and central finite differences.

    For each name of ``DERIVATIVE_NAMES``: ``derivative_check_<name>`` (relative
    difference, see `relative_difference`), ``derivative_check_<name>_absolute``
    (absolute difference) and ``derivative_check_<name>_value`` (the derivative
    of the model code). A small derivative makes the relative difference large
    even when the absolute difference is at the level of the rounding errors of
    the finite differences.
    """
    from utilities.rank_two_optimization import project_on_stiefel_tangent, retract_on_stiefel

    step = FINITE_DIFFERENCE_STEP
    derivatives = functions.derivatives(U, angle, distance)
    forward = functions.margin(U, angle, distance + step)
    backward = functions.margin(U, angle, distance - step)
    numeric = {"distance": (forward - backward) / (2 * step)}
    forward = functions.margin(U, angle + step, distance)
    backward = functions.margin(U, angle - step, distance)
    numeric["angle"] = (forward - backward) / (2 * step)
    exact = {"distance": derivatives["derivative_distance"], "angle": derivatives["derivative_angle"]}
    tangent = project_on_stiefel_tangent(U, derivatives["gradient_U"])
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm > 0:
        tangent = tangent / tangent_norm
        forward = functions.margin(retract_on_stiefel(U, step * tangent), angle, distance)
        backward = functions.margin(retract_on_stiefel(U, -step * tangent), angle, distance)
        numeric["plane"] = (forward - backward) / (2 * step)
        exact["plane"] = float(np.sum(derivatives["gradient_U"] * tangent))
    columns = empty_derivative_check()
    for name, value in exact.items():
        columns[f"derivative_check_{name}"] = relative_difference(value, numeric[name])
        columns[f"derivative_check_{name}_absolute"] = float(abs(value - numeric[name]))
        columns[f"derivative_check_{name}_value"] = float(value)
    return columns


def empty_derivative_check() -> dict:
    """The derivative check columns, all NaN (trials without the check)."""
    columns = {}
    for name in DERIVATIVE_NAMES:
        for suffix in ("", "_absolute", "_value"):
            columns[f"derivative_check_{name}{suffix}"] = np.nan
    return columns


def optimisation_columns(result: dict) -> dict:
    """Columns of the optimised direction (see the module docstring)."""
    from utilities.rank_two_optimization import canonical_eigenvalues, principal_angles

    initial_large, initial_small = canonical_eigenvalues(result["initial_angle"])
    final_large, final_small = canonical_eigenvalues(result["angle"])
    angles = np.degrees(principal_angles(result["initial_U"], result["U"]))
    return {
        "optimised_success": bool(result["success"]),
        "optimised_initial_distance": float(result["initial_distance"]),
        "optimised_distance": float(result["distance"]),
        "optimised_iterations": int(result["iterations"]),
        "optimised_evaluations": int(result["evaluations"]),
        "optimised_stop_reason": result["stop_reason"],
        "optimised_gradient_norm": float(result["gradient_norm"]),
        "initial_angle": float(result["initial_angle"]),
        "optimised_angle": float(result["angle"]),
        "angle_change": float(result["angle"] - result["initial_angle"]),
        "initial_large_eigenvalue": initial_large,
        "initial_small_eigenvalue": initial_small,
        "optimised_large_eigenvalue": final_large,
        "optimised_small_eigenvalue": final_small,
        "optimised_opposite_signs": bool(np.sign(final_large) != np.sign(final_small)),
        "principal_angle_small": float(angles[0]),
        "principal_angle_large": float(angles[1]),
        "optimised_first_axis": format_vector(result["U"][:, 0]),
        "optimised_second_axis": format_vector(result["U"][:, 1]),
    }


def check_columns(C, target, budget: float, result: dict, functions: ModelFunctions) -> dict:
    """Independent check of the optimised counterfactual (``check_*`` columns)."""
    from utilities.rank_two import verify_counterfactual
    from utilities.rank_two_optimization import rank_two_counterfactual

    columns = {f"check_{field}": np.nan for field in CHECK_FIELDS}
    if not result["success"]:
        return columns
    matrix = rank_two_counterfactual(C, result["U"], result["angle"], result["distance"])
    check = verify_counterfactual(
        C, matrix, target, functions.predict, budget=budget, expected_rank=2,
        reported_distance=result["distance"], tolerance=common.DISTANCE_TOLERANCE,
    )
    columns.update({
        "check_passed": bool(check["passed"]),
        "check_spd": bool(check["spd"]),
        "check_rank_ok": bool(check["rank_ok"]),
        "check_change_rank": int(check["change_rank"]),
        "check_within_budget": bool(check["within_budget"]),
        "check_distance_error": float(abs(check["airm_distance"] - result["distance"])),
        "check_predicted_target": bool(check["flipped"]),
    })
    for name, value in functions.check(matrix).items():
        columns[f"check_{name}"] = value
    return columns


def trial_columns(
    C, target, budget: float, gradient, functions: ModelFunctions, *, check_derivatives: bool,
) -> dict:
    """All the columns of one trial (see the module docstring)."""
    from utilities.rank_two import rank_two_directions
    from utilities.rank_two_optimization import gradient_plane

    U, angle, eigenvalues = gradient_plane(gradient)
    directions, _ = rank_two_directions(gradient)
    row = {
        "first_eigenvalue": float(eigenvalues[0]),
        "second_eigenvalue": float(eigenvalues[1]),
        "opposite_signs": bool(np.sign(eigenvalues[0]) != np.sign(eigenvalues[1])),
        "rank_two_share": float(np.hypot(eigenvalues[0], eigenvalues[1]) / np.linalg.norm(eigenvalues)),
    }
    for name in FIXED_DIRECTIONS:
        found = functions.search(directions[name])
        row[f"{name}_success"] = bool(found["success"])
        row[f"{name}_distance"] = float(found["distance"]) if found["success"] else np.nan
    result = functions.optimise(U, angle)
    row.update(optimisation_columns(result))
    row.update(check_columns(C, target, budget, result, functions))
    row.update(empty_derivative_check())
    if check_derivatives and result["success"]:
        row.update(derivative_check(functions, U, angle, result["initial_distance"]))
    return row
