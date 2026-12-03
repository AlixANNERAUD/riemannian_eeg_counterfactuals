"""Job 7: rank-one axis of the SPDNet optimised on the unit sphere.

Same grid, network and budget as job 3 (`spdnet_directions`). For each test
trial that the frozen float64 network classifies correctly,
`optimize_spdnet_rank_one_direction` searches the axis u (fixed sign) whose
rank-one ray flips the network first. Settings of notebook 08: at most 100
accepted steps, first step 0.1, largest step 0.5, flip distance to 1e-9 during
the optimisation. Two starts:

- ``gradient``: the strongest axis of the SPDNet margin gradient, with its sign
  (the ``gradient_rank1`` direction of job 3);
- ``second``: the second axis of the gradient, with its sign.

Each optimised axis is checked independently, as in notebook 08: the ray
search of notebook 07 (`search_target_on_ray_spdnet`, tolerance 1e-6) on the
optimised direction, then the counterfactual at this distance must be SPD,
change C by a rank-one matrix, have a positive SPDNet margin and an AIRM
distance to C within the budget (``<start>_verified``).

Columns per start: ``<start>_initial_distance`` (r* of the start),
``<start>_distance`` (r* after optimisation, ``inf`` on failure),
``<start>_verified_distance``, ``<start>_iterations``, ``<start>_stop_reason``,
``<start>_evaluations`` (margins computed), ``<start>_cosine`` (``|cos|``
between the optimised axis and its start), ``<start>_final_gradient_norm``
(norm of the Riemannian gradient of r* at the end). ``cosine_gradient_mdm``
and ``cosine_optimised_mdm`` compare the gradient axis and the optimised axis
(gradient start) with the MDM gradient axis toward the same class.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_directions import prepare_spdnet_task

MAX_ITERATIONS = 100
INNER_TOLERANCE = 1e-9
INITIAL_STEP = 0.1
MAX_STEP = 0.5
STARTS = ("gradient", "second")


def verify_rank_one_counterfactual(model, C, u, sign, target: int, budget: float) -> tuple[bool, float]:
    """Independent check of an optimised axis with the ray search of notebook 07."""
    from pyriemann.geometry.distance import distance_riemann

    from utilities.covariances import is_positive_definite
    from utilities.spdnet_counterfactuals import search_target_on_ray_spdnet, spdnet_margin

    check = search_target_on_ray_spdnet(model, C, sign * np.outer(u, u), target, budget,
                                        grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE)
    if not check["success"]:
        return False, np.inf
    matrix = check["covariance"]
    rank = np.linalg.matrix_rank(matrix - C, tol=1e-10 * np.linalg.norm(C, 2))
    verified = bool(
        is_positive_definite(matrix) and rank == 1 and spdnet_margin(model, matrix, target) > 0
        and distance_riemann(C, matrix) <= budget + 2 * common.DISTANCE_TOLERANCE
    )
    return verified, float(check["distance"])


def optimise_from(model, C, target: int, budget: float, u, sign) -> dict:
    """Optimisation from one start, its independent check and its summary columns."""
    from utilities.spdnet_rank_one_optimization import (
        SpdnetRankOneProblem, optimize_spdnet_rank_one_direction, spdnet_flip_distance_gradient,
    )

    result = optimize_spdnet_rank_one_direction(
        model, C, target, budget, initial_u=u, initial_sign=sign, max_iterations=MAX_ITERATIONS,
        initial_step=INITIAL_STEP, max_step=MAX_STEP, grid_size=common.GRID_SIZE, tolerance=INNER_TOLERANCE,
    )
    columns = {
        "sign": result["sign"], "initial_distance": result["initial_distance"], "distance": result["distance"],
        "iterations": result["iterations"], "stop_reason": result["stop_reason"],
        "evaluations": result["evaluations"], "cosine": float(abs(result["u"] @ u)),
        "final_gradient_norm": np.nan, "verified": False, "verified_distance": np.inf,
    }
    if result["success"]:
        problem = SpdnetRankOneProblem(model, C, target)
        gradient, _ = spdnet_flip_distance_gradient(problem, result["u"], result["sign"], result["distance"])
        if gradient is not None:
            columns["final_gradient_norm"] = float(np.linalg.norm(gradient))
        columns["verified"], columns["verified_distance"] = verify_rank_one_counterfactual(
            model, C, result["u"], result["sign"], target, budget)
    return columns, result["u"]


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import dominant_rank_one, mdm_margin_gradient, whitened_log
    from utilities.spdnet_counterfactuals import spdnet_margin, spdnet_margin_gradient

    from scripts.sweeps.spdnet_rank_two import signed_axes

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, mdm, encoder = task["model"], task["mdm"], task["encoder"]
    X_test, y_test, y_test_int = task["X_test"], task["y_test"], task["y_test_int"]
    predictions = task["float64_predictions"]

    rows = []
    for index in np.flatnonzero(predictions == y_test_int):
        C, target = X_test[index], 1 - int(predictions[index])
        row = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
               "initial_class": int(predictions[index]), "target_class": target,
               "mdm_correct": bool(task["mdm_predictions"][index] == y_test[index]),
               "status": "ok", "error": ""}
        for start in STARTS:
            row[f"{start}_initial_distance"] = row[f"{start}_distance"] = np.inf
            row[f"{start}_verified"] = False
        try:
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))
            eigenvalues, vectors = signed_axes(spdnet_margin_gradient(model, C, target))
            row.update(budget=budget, initial_margin=spdnet_margin(model, C, target))
            optimised = {}
            for start, axis in zip(STARTS, (0, 1)):
                columns, optimised[start] = optimise_from(
                    model, C, target, budget, vectors[:, axis], float(np.sign(eigenvalues[axis])))
                row.update({f"{start}_{name}": value for name, value in columns.items()})
            _, mdm_axis, _ = dominant_rank_one(mdm_margin_gradient(mdm, C, encoder.classes_[target]))
            row["cosine_gradient_mdm"] = float(abs(vectors[:, 0] @ mdm_axis))
            row["cosine_optimised_mdm"] = float(abs(optimised["gradient"] @ mdm_axis))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(task["task_columns"])
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-axis-optimisation", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
