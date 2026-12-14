"""Batch 8: rank-two direction of the SPDNet optimised on St(22, 2) x R.

Same grid, networks, trials and budget as jobs 3, 6 and 7
(`spdnet_directions`, `spdnet_rank_two`, `spdnet_axis_optimisation`): the
SPDNet is trained on the CPU, frozen in float64, and each test trial that the
frozen network classifies correctly is moved toward the other class. Budget:
1x the AIRM distance to the opposite MDM centre. For each trial,
`scripts/sweeps/rank_two_optimisation_rows.py` gives the flip distances of
the fixed directions (full gradient, gradient axis, rank-two direction of the
gradient), the optimised rank-two direction
(`utilities/spdnet_rank_two_optimization.py`, derivatives by automatic
differentiation), its independent check and, on the first trials, a check of
the derivatives. The optimised rank-one axis of the same trial is the one of
job 7 (start ``gradient``), joined in the merge.

Independent check: ``check_predicted_target`` and ``check_margin`` come from
the frozen float64 network on the matrix rebuilt with a matrix exponential.
``check_float32_predicted_target`` and ``check_float32_margin`` come from the
original float32 network (the network before `freeze_spdnet_float64`), the
only check that does not use the network of the search.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps import rank_two_optimisation_rows as rows_module
from scripts.sweeps.spdnet_directions import prepare_spdnet_task


def model_functions(model, network, C, target: int, budget: float) -> rows_module.ModelFunctions:
    """The functions of `rank_two_optimisation_rows.ModelFunctions` for the SPDNet."""
    from utilities.rank_two_optimization import descend_on_rank_two
    from utilities.spdnet_counterfactuals import search_target_on_ray_spdnet, spdnet_logits
    from utilities.spdnet_rank_two_optimization import (
        SpdnetRankTwoProblem, spdnet_rank_two_flip_distance, spdnet_rank_two_flip_distance_gradient,
    )

    problem = SpdnetRankTwoProblem(model, C, target)
    inner_search = dict(grid_size=common.GRID_SIZE, tolerance=rows_module.INNER_TOLERANCE)

    def search(direction):
        return search_target_on_ray_spdnet(model, C, direction, target, budget, grid_size=common.GRID_SIZE,
                                           tolerance=common.DISTANCE_TOLERANCE)

    def flip_distance(U, angle):
        return spdnet_rank_two_flip_distance(problem, U, angle, budget, **inner_search)

    def flip_gradient(U, angle, distance):
        return spdnet_rank_two_flip_distance_gradient(problem, U, angle, distance)

    def optimise(U, angle):
        return descend_on_rank_two(
            flip_distance, flip_gradient, U, angle, max_iterations=rows_module.MAX_ITERATIONS,
            initial_step=rows_module.INITIAL_STEP, max_step=rows_module.MAX_STEP,
        )

    def margin(U, angle, distance):
        return float(problem.margins(U, angle, [distance])[0])

    def derivatives(U, angle, distance):
        return problem.margin_derivatives(U, angle, distance)

    def logit_margin(network_model, matrix):
        logits = spdnet_logits(network_model, matrix[None])[0]
        return float(logits[target] - logits[1 - target]), int(np.argmax(logits))

    def predict(matrix):
        _, predicted = logit_margin(model, matrix)
        return predicted

    def check(matrix):
        margin_float64, _ = logit_margin(model, matrix)
        margin_float32, predicted_float32 = logit_margin(network, matrix)
        return {"margin": margin_float64, "float32_predicted_target": bool(predicted_float32 == target),
                "float32_margin": margin_float32}

    return rows_module.ModelFunctions(
        search=search, optimise=optimise, margin=margin, derivatives=derivatives,
        predict=predict, check=check,
    )


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import whitened_log
    from utilities.spdnet_counterfactuals import spdnet_margin, spdnet_margin_gradient

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, network = task["model"], task["network"]
    network.eval()
    X_test, y_test, y_test_int = task["X_test"], task["y_test"], task["y_test_int"]
    predictions = task["float64_predictions"]

    rows = []
    for position, index in enumerate(np.flatnonzero(predictions == y_test_int)):
        C, target = X_test[index], 1 - int(predictions[index])
        row = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
               "initial_class": int(predictions[index]), "target_class": target,
               "mdm_correct": bool(task["mdm_predictions"][index] == y_test[index]),
               "status": "ok", "error": ""}
        try:
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))
            row.update(budget=budget, initial_margin=spdnet_margin(model, C, target))
            functions = model_functions(model, network, C, target, budget)
            row.update(rows_module.trial_columns(
                C, target, budget, spdnet_margin_gradient(model, C, target), functions,
                check_derivatives=position < rows_module.DERIVATIVE_CHECKS))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(task["task_columns"])
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-rank-two-optimisation", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
