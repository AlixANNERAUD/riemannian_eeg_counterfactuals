"""Job 19: smallest number of rank-one components of an SPDNet counterfactual.

Same grid, networks, trials and budget as jobs 3 and 6 (`spdnet_directions`,
`spdnet_rank_two`): the SPDNet is trained on the CPU, frozen in float64, and
each test trial that the frozen network classifies correctly is moved toward
the other class. Budget: the AIRM distance to the opposite MDM centre. A
counterfactual must reach the minimum margin kappa (``minimum_margin``):
logit(target) - logit(current) > kappa.

For each trial, `scripts.sweeps.minimal_rank_rows.trial_row` computes the
flip distances of the truncations to k = 1, ..., 22 components of the margin
gradient (``gradient``) and of an iterative full-rank counterfactual
(``magnitude`` and ``contribution`` orders), the smallest k that reaches kappa
within 1 and 3 budgets, and the checks of the reported counterfactuals. The
module docstring of `minimal_rank_rows` lists the columns.

Checks of a counterfactual: the matrix is rebuilt without a matrix
exponential, ``predicted_target`` and ``independent_margin`` come from the
frozen float64 network on the rebuilt matrix, and
``float32_predicted_target`` and ``float32_margin`` from the original float32
network (the network before `freeze_spdnet_float64`). Only the float32
network uses another code path than the search. Notebook 09 showed that this
check fails for about half of the rank-two counterfactuals at kappa = 0,
where the float64 margin is near 1e-6.

Other columns: ``initial_margin`` (negative), ``trial_index``,
``subject_trial_index``, ``initial_class``, ``target_class``, ``budget``,
``mdm_correct`` and the task columns of job 3.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_directions import prepare_spdnet_task

EXTRA_CHECK_FIELDS = ("float32_predicted_target", "float32_margin")


def margin_functions(model, network, target: int):
    """Margin of a stack of matrices, gradient at one matrix and independent check, toward ``target``."""
    from utilities.spdnet_counterfactuals import spdnet_logits, spdnet_margin_gradient

    network.eval()

    def margins(matrices):
        logits = spdnet_logits(model, matrices)
        return logits[:, target] - logits[:, 1 - target]

    def gradient(matrix):
        return spdnet_margin_gradient(model, matrix, target)

    def independent_check(matrix):
        margin = float(margins(matrix[None])[0])
        logits = spdnet_logits(network, matrix[None])[0]
        float32_margin = float(logits[target] - logits[1 - target])
        return {"predicted_target": bool(margin > 0), "independent_margin": margin,
                "float32_predicted_target": bool(int(np.argmax(logits)) == target),
                "float32_margin": float32_margin}

    return margins, gradient, independent_check


def compute(data, minimum_margin: float, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import whitened_log
    from utilities.spdnet_counterfactuals import spdnet_margin_gradient
    from scripts.sweeps.minimal_rank_rows import trial_row

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, network = task["model"], task["network"]
    X_test, y_test, y_test_int = task["X_test"], task["y_test"], task["y_test_int"]
    predictions = task["float64_predictions"]

    rows = []
    for index in np.flatnonzero(predictions == y_test_int):
        C, target = X_test[index], 1 - int(predictions[index])
        row = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
               "initial_class": int(predictions[index]), "target_class": target,
               "mdm_correct": bool(task["mdm_predictions"][index] == y_test[index]),
               "status": "ok", "error": ""}
        try:
            margins, gradient_function, independent_check = margin_functions(model, network, target)
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))
            row.update(budget=budget, initial_margin=float(margins(C[None])[0]))
            row.update(trial_row(
                C, target, budget, spdnet_margin_gradient(model, C, target), margin_function=margins,
                gradient_function=gradient_function, independent_check=independent_check,
                minimum_margin=minimum_margin, grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE,
                extra_check_fields=EXTRA_CHECK_FIELDS))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(task["task_columns"])
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-minimal-rank", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
