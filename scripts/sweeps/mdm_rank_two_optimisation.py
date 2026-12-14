"""Batch 8: rank-two direction of the MDM optimised on St(22, 2) x R.

Same MDM, splits, trials and budget as job 1 (`mdm_directions`) and job 8
(`mdm_minimum_margin`, kappa = 0): one MDM per subject and 80/20 split, every
correctly classified test trial, budget = AIRM distance to the opposite class
centre. For each trial, `scripts/sweeps/rank_two_optimisation_rows.py` gives
the flip distances of the fixed directions (full gradient, gradient axis,
rank-two direction of the gradient), the optimised rank-two direction
(`utilities/rank_two_optimization.py`, exact derivatives), its independent
check and, on the first trials, a check of the derivatives. The optimised
rank-one axis of the same trial is the one of job 8 (kappa = 0), joined in
the merge.

Independent check: the prediction and the margin of the rebuilt matrix come
from the pyRiemann MDM (`MDM.predict`, `MDM.transform`), not from the closed
form of the search. It is the model of the search: the check confirms the
matrix and the threshold, not the model.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps import rank_two_optimisation_rows as rows_module


def model_functions(model, C, target, budget: float) -> rows_module.ModelFunctions:
    """The functions of `rank_two_optimisation_rows.ModelFunctions` for the MDM."""
    from utilities.counterfactuals import mdm_margin, search_target_on_ray
    from utilities.rank_one_optimization import prepare_rank_one_problem
    from utilities.rank_two_optimization import (
        descend_on_rank_two, rank_two_flip_distance, rank_two_flip_distance_gradient,
        rank_two_ray_margin, rank_two_ray_margin_derivatives,
    )

    problem = prepare_rank_one_problem(model, C, target)
    inner_search = dict(grid_size=common.GRID_SIZE, tolerance=rows_module.INNER_TOLERANCE)

    def search(direction):
        return search_target_on_ray(model, C, direction, target, budget, grid_size=common.GRID_SIZE,
                                    tolerance=common.DISTANCE_TOLERANCE)

    def flip_distance(U, angle):
        return rank_two_flip_distance(problem, U, angle, budget, **inner_search)

    def flip_gradient(U, angle, distance):
        return rank_two_flip_distance_gradient(problem, U, angle, distance)

    def optimise(U, angle):
        return descend_on_rank_two(
            flip_distance, flip_gradient, U, angle, max_iterations=rows_module.MAX_ITERATIONS,
            initial_step=rows_module.INITIAL_STEP, max_step=rows_module.MAX_STEP,
        )

    def margin(U, angle, distance):
        return rank_two_ray_margin(problem, U, angle, distance)

    def derivatives(U, angle, distance):
        return rank_two_ray_margin_derivatives(problem, U, angle, distance)

    def predict(matrix):
        return model.predict(matrix[None])[0]

    def check(matrix):
        return {"margin": mdm_margin(model, matrix, target)}

    return rows_module.ModelFunctions(
        search=search, optimise=optimise, margin=margin, derivatives=derivatives,
        predict=predict, check=check,
    )


def compute(data, subject: int, split_seed: int) -> list[dict]:
    from pyriemann.classification import MDM

    from utilities.counterfactuals import (
        _correctly_classified_trials, mdm_margin, mdm_margin_gradient, whitened_log,
    )
    from utilities.preprocessing import split_stratified

    covariances, labels = common.subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    accuracy = float(np.mean(model.predict(X_test) == y_test))

    rows = []
    trials = _correctly_classified_trials(model, X_test, y_test)
    for position, (index, C, initial, target) in enumerate(trials):
        target_index = list(model.classes_).index(target)
        row = {"trial_index": index, "subject_trial_index": int(test_index[index]),
               "initial_class": initial, "target_class": target,
               "initial_margin": mdm_margin(model, C, target), "status": "ok", "error": ""}
        try:
            budget = float(np.linalg.norm(whitened_log(C, model.covmeans_[target_index])))
            row["budget"] = budget
            functions = model_functions(model, C, target, budget)
            row.update(rows_module.trial_columns(
                C, target, budget, mdm_margin_gradient(model, C, target), functions,
                check_derivatives=position < rows_module.DERIVATIVE_CHECKS))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row["test_accuracy"] = accuracy
        row["test_trials"] = len(test_index)
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-rank-two-optimisation", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
