"""Job 18: smallest number of rank-one components of an MDM counterfactual.

Same MDM, splits and trials as job 1 (`mdm_directions`): one MDM per subject
and 80/20 split, every correctly classified test trial, budget = AIRM distance
to the opposite class centre. A counterfactual must reach the minimum margin
kappa (``minimum_margin``): d(current centre) - d(target centre) > kappa.

For each trial, `scripts.sweeps.minimal_rank_rows.trial_row` computes the
flip distances of the truncations to k = 1, ..., 22 components of the margin
gradient (``gradient``) and of an iterative full-rank counterfactual
(``magnitude`` and ``contribution`` orders), the smallest k that reaches kappa
within 1 and 3 budgets, and the checks of the reported counterfactuals. The
module docstring of `minimal_rank_rows` lists the columns.

Searches use the margin of `mdm_margin` (pyRiemann ``MDM.transform``) on
stacks of matrices. The independent check rebuilds each truncated
counterfactual without a matrix exponential and asks the pyRiemann MDM
(``MDM.predict`` and ``MDM.transform``). The model is the same as in the
search, so this check confirms the matrix and the threshold, not the model.

Other columns: ``initial_margin`` (negative), ``trial_index``,
``subject_trial_index``, ``initial_class``, ``target_class``, ``budget``,
``test_accuracy``.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common


def margin_functions(model, target):
    """Margin of a stack of matrices toward ``target``, and the margin gradient at one matrix."""
    from utilities.counterfactuals import _target_index, mdm_margin_gradient

    target_index = _target_index(model, target)

    def margins(matrices):
        distances = model.transform(np.asarray(matrices))
        return distances[:, 1 - target_index] - distances[:, target_index]

    def gradient(matrix):
        return mdm_margin_gradient(model, matrix, target)

    def independent_check(matrix):
        distances = model.transform(matrix[None])[0]
        return {"predicted_target": bool(model.predict(matrix[None])[0] == target),
                "independent_margin": float(distances[1 - target_index] - distances[target_index])}

    return margins, gradient, independent_check


def compute(data, minimum_margin: float, subject: int, split_seed: int) -> list[dict]:
    from pyriemann.classification import MDM

    from utilities.counterfactuals import mdm_margin_gradient, whitened_log
    from utilities.preprocessing import split_stratified
    from scripts.sweeps.minimal_rank_rows import trial_row

    covariances, labels = common.subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    predictions = model.predict(X_test)
    accuracy = float(np.mean(predictions == y_test))

    rows = []
    for index in np.flatnonzero(predictions == y_test):
        C = X_test[index]
        target = model.classes_[model.classes_ != predictions[index]][0]
        row = {"trial_index": int(index), "subject_trial_index": int(test_index[index]),
               "initial_class": predictions[index], "target_class": target, "status": "ok", "error": ""}
        try:
            margins, gradient_function, independent_check = margin_functions(model, target)
            budget = float(np.linalg.norm(whitened_log(C, model.covmeans_[list(model.classes_).index(target)])))
            row.update(budget=budget, initial_margin=float(margins(C[None])[0]))
            row.update(trial_row(
                C, target, budget, mdm_margin_gradient(model, C, target), margin_function=margins,
                gradient_function=gradient_function, independent_check=independent_check,
                minimum_margin=minimum_margin, grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(test_accuracy=accuracy, test_trials=len(test_index))
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-minimal-rank", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
