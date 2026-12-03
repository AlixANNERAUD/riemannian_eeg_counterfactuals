"""Job 8: MDM rank-one counterfactuals with a minimum margin kappa.

Same MDM, splits, trials and budget as job 1 (`mdm_directions`): one MDM per
subject and 80/20 split, every correctly classified test trial, budget = AIRM
distance to the opposite class centre. A counterfactual must now reach the
margin ``minimum_margin`` (kappa) instead of 0: d(current centre) - d(target
centre) > kappa.

For each trial, two rank-one axes:

- ``gradient``: the strongest axis of the MDM margin gradient, with its sign
  (the ``gradient_rank1`` direction of notebook 05). Its distance is the
  first point of the ray where the margin is above kappa;
- ``optimised``: the axis that `optimize_rank_one_direction` finds from the
  gradient axis, with the settings of notebook 08 (at most 100 accepted steps,
  first step 0.1, largest step 0.5, flip distance to 1e-9).

A failure (no point above kappa inside the budget) counts as an infinite
distance. Each counterfactual is checked again with the pyRiemann MDM: SPD
matrix, predicted class = target, margin > kappa (``<axis>_verified``).

Probabilities at each counterfactual, to compare a probability threshold
with a distance threshold:

- ``<axis>_probability``: `MDM.predict_proba` of the target class. pyRiemann
  0.12 computes a softmax of the negative **squared** distances, so for two
  classes p = sigmoid(d_current^2 - d_target^2) = sigmoid(margin x (d_current + d_target)).
  The same margin gives different probabilities on different trials;
- ``<axis>_probability_linear``: softmax of the negative distances,
  p = sigmoid(margin). A margin threshold kappa is exactly the probability
  threshold sigmoid(kappa) for this definition.

Other columns: ``initial_margin`` (negative), ``initial_probability`` (with
`predict_proba`), ``margin_floor`` = (kappa - initial_margin) / 2 (no
counterfactual of any rank is closer), ``<axis>_margin``,
``<axis>_distance_current`` and ``<axis>_distance_target`` at the
counterfactual, and the optimisation summary (``optimised_iterations``,
``optimised_stop_reason``, ``optimised_cosine`` = ``|cos|`` between the
optimised axis and the gradient axis).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common

MAX_ITERATIONS = 100
INNER_TOLERANCE = 1e-9
INITIAL_STEP = 0.1
MAX_STEP = 0.5
AXES = ("gradient", "optimised")


def sigmoid(value: float) -> float:
    return float(1 / (1 + np.exp(-value)))


def counterfactual_columns(model, C, u, sign, distance, target, minimum_margin) -> dict:
    """Check of one rank-one counterfactual with the pyRiemann MDM, and its probabilities."""
    from utilities.counterfactuals import mdm_margin
    from utilities.covariances import is_positive_definite
    from utilities.rank_one_optimization import rank_one_counterfactual

    columns = {"verified": False, "margin": np.nan, "probability": np.nan, "probability_linear": np.nan,
               "distance_current": np.nan, "distance_target": np.nan}
    if not np.isfinite(distance):
        return columns
    matrix = rank_one_counterfactual(C, u, sign, distance)
    target_index = list(model.classes_).index(target)
    distances = model.transform(matrix[None])[0]
    margin = mdm_margin(model, matrix, target)
    columns.update(
        margin=margin,
        probability=float(model.predict_proba(matrix[None])[0, target_index]),
        probability_linear=sigmoid(margin),
        distance_current=float(distances[1 - target_index]),
        distance_target=float(distances[target_index]),
        verified=bool(is_positive_definite(matrix) and model.predict(matrix[None])[0] == target
                      and margin > minimum_margin),
    )
    return columns


def compute(data, subject: int, split_seed: int, minimum_margin: float, budget_multiplier: int = 1) -> list[dict]:
    """Rows of one task. ``budget_multiplier`` (job 11) multiplies the search budget.

    The search grid keeps the step of the 1x budget: ``64 x budget_multiplier + 1``
    points. The ``budget`` column stays the 1x budget (the distance to the
    opposite centre); ``search_budget`` is the budget of the searches.
    """
    from pyriemann.classification import MDM

    from utilities.counterfactuals import _correctly_classified_trials, mdm_margin, whitened_log
    from utilities.preprocessing import split_stratified
    from utilities.rank_one_optimization import gradient_axis, margin_floor, optimize_rank_one_direction

    covariances, labels = common.subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    accuracy = float(np.mean(model.predict(X_test) == y_test))

    if not isinstance(budget_multiplier, (int, np.integer)) or budget_multiplier < 1:
        raise ValueError("budget_multiplier must be a positive integer")
    grid_size = (common.GRID_SIZE - 1) * int(budget_multiplier) + 1
    rows = []
    for index, C, initial, target in _correctly_classified_trials(model, X_test, y_test):
        target_index = list(model.classes_).index(target)
        initial_margin = mdm_margin(model, C, target)
        row = {"trial_index": index, "subject_trial_index": int(test_index[index]),
               "initial_class": initial, "target_class": target,
               "initial_margin": initial_margin,
               "initial_probability": float(model.predict_proba(C[None])[0, target_index]),
               "margin_floor": margin_floor(model, C, target, minimum_margin=minimum_margin),
               "status": "ok", "error": ""}
        for axis in AXES:
            row[f"{axis}_distance"] = np.inf
            row[f"{axis}_verified"] = False
        try:
            budget = float(np.linalg.norm(whitened_log(C, model.covmeans_[target_index])))
            u, sign = gradient_axis(model, C, target)
            search_budget = budget * budget_multiplier
            result = optimize_rank_one_direction(
                model, C, target, search_budget, initial_u=u, initial_sign=sign, max_iterations=MAX_ITERATIONS,
                initial_step=INITIAL_STEP, max_step=MAX_STEP, grid_size=grid_size,
                tolerance=INNER_TOLERANCE, minimum_margin=minimum_margin,
            )
            row.update(budget=budget, search_budget=search_budget, grid_size=grid_size, sign=sign,
                       gradient_distance=result["initial_distance"],
                       optimised_distance=result["distance"], optimised_iterations=result["iterations"],
                       optimised_stop_reason=result["stop_reason"],
                       optimised_cosine=float(abs(result["u"] @ u)))
            for axis, axis_vector, distance in (("gradient", u, result["initial_distance"]),
                                                ("optimised", result["u"], result["distance"])):
                columns = counterfactual_columns(model, C, axis_vector, sign, distance, target, minimum_margin)
                row.update({f"{axis}_{name}": value for name, value in columns.items()})
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row["test_accuracy"] = accuracy
        row["test_trials"] = len(test_index)
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-minimum-margin", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
