"""Job 15: limit and supremum of the MDM margin along rank-one rays.

Same MDM, splits, trials and budget as job 1 (`mdm_directions`) and job 8
(`mdm_minimum_margin`): one MDM per subject and 80/20 split, every correctly
classified test trial, budget = AIRM distance to the opposite class centre.
The derivation of the limit is in `utilities/rank_one_margin_limit.py`.

Two axes of each trial, with their sign:

- ``gradient``: the strongest axis of the MDM margin gradient (job 8);
- ``optimised``: the axis of job 8 for kappa = 0 (`optimize_rank_one_direction`
  from the gradient axis, 1x budget, settings of notebook 08).
  ``optimised_flip_distance`` repeats the distance of job 8.

For each axis (prefix ``<axis>_``):

- ``limit``: closed-form limit of the margin when r -> infinity;
- ``limit_correction``: c such that margin(r) is about limit + c / r for a large r;
- ``margin_at_<r>``: margin at r = 20, 50, 100 and 1000, with the stable
  formula of `RankOneMarginProblem`; ``margin_at_20_pyriemann``: the same
  margin from the matrix C(20) and `MDM.transform` (independent check, NaN if
  the matrix is not accepted as SPD);
- ``supremum``, ``supremum_distance`` (``inf`` when the supremum is the limit
  and is not reached), ``finite_maximum``: supremum of the margin over r >= 0;
- ``crossing_<kappa>``: first r where the margin is above kappa, with any
  budget (``inf`` when the supremum is at most kappa), for kappa 0, 0.1, 0.25
  and 0.5.

Best rank-one axes (prefix ``ascent_<start>_``): Riemannian gradient ascent of
the supremum on the unit sphere (`maximise_supremum`, at most 100 accepted
steps, sign fixed) from three starts: the gradient axis (``gradient``), and the
axes of the largest closed-form limit for each sign (``positive``,
``negative``). ``best_supremum`` is the largest supremum found for the trial
(gradient axis, optimised axis, the three ascents): a lower bound of the
largest margin that a rank-one ray reaches. ``best_limit_positive`` and
``best_limit_negative`` are the largest limits over all axes for each sign
(closed form, the same for all trials with the same target class).
``centre_distance`` (AIRM) and ``centre_thompson_distance`` are the distances
between the two class centres. The AIRM distance bounds the margin of every
matrix, of any rank.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.mdm_minimum_margin import INITIAL_STEP, INNER_TOLERANCE, MAX_ITERATIONS, MAX_STEP

AXES = ("gradient", "optimised")
LARGE_DISTANCES = (20, 50, 100, 1000)
MINIMUM_MARGINS = (0.0, 0.1, 0.25, 0.5)
ASCENT_STARTS = ("gradient", "positive", "negative")
ASCENT_ITERATIONS = 100


def margin_label(value: float) -> str:
    """Column label of a minimum margin: 0, 0.1, 0.25 and 0.5 give ``0``, ``0.1``, ``0.25``, ``0.5``."""
    return f"{value:g}"


def pyriemann_margin(model, C, u, sign, distance, target) -> float:
    """Margin of C(distance) with `MDM.transform`; NaN if the matrix is not accepted as SPD."""
    from utilities.counterfactuals import mdm_margin
    from utilities.rank_one_optimization import rank_one_counterfactual

    try:
        return mdm_margin(model, rank_one_counterfactual(C, u, sign, distance), target)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.nan


def axis_columns(problem, model, C, u, sign, target, scale) -> dict:
    """Limit, margins at large distances, supremum and crossings of one axis."""
    columns = {"limit": problem.limit(u, sign), "limit_correction": problem.limit_correction(u, sign)}
    margins = problem.margins(u, sign, LARGE_DISTANCES)
    for distance, margin in zip(LARGE_DISTANCES, margins):
        columns[f"margin_at_{distance}"] = float(margin)
    columns["margin_at_20_pyriemann"] = pyriemann_margin(model, C, u, sign, 20.0, target)
    found = problem.supremum(u, sign, scale)
    columns.update(supremum=found["supremum"], supremum_distance=found["distance"],
                   finite_maximum=found["finite_maximum"],
                   finite_maximum_distance=found["finite_maximum_distance"])
    for kappa in MINIMUM_MARGINS:
        columns[f"crossing_{margin_label(kappa)}"] = problem.first_crossing(u, sign, kappa, scale)
    return columns


def compute(data, subject: int, split_seed: int) -> list[dict]:
    from pyriemann.classification import MDM

    from utilities.counterfactuals import _correctly_classified_trials, mdm_margin, whitened_log
    from utilities.preprocessing import split_stratified
    from utilities.rank_one_margin_limit import RankOneMarginProblem, centre_statistics, maximise_supremum
    from utilities.rank_one_optimization import gradient_axis, optimize_rank_one_direction, prepare_rank_one_problem

    covariances, labels = common.subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    accuracy = float(np.mean(model.predict(X_test) == y_test))

    rows = []
    for index, C, initial, target in _correctly_classified_trials(model, X_test, y_test):
        target_index = list(model.classes_).index(target)
        current, target_centre = model.covmeans_[1 - target_index], model.covmeans_[target_index]
        row = {"trial_index": index, "subject_trial_index": int(test_index[index]),
               "initial_class": initial, "target_class": target,
               "initial_margin": mdm_margin(model, C, target),
               **centre_statistics(current, target_centre),
               "status": "ok", "error": ""}
        try:
            budget = float(np.linalg.norm(whitened_log(C, target_centre)))
            u, sign = gradient_axis(model, C, target)
            sign = int(sign)
            optimised = optimize_rank_one_direction(
                model, C, target, budget, initial_u=u, initial_sign=sign, max_iterations=MAX_ITERATIONS,
                initial_step=INITIAL_STEP, max_step=MAX_STEP, grid_size=common.GRID_SIZE,
                tolerance=INNER_TOLERANCE, minimum_margin=0.0,
            )
            row.update(budget=budget, sign=sign, gradient_flip_distance=optimised["initial_distance"],
                       optimised_flip_distance=optimised["distance"],
                       optimised_iterations=optimised["iterations"],
                       optimised_cosine=float(abs(optimised["u"] @ u)))
            problem = RankOneMarginProblem(C, current, target_centre)
            mdm_problem = prepare_rank_one_problem(model, C, target)
            axes = {"gradient": u, "optimised": optimised["u"]}
            for axis in AXES:
                columns = axis_columns(problem, model, C, axes[axis], sign, target, budget)
                row.update({f"{axis}_{name}": value for name, value in columns.items()})

            starts = {"gradient": (u, sign)}
            for name, start_sign in (("positive", 1), ("negative", -1)):
                value, axis_vector = problem.best_limit(start_sign)
                starts[name] = (axis_vector, start_sign)
                row[f"best_limit_axis_check_{name}"] = problem.limit(axis_vector, start_sign) - value
            candidates = {"gradient_axis": row["gradient_supremum"], "optimised_axis": row["optimised_supremum"]}
            for name in ASCENT_STARTS:
                start_u, start_sign = starts[name]
                result = maximise_supremum(problem, mdm_problem, start_u, start_sign, budget,
                                           max_iterations=ASCENT_ITERATIONS)
                row.update({
                    f"ascent_{name}_sign": start_sign,
                    f"ascent_{name}_initial_supremum": result["initial_supremum"],
                    f"ascent_{name}_supremum": result["supremum"],
                    f"ascent_{name}_distance": result["distance"],
                    f"ascent_{name}_limit": result["limit"],
                    f"ascent_{name}_iterations": result["iterations"],
                    f"ascent_{name}_stop_reason": result["stop_reason"],
                })
                candidates[f"ascent_{name}"] = result["supremum"]
            source = max(candidates, key=candidates.get)
            row.update(best_supremum=candidates[source], best_supremum_source=source)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row["test_accuracy"] = accuracy
        row["test_trials"] = len(test_index)
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-margin-limit", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
