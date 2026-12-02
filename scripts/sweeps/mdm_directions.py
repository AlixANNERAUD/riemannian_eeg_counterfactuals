"""Job 1: MDM rank-one direction comparison for one subject and one 80/20 split.

Protocol of notebook 05, section 4: `compare_rank_one_directions` on all the
correctly classified test trials, same budget for all directions (the AIRM
distance to the opposite class centre), 20 random rank-one directions with
seed 0. One row per trial, failures included.

Added columns:

- ``initial_margin``: `mdm_margin` toward the target class at the start. It is
  negative for a correctly classified trial (distance to the current centre
  minus distance to the target centre).
- ``margin_floor`` = ``|initial_margin| / 2``. Each AIRM distance to a centre
  changes by at most the distance moved (triangle inequality), so no
  counterfactual of any rank is closer to the trial than this floor.
- ``gradient_norm``: Frobenius norm of `mdm_margin_gradient`, the slope of
  the margin along the gradient at the start (at most 2).
- ``gradient_rank1_slope``: absolute value of the strongest eigenvalue of the
  gradient, the slope of the margin along the gradient rank-one axis.
  ``|initial_margin| / slope`` is the first-order estimate of the flip
  distance on each ray.
- ``subject_trial_index``: position of the trial among the 288 trials of the
  subject, to join with other tables.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common


def compute(data, subject: int, split_seed: int) -> list[dict]:
    from pyriemann.classification import MDM

    from utilities.counterfactuals import compare_rank_one_directions, mdm_margin, mdm_margin_gradient
    from utilities.preprocessing import split_stratified

    covariances, labels = common.subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    accuracy = float(np.mean(model.predict(X_test) == y_test))

    rows = compare_rank_one_directions(
        model, X_test, y_test, n_random=common.RANDOM_DIRECTIONS, seed=common.RANDOM_DIRECTION_SEED,
        grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE,
    )
    for row in rows:
        margin = mdm_margin(model, X_test[row["trial_index"]], row["target_class"])
        # `mdm_margin` is negative for a correctly classified trial. A margin of exactly 0 is a
        # tie between the two centres: the protocol has no counterfactual to search for it.
        if not margin < 0:
            raise RuntimeError(
                f"trial {row['trial_index']}: margin {margin} is not negative (tie or wrong class)")
        row["initial_margin"] = margin
        row["margin_floor"] = abs(margin) / 2
        gradient = mdm_margin_gradient(model, X_test[row["trial_index"]], row["target_class"])
        row["gradient_norm"] = float(np.linalg.norm(gradient, "fro"))
        row["gradient_rank1_slope"] = float(np.max(np.abs(np.linalg.eigvalsh(gradient))))
        row["subject_trial_index"] = int(test_index[row["trial_index"]])
        row["test_accuracy"] = accuracy
        row["test_trials"] = len(test_index)
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-directions", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
