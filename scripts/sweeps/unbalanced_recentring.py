"""Job 9: leave one subject out with recentring, on test sets with unbalanced classes.

Same models, seeds and settings as job 5 (`leave_one_subject_out_recentred`).
Job 5 tests every model on sets with 50 % of each class. The unsupervised
recentring of job 5 whitens the test subject by the Riemannian mean of the
test trials. With unbalanced classes, this mean moves toward the larger class.
This job measures the effect of this shift.

One task trains two pairs of models (SPDNet and MDM) for one left-out subject
and one network seed, as job 5: ``raw`` (no recentring) and ``recentred``
(each training subject whitened by the mean of all its own trials). The
training sets do not depend on the test sets, so the same four models classify
every test set of the task.

Test sets. For each requested right-hand share in `SHARES` and each draw
``0`` to ``DRAWS - 1``, two random subsets of the left-out subject, drawn
without replacement with the generator ``default_rng([test_subject, share
index, draw])`` (the same subsets for every network seed):

- ``all_sessions``: `ALL_SESSIONS_SIZE` trials from both sessions (for example
  16 right-hand and 144 left-hand trials for the share 0.1);
- ``second_session``: `SECOND_SESSION_SIZE` trials from the second session
  only (``1test``), for example 8 right-hand and 72 left-hand trials.

The sizes are the largest that the 72 trials per class and per session allow
for the share 0.9, so every share has the same number of test trials.

Variants (column ``variant``), one row per variant, share and draw:

- ``raw_all_sessions`` and ``raw_second_session``: the raw models;
- ``unsupervised_all_sessions`` and ``unsupervised_second_session``: the
  recentred models, the test subset whitened by its own Riemannian mean (no
  label is used, but the mean depends on the class shares of the subset);
- ``calibration_second_session``: the recentred models, the second-session
  subset whitened by the mean of the complete first session (144 trials,
  50 % of each class).

Three more rows use the complete test sets of job 5 (``requested_share`` is
empty and ``draw`` is -1), to check the reproduction of job 5:
``raw_all_trials`` (288 trials), ``unsupervised_all_trials`` (288 trials,
own mean) and ``calibration_full_second_session`` (144 trials, first-session
mean).

``recentring_mean_distance`` is the AIRM distance between the mean that
whitens the test set and the mean of all 288 trials of the subject (empty for
the raw variants).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.leave_one_subject_out_recentred import (
    prediction_metrics,
    recentre_by_group,
    riemannian_mean,
    whiten,
)
from scripts.sweeps.spdnet_cross_validation import train_and_predict

SHARES = (0.1, 0.25, 0.5, 0.75, 0.9)
DRAWS = 10
ALL_SESSIONS_SIZE = 160
SECOND_SESSION_SIZE = 80
RIGHT_HAND = "right_hand"


def draw_unbalanced(labels, candidates, size: int, share: float, rng) -> np.ndarray:
    """Indices of a random subset of ``candidates`` with ``round(size * share)`` right-hand trials.

    The subset has exactly ``size`` trials, drawn without replacement in each
    class. The indices are sorted.
    """
    labels = np.asarray(labels)
    candidates = np.asarray(candidates)
    right = candidates[labels[candidates] == RIGHT_HAND]
    left = candidates[labels[candidates] != RIGHT_HAND]
    right_count = int(round(size * share))
    left_count = size - right_count
    if right_count > len(right) or left_count > len(left):
        raise ValueError(f"cannot draw {right_count} right-hand and {left_count} other trials "
                         f"from {len(right)} and {len(left)}")
    chosen = np.concatenate([rng.choice(right, right_count, replace=False),
                             rng.choice(left, left_count, replace=False)])
    return np.sort(chosen)


def airm_distance(first, second) -> float:
    from pyriemann.geometry.distance import distance_riemann

    return float(distance_riemann(first, second))


def test_sets(X_test, y_test, first_session, test_subject: int) -> list[dict]:
    """Every evaluation of one task: variant, share, draw, model and test matrices.

    ``model`` is ``raw`` or ``recentred``. ``matrices`` are the inputs of the
    model (whitened for the recentred model), ``labels`` the true classes.
    """
    second_session = ~first_session
    all_indices = np.arange(len(X_test))
    second_indices = np.flatnonzero(second_session)
    subject_mean = riemannian_mean(X_test)
    calibration_mean = riemannian_mean(X_test[first_session])

    def evaluation(variant, share, draw, model, indices, mean=None):
        indices = np.asarray(indices)
        matrices = X_test[indices] if mean is None else whiten(X_test[indices], mean)
        return {"variant": variant, "requested_share": share, "draw": draw, "model": model,
                "matrices": matrices, "labels": y_test[indices], "mean_trials": None,
                "recentring_mean_distance": np.nan if mean is None else airm_distance(mean, subject_mean)}

    evaluations = [
        evaluation("raw_all_trials", np.nan, -1, "raw", all_indices),
        evaluation("unsupervised_all_trials", np.nan, -1, "recentred", all_indices, subject_mean),
        evaluation("calibration_full_second_session", np.nan, -1, "recentred", second_indices, calibration_mean),
    ]
    evaluations[1]["mean_trials"] = len(all_indices)
    evaluations[2]["mean_trials"] = int(first_session.sum())
    for share_index, share in enumerate(SHARES):
        for draw in range(DRAWS):
            rng = np.random.default_rng([test_subject, share_index, draw])
            both = draw_unbalanced(y_test, all_indices, ALL_SESSIONS_SIZE, share, rng)
            second = draw_unbalanced(y_test, second_indices, SECOND_SESSION_SIZE, share, rng)
            both_mean = riemannian_mean(X_test[both])
            second_mean = riemannian_mean(X_test[second])
            rows = [
                evaluation("raw_all_sessions", share, draw, "raw", both),
                evaluation("unsupervised_all_sessions", share, draw, "recentred", both, both_mean),
                evaluation("raw_second_session", share, draw, "raw", second),
                evaluation("unsupervised_second_session", share, draw, "recentred", second, second_mean),
                evaluation("calibration_second_session", share, draw, "recentred", second, calibration_mean),
            ]
            rows[1]["mean_trials"] = len(both)
            rows[3]["mean_trials"] = len(second)
            rows[4]["mean_trials"] = int(first_session.sum())
            evaluations.extend(rows)
    return evaluations


def predict_all(evaluations, model: str, X_train, y_train, network_seed: int) -> tuple[list, list, list, float]:
    """Train the SPDNet and the MDM of ``model`` once, then predict every test set of this model.

    Returns the SPDNet predictions and the MDM predictions (one array per
    evaluation of ``model``), the losses and the training time.
    """
    from utilities.classification.mdm import evaluate_mdm

    selected = [evaluation for evaluation in evaluations if evaluation["model"] == model]
    stacked = np.concatenate([evaluation["matrices"] for evaluation in selected])
    spdnet, losses, seconds = train_and_predict(X_train, y_train, stacked, network_seed)
    _, mdm, _ = evaluate_mdm(X_train, y_train, stacked)
    bounds = np.cumsum([0] + [len(evaluation["matrices"]) for evaluation in selected])
    spdnet_parts = [spdnet[start:end] for start, end in zip(bounds[:-1], bounds[1:])]
    mdm_parts = [mdm[start:end] for start, end in zip(bounds[:-1], bounds[1:])]
    return spdnet_parts, mdm_parts, losses, seconds


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    sessions = data["sessions"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    train_mask = subjects != test_subject
    X_train, y_train = covariances[train_mask], labels[train_mask]
    X_test, y_test = covariances[~train_mask], labels[~train_mask]
    test_sessions = sessions[~train_mask]
    session_names = np.unique(test_sessions)
    if len(session_names) != 2:
        raise ValueError(f"subject {test_subject}: expected 2 sessions, found {list(session_names)}")
    first_session = test_sessions == session_names[0]

    evaluations = test_sets(X_test, y_test, first_session, test_subject)
    training = {
        "raw": X_train,
        "recentred": recentre_by_group(X_train, subjects[train_mask]),
    }
    rows = []
    for model, X_model in training.items():
        spdnet_parts, mdm_parts, losses, seconds = predict_all(evaluations, model, X_model, y_train, network_seed)
        selected = [evaluation for evaluation in evaluations if evaluation["model"] == model]
        for evaluation, spdnet, mdm in zip(selected, spdnet_parts, mdm_parts):
            truth = evaluation["labels"]
            rows.append({
                "variant": evaluation["variant"],
                "model_training": model,
                "requested_share": evaluation["requested_share"],
                "draw": evaluation["draw"],
                "test_trials": len(truth),
                "test_right_hand_share": float(np.mean(truth == RIGHT_HAND)),
                "mean_trials": evaluation["mean_trials"],
                "recentring_mean_distance": evaluation["recentring_mean_distance"],
                **prediction_metrics("spdnet", truth, spdnet),
                **prediction_metrics("mdm", truth, mdm),
                "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
            })
    order = {evaluation["variant"]: position for position, evaluation in enumerate(evaluations[:8])}
    rows.sort(key=lambda row: (np.nan_to_num(row["requested_share"], nan=-1), row["draw"],
                               order.get(row["variant"], 0)))
    return rows


def main(arguments=None) -> None:
    common.run_task("unbalanced-recentring", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
