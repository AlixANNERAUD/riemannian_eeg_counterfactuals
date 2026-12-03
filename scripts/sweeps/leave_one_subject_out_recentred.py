"""Job 5: leave one subject out with Riemannian recentring of each subject.

Same models and settings as job 4 (`leave_one_subject_out`). Hypothesis: on an
unseen subject the models predict one class only because the covariances of
each subject are shifted. Recentring (Zanini et al., 2018) removes this shift:
each set of trials is whitened by its own Riemannian mean M, C -> M^-1/2 C M^-1/2,
so that its mean becomes the identity. No label is used to compute a mean.

One task trains three pairs of models (SPDNet and MDM) for one left-out
subject and one network seed:

- ``raw``: the models of job 4, without recentring. They are tested on all
  the trials of the left-out subject (same values as job 4) and on its second
  session only (baseline of the ``calibration`` variant).
- ``recentred``: each training subject is whitened by the mean of all its own
  trials. The same models are tested in two ways:

  - ``unsupervised``: the left-out subject is whitened by the mean of all its
    288 trials, then all its trials are classified;
  - ``calibration``: the left-out subject is whitened by the mean of its first
    session (144 trials), then only its second session is classified.

One row per evaluation (``variant``): ``raw_all``, ``raw_second_session``,
``recentred_unsupervised`` (all trials) and ``recentred_calibration`` (second
session).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_cross_validation import train_and_predict


def riemannian_mean(matrices) -> np.ndarray:
    """Riemannian (AIRM) mean of a set of covariances, without labels."""
    from pyriemann.geometry.mean import mean_riemann

    return mean_riemann(np.asarray(matrices, dtype=float))


def whiten(matrices, mean) -> np.ndarray:
    """Recentre ``matrices`` on the identity: M^-1/2 C M^-1/2 for each C."""
    from pyriemann.geometry.base import invsqrtm

    root = invsqrtm(mean)
    whitened = root @ np.asarray(matrices, dtype=float) @ root
    return (whitened + np.swapaxes(whitened, -1, -2)) / 2


def recentre_by_group(matrices, groups) -> np.ndarray:
    """Whiten each group of trials (for example each subject) by its own Riemannian mean."""
    matrices = np.asarray(matrices, dtype=float)
    recentred = np.empty_like(matrices)
    for group in np.unique(groups):
        mask = groups == group
        recentred[mask] = whiten(matrices[mask], riemannian_mean(matrices[mask]))
    return recentred


def prediction_metrics(name: str, labels, predictions) -> dict:
    """Accuracy, balanced accuracy and right-hand share of one model."""
    from utilities.classification.metrics import classification_metrics

    metrics = classification_metrics(labels, predictions)
    return {
        f"{name}_accuracy": metrics["accuracy"],
        f"{name}_balanced_accuracy": metrics["balanced_accuracy"],
        f"{name}_right_hand_share": float(np.mean(np.asarray(predictions) == "right_hand")),
    }


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    from utilities.classification.mdm import evaluate_mdm

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    sessions = data["sessions"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    train_mask = subjects != test_subject
    test_mask = ~train_mask
    X_train, y_train = covariances[train_mask], labels[train_mask]
    X_test, y_test = covariances[test_mask], labels[test_mask]
    test_sessions = sessions[test_mask]
    session_names = np.unique(test_sessions)
    if len(session_names) != 2:
        raise ValueError(f"subject {test_subject}: expected 2 sessions, found {list(session_names)}")
    first_session = test_sessions == session_names[0]
    second_session = ~first_session

    # Without recentring (job 4), tested on all trials and on the second session.
    raw_test = np.concatenate([X_test, X_test[second_session]])
    raw_spdnet, raw_losses, raw_seconds = train_and_predict(X_train, y_train, raw_test, network_seed)
    _, raw_mdm, _ = evaluate_mdm(X_train, y_train, raw_test)

    # With recentring: one network for both test variants.
    recentred_train = recentre_by_group(X_train, subjects[train_mask])
    unsupervised_test = whiten(X_test, riemannian_mean(X_test))
    calibration_test = whiten(X_test[second_session], riemannian_mean(X_test[first_session]))
    recentred_test = np.concatenate([unsupervised_test, calibration_test])
    recentred_spdnet, recentred_losses, recentred_seconds = train_and_predict(
        recentred_train, y_train, recentred_test, network_seed)
    _, recentred_mdm, _ = evaluate_mdm(recentred_train, y_train, recentred_test)

    n_test = len(X_test)
    evaluations = {
        "raw_all": (raw_spdnet[:n_test], raw_mdm[:n_test], y_test, raw_losses, raw_seconds),
        "raw_second_session": (raw_spdnet[n_test:], raw_mdm[n_test:], y_test[second_session],
                               raw_losses, raw_seconds),
        "recentred_unsupervised": (recentred_spdnet[:n_test], recentred_mdm[:n_test], y_test,
                                   recentred_losses, recentred_seconds),
        "recentred_calibration": (recentred_spdnet[n_test:], recentred_mdm[n_test:], y_test[second_session],
                                  recentred_losses, recentred_seconds),
    }
    common_columns = {
        "train_subjects": " ".join(str(subject) for subject in np.unique(subjects[train_mask])),
        "train_trials": int(train_mask.sum()),
        "first_session": str(session_names[0]),
        "second_session": str(session_names[1]),
    }
    rows = []
    for variant, (spdnet_predictions, mdm_predictions, truth, losses, seconds) in evaluations.items():
        rows.append({
            "variant": variant,
            "recentred": variant.startswith("recentred"),
            **common_columns,
            "test_trials": len(truth),
            "test_right_hand_share": float(np.mean(truth == "right_hand")),
            **prediction_metrics("spdnet", truth, spdnet_predictions),
            **prediction_metrics("mdm", truth, mdm_predictions),
            "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
        })
    return rows


def main(arguments=None) -> None:
    common.run_task("leave-one-subject-out-recentred", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
