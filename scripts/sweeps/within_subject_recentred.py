"""Job 14: within-subject models with the same alignment as the cross-subject models.

Control of job 10 (`procrustes_alignment`). In job 10, the cross-subject
variant ``rotated_unsupervised`` aligns the second session of the left-out
subject with its own unlabelled mean and dispersion. The baseline
``within_subject`` (trained on the first session, tested on the second
session) gets no alignment. The comparison of the two is confounded by this
alignment. This job gives the within-subject models the same alignment.

Same left-out subjects, network seeds, settings and sessions as job 10. One
task trains three pairs of models (SPDNet and MDM) on the 144 trials of the
first session (``0train``) of the left-out subject. They classify the second
session (``1test``, 144 trials). Variants (one row each):

- ``within_subject``: no alignment. Same models as job 10 (the rows are equal
  to job 10 when the training is reproducible);
- ``within_subject_recentred``: the first session is whitened by its own
  Riemannian mean, and the second session by its own Riemannian mean (no
  label);
- ``within_subject_stretched``: the first session is whitened and stretched
  with its own mean and dispersion, and the second session with its own mean
  and dispersion (no label).

No label of the second session is used to align it.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.leave_one_subject_out_recentred import prediction_metrics, riemannian_mean, whiten
from scripts.sweeps.procrustes_alignment import align_domain, stretch_power
from scripts.sweeps.spdnet_cross_validation import train_and_predict

VARIANTS = ("within_subject", "within_subject_recentred", "within_subject_stretched")


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    from pyriemann.geometry.distance import distance_riemann

    from utilities.classification.mdm import evaluate_mdm

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    sessions = data["sessions"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    test_mask = subjects == test_subject
    X_test, y_test = covariances[test_mask], labels[test_mask]
    test_sessions = sessions[test_mask]
    session_names = np.unique(test_sessions)
    if len(session_names) != 2:
        raise ValueError(f"subject {test_subject}: expected 2 sessions, found {list(session_names)}")
    first = test_sessions == session_names[0]
    X_first, y_first = X_test[first], y_test[first]
    X_second, y_second = X_test[~first], y_test[~first]

    first_mean, second_mean = riemannian_mean(X_first), riemannian_mean(X_second)
    first_power = stretch_power(whiten(X_first, first_mean))
    second_power = stretch_power(whiten(X_second, second_mean))
    # (training set, test set) of each variant. Each session uses its own statistics.
    sets = {
        "within_subject": (X_first, X_second),
        "within_subject_recentred": (whiten(X_first, first_mean), whiten(X_second, second_mean)),
        "within_subject_stretched": (align_domain(X_first, first_mean, first_power),
                                     align_domain(X_second, second_mean, second_power)),
    }
    common_columns = {
        "first_session": str(session_names[0]),
        "second_session": str(session_names[1]),
        "target_first_dispersion": float(1.0 / first_power**2),
        "target_second_dispersion": float(1.0 / second_power**2),
        "session_mean_distance": float(distance_riemann(first_mean, second_mean)),
        "train_trials": len(X_first),
        "test_trials": len(X_second),
        "test_right_hand_share": float(np.mean(y_second == "right_hand")),
    }
    rows = []
    for variant, (X_train, X_second_aligned) in sets.items():
        spdnet, losses, seconds = train_and_predict(X_train, y_first, X_second_aligned, network_seed)
        _, mdm, _ = evaluate_mdm(X_train, y_first, X_second_aligned)
        rows.append({
            "variant": variant,
            **common_columns,
            **prediction_metrics("spdnet", y_second, spdnet),
            **prediction_metrics("mdm", y_second, mdm),
            "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
        })
    return rows


def main(arguments=None) -> None:
    common.run_task("within-subject-recentred", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
