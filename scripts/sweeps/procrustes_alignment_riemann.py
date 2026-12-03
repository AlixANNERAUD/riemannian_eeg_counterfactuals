"""Job 16: Riemannian Procrustes rotation with the AIRM distance between class means.

Job 10 (`procrustes_alignment`) rotates the sources with
`pyriemann.transfer.TLRotate` and its default ``metric="euclid"``. This job
repeats the two rotated variants with ``metric="riemann"``. Everything else
is the same as job 10: left-out subjects, network seeds, sources (8 subjects,
recentred and stretched by their own statistics), calibration set (first
session of the left-out subject, aligned by its own statistics), test set
(second session, 144 trials), networks and settings.

What ``metric`` changes in pyRiemann 0.12 (`pyriemann/optimization/grassmann.py`):
the class means of each domain are Riemannian means for both metrics. For
each source, TLRotate minimises over the orthogonal matrices Q the loss
sum_k w_k delta(M_target_k, Q M_source_k Qᵀ), with delta the Frobenius
distance (``"euclid"``) or the AIRM distance (``"riemann"``). The loss of
the line search is the sum of the distances (not squared), while the
gradient is the gradient of the sum of the squared distances. The start
point is the best of the per-class closed-form solutions of Bhatia and
Congedo, chosen with the loss of the selected metric, so it can differ
between the metrics. The descent runs twice, from a
start with determinant +1 and from a start with determinant -1. The result
with the smaller loss is kept.

Variants (one row each):

- ``rotated_riemann_calibration``: second session whitened and stretched
  with the statistics of the first session (as ``rotated_calibration``);
- ``rotated_riemann_unsupervised``: second session whitened and stretched
  with its own statistics (as ``rotated_unsupervised``).

Rotation columns, for ``<metric>`` = ``euclid`` (computed again, without
training) and ``riemann``: ``rotation_<metric>_distance_mean`` (mean of
||R - I||_F over the 8 sources), ``rotation_<metric>_determinant_min`` and
``_max``, ``rotation_<metric>_orthogonality_error``,
``rotation_<metric>_airm_loss`` and ``_frobenius_loss`` (mean over the
sources of the sum over the classes of the squared distance between the
target class mean and the rotated source class mean) and
``rotation_<metric>_warnings`` (number of "Convergence not reached"
warnings) and ``rotation_<metric>_imaginary_max`` (largest imaginary part of
the rotation matrices returned by TLRotate; the real part is used). ``rotation_difference_mean`` is the mean of
||R_riemann - R_euclid||_F over the sources.
"""

from __future__ import annotations

import warnings

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.leave_one_subject_out_recentred import prediction_metrics, riemannian_mean, whiten
from scripts.sweeps.procrustes_alignment import align_domain, align_sources, rotate_sources, stretch_power
from scripts.sweeps.spdnet_cross_validation import train_and_predict

METRICS = ("euclid", "riemann")
# With metric="riemann", the gradient of TLRotate uses `np.linalg.eig` of a
# non-symmetric matrix, which can give imaginary parts of rounding size (about
# 4e-7 on synthetic data, with a real part orthogonal to 3e-13). The real part
# is kept below this tolerance; the largest imaginary part is stored.
IMAGINARY_TOLERANCE = 1e-5
VARIANTS = ("rotated_riemann_calibration", "rotated_riemann_unsupervised")


def class_means(matrices, labels) -> dict:
    return {label: riemannian_mean(matrices[labels == label]) for label in np.unique(labels)}


def rotation_losses(sources, source_labels, source_groups, target, target_labels, rotations) -> dict:
    """Mean over the sources of the sum over the classes of the squared AIRM and Frobenius distances."""
    from pyriemann.geometry.distance import distance_riemann

    target_means = class_means(target, target_labels)
    airm, frobenius = [], []
    for group, R in rotations.items():
        mask = source_groups == group
        means = class_means(sources[mask], source_labels[mask])
        airm.append(sum(distance_riemann(target_means[label], R @ means[label] @ R.T) ** 2 for label in means))
        frobenius.append(sum(np.linalg.norm(target_means[label] - R @ means[label] @ R.T) ** 2 for label in means))
    return {"airm_loss": float(np.mean(airm)), "frobenius_loss": float(np.mean(frobenius))}


def rotation_columns(metric: str, rotations: dict, losses: dict, warning_count: int) -> dict:
    determinants = [float(np.linalg.det(R)) for R in rotations.values()]
    identity = np.eye(len(next(iter(rotations.values()))))
    return {
        f"rotation_{metric}_distance_mean": float(np.mean([np.linalg.norm(R - identity) for R in rotations.values()])),
        f"rotation_{metric}_determinant_min": min(determinants),
        f"rotation_{metric}_determinant_max": max(determinants),
        f"rotation_{metric}_orthogonality_error": float(max(np.abs(R @ R.T - identity).max()
                                                            for R in rotations.values())),
        f"rotation_{metric}_airm_loss": losses["airm_loss"],
        f"rotation_{metric}_frobenius_loss": losses["frobenius_loss"],
        f"rotation_{metric}_warnings": warning_count,
    }


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    from utilities.classification.mdm import evaluate_mdm

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    sessions = data["sessions"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    train_mask = subjects != test_subject
    X_train, y_train, groups = covariances[train_mask], labels[train_mask], subjects[train_mask]
    X_test, y_test = covariances[~train_mask], labels[~train_mask]
    test_sessions = sessions[~train_mask]
    session_names = np.unique(test_sessions)
    if len(session_names) != 2:
        raise ValueError(f"subject {test_subject}: expected 2 sessions, found {list(session_names)}")
    first = test_sessions == session_names[0]
    X_first, y_first = X_test[first], y_test[first]
    X_second, y_second = X_test[~first], y_test[~first]

    first_mean, second_mean = riemannian_mean(X_first), riemannian_mean(X_second)
    first_power = stretch_power(whiten(X_first, first_mean))
    second_power = stretch_power(whiten(X_second, second_mean))
    stretched_calibration = align_domain(X_second, first_mean, first_power)
    stretched_unsupervised = align_domain(X_second, second_mean, second_power)
    _, stretched_sources, _ = align_sources(X_train, groups)
    aligned_first = align_domain(X_first, first_mean, first_power)

    rotated, rotations, columns = {}, {}, {}
    for metric in METRICS:
        imaginary = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rotated[metric], rotations[metric] = rotate_sources(
                stretched_sources, y_train, groups, aligned_first, y_first, metric=metric,
                imaginary_tolerance=IMAGINARY_TOLERANCE, imaginary_parts=imaginary)
        count = sum("Convergence not reached" in str(item.message) for item in caught)
        losses = rotation_losses(stretched_sources, y_train, groups, aligned_first, y_first, rotations[metric])
        columns.update(rotation_columns(metric, rotations[metric], losses, count))
        columns[f"rotation_{metric}_imaginary_max"] = max(imaginary.values())
    columns["rotation_difference_mean"] = float(np.mean(
        [np.linalg.norm(rotations["riemann"][group] - rotations["euclid"][group]) for group in rotations["euclid"]]))

    names = list(VARIANTS)
    stacked = np.concatenate([stretched_calibration, stretched_unsupervised])
    spdnet, losses, seconds = train_and_predict(rotated["riemann"], y_train, stacked, network_seed)
    _, mdm, _ = evaluate_mdm(rotated["riemann"], y_train, stacked)
    rows = []
    for position, name in enumerate(names):
        part = slice(position * len(X_second), (position + 1) * len(X_second))
        rows.append({
            "variant": name,
            "model_training": "rotated_riemann",
            "train_subjects": " ".join(str(subject) for subject in np.unique(groups)),
            "first_session": str(session_names[0]),
            "second_session": str(session_names[1]),
            **columns,
            "train_trials": len(X_train),
            "test_trials": len(X_second),
            "test_right_hand_share": float(np.mean(y_second == "right_hand")),
            **prediction_metrics("spdnet", y_second, spdnet[part]),
            **prediction_metrics("mdm", y_second, mdm[part]),
            "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
        })
    return rows


def main(arguments=None) -> None:
    common.run_task("procrustes-alignment-riemann", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
