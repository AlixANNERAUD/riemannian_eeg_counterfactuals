"""Job 10: leave one subject out with Riemannian Procrustes analysis.

Riemannian Procrustes analysis (RPA, Rodrigues et al., 2019) aligns each
subject (a "domain") on a target subject in three steps:

1. recentring: whiten the domain by its Riemannian mean M, C -> M^-1/2 C M^-1/2
   (job 5). The mean of the domain becomes the identity;
2. stretching: C -> C^p with p = sqrt(1 / dispersion), where the dispersion
   is the mean squared AIRM distance of the recentred trials to the identity.
   The dispersion becomes 1 and the mean stays the identity;
3. rotation: C -> R C Rᵀ for each source domain, with the orthogonal matrix R
   that brings the class means of the source domain close to the class means
   of the target domain. This step needs labelled trials of the target subject.

Same models, seeds and settings as job 5. The sources are the 8 training
subjects (all their trials, labels known). The target is the left-out subject:
its first session (``0train``, 144 trials) is the calibration set, the only
target trials with known labels. Every variant classifies the second session
(``1test``, 144 trials).

Steps 1 and 2 of the sources use all the trials of each source subject. The
rotation uses `pyriemann.transfer.TLRotate` (pyRiemann 0.12, manifold inputs,
default settings: ``metric="euclid"``, equal class weights), fitted on the
aligned sources and the aligned calibration set. The calibration set is never
a training trial of the classifiers, except in ``within_subject``.

Variants (one row each):

- ``raw_second_session``: no alignment (models of job 4);
- ``recentred_calibration``: sources recentred; second session whitened by the
  mean of the first session (the ``recentred_calibration`` variant of job 5);
- ``recentred_unsupervised``: same models; second session whitened by its own
  mean (no label);
- ``stretched_calibration``: sources recentred and stretched; second session
  whitened by the first-session mean, then stretched with the power of the
  first session (dispersion of the whitened first session);
- ``stretched_unsupervised``: same models; second session whitened by its own
  mean and stretched with its own dispersion;
- ``rotated_calibration``: sources recentred, stretched and rotated to the
  class means of the aligned first session; second session as in
  ``stretched_calibration``;
- ``rotated_unsupervised``: same models; second session as in
  ``stretched_unsupervised``. The rotation was fitted on the first session
  aligned with its own statistics, so this variant assumes that the class
  structure of the two sessions agrees after alignment;
- ``within_subject``: models trained on the 144 raw trials of the first
  session only (no other subject).

One task trains 5 SPDNets and 5 MDMs: raw, recentred, stretched, rotated
and within-subject.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.leave_one_subject_out_recentred import prediction_metrics, riemannian_mean, whiten
from scripts.sweeps.spdnet_cross_validation import train_and_predict

TARGET_DOMAIN = "target"
VARIANTS = ("raw_second_session", "recentred_calibration", "recentred_unsupervised",
            "stretched_calibration", "stretched_unsupervised", "rotated_calibration",
            "rotated_unsupervised", "within_subject")


def dispersion(matrices) -> float:
    """Mean squared AIRM distance of recentred matrices to the identity: mean of ||log C||_F^2."""
    eigenvalues = np.linalg.eigvalsh(np.asarray(matrices, dtype=float))
    return float(np.mean(np.sum(np.log(eigenvalues) ** 2, axis=-1)))


def stretch(matrices, power: float) -> np.ndarray:
    """C -> C^power for each recentred matrix (power > 1 moves the matrices away from the identity)."""
    from pyriemann.geometry.base import powm

    stretched = powm(np.asarray(matrices, dtype=float), power)
    return (stretched + np.swapaxes(stretched, -1, -2)) / 2


def stretch_power(recentred) -> float:
    """Power that gives a dispersion of 1 to a set of recentred matrices."""
    value = dispersion(recentred)
    if not value > 0:
        raise ValueError("the dispersion of the matrices must be positive")
    return float(np.sqrt(1.0 / value))


def align_domain(matrices, mean, power) -> np.ndarray:
    """Steps 1 and 2 of RPA with given statistics: whiten by ``mean``, then stretch with ``power``."""
    return stretch(whiten(matrices, mean), power)


def align_sources(matrices, groups) -> tuple[np.ndarray, np.ndarray, dict]:
    """Recentre (step 1) and recentre then stretch (steps 1-2) each group by its own statistics.

    Returns the recentred matrices, the stretched matrices and the dispersion
    of each group after recentring.
    """
    matrices = np.asarray(matrices, dtype=float)
    recentred = np.empty_like(matrices)
    stretched = np.empty_like(matrices)
    dispersions = {}
    for group in np.unique(groups):
        mask = groups == group
        recentred[mask] = whiten(matrices[mask], riemannian_mean(matrices[mask]))
        dispersions[group] = dispersion(recentred[mask])
        stretched[mask] = stretch(recentred[mask], stretch_power(recentred[mask]))
    return recentred, stretched, dispersions


def rotate_sources(sources, source_labels, source_groups, target, target_labels,
                   metric: str = "euclid", imaginary_tolerance: float = 1e-10,
                   imaginary_parts: dict | None = None) -> tuple[np.ndarray, dict]:
    """Step 3 of RPA: rotate each source group to the class means of the target set.

    Uses `pyriemann.transfer.TLRotate` with its default settings, except
    ``metric`` (job 10 uses the default ``"euclid"``, job 16 uses
    ``"riemann"``). TLRotate of pyRiemann 0.12 can return complex matrices
    with a zero imaginary part: the real part is kept, and an imaginary part
    above ``imaginary_tolerance`` stops the task. If ``imaginary_parts`` is a
    dictionary, it receives the largest absolute imaginary part of each
    group. Returns the rotated sources and the rotation matrix of each group.
    """
    from pyriemann.transfer import TLRotate, encode_domains

    domains = np.concatenate([np.asarray([f"source-{group}" for group in source_groups]),
                              np.full(len(target), TARGET_DOMAIN)])
    X = np.concatenate([sources, target])
    y = np.concatenate([np.asarray(source_labels), np.asarray(target_labels)])
    X, y_encoded = encode_domains(X, y, domains)
    rotation = TLRotate(target_domain=TARGET_DOMAIN, metric=metric).fit(X, y_encoded)
    rotated = np.empty_like(sources)
    rotations = {}
    for group in np.unique(source_groups):
        mask = source_groups == group
        R = np.asarray(rotation.rotations_[f"source-{group}"])
        imaginary = float(np.abs(R.imag).max()) if np.iscomplexobj(R) else 0.0
        if imaginary_parts is not None:
            imaginary_parts[group] = imaginary
        if imaginary > imaginary_tolerance:
            raise ValueError(f"rotation of group {group} has an imaginary part")
        R = R.real
        rotations[group] = R
        moved = R @ sources[mask] @ R.T
        rotated[mask] = (moved + np.swapaxes(moved, -1, -2)) / 2
    return rotated, rotations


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

    # Statistics of the target: first session (calibration) or second session (unsupervised).
    first_mean, second_mean = riemannian_mean(X_first), riemannian_mean(X_second)
    first_power = stretch_power(whiten(X_first, first_mean))
    second_power = stretch_power(whiten(X_second, second_mean))
    recentred_calibration = whiten(X_second, first_mean)
    recentred_unsupervised = whiten(X_second, second_mean)
    stretched_calibration = align_domain(X_second, first_mean, first_power)
    stretched_unsupervised = align_domain(X_second, second_mean, second_power)

    recentred_sources, stretched_sources, source_dispersions = align_sources(X_train, groups)
    aligned_first = align_domain(X_first, first_mean, first_power)
    rotated_sources, rotations = rotate_sources(stretched_sources, y_train, groups, aligned_first, y_first)

    # One (training set, labels, test sets) per pair of models.
    models = {
        "raw": (X_train, y_train, {"raw_second_session": X_second}),
        "recentred": (recentred_sources, y_train, {"recentred_calibration": recentred_calibration,
                                                   "recentred_unsupervised": recentred_unsupervised}),
        "stretched": (stretched_sources, y_train, {"stretched_calibration": stretched_calibration,
                                                   "stretched_unsupervised": stretched_unsupervised}),
        "rotated": (rotated_sources, y_train, {"rotated_calibration": stretched_calibration,
                                               "rotated_unsupervised": stretched_unsupervised}),
        "within": (X_first, y_first, {"within_subject": X_second}),
    }
    rotation_distances = [float(np.linalg.norm(R - np.eye(len(R)))) for R in rotations.values()]
    common_columns = {
        "train_subjects": " ".join(str(subject) for subject in np.unique(groups)),
        "first_session": str(session_names[0]),
        "second_session": str(session_names[1]),
        "source_dispersion_mean": float(np.mean(list(source_dispersions.values()))),
        "target_first_dispersion": float(1.0 / first_power**2),
        "target_second_dispersion": float(1.0 / second_power**2),
        "rotation_distance_mean": float(np.mean(rotation_distances)),
        "rotation_determinant_min": float(min(np.linalg.det(R) for R in rotations.values())),
        "rotation_orthogonality_error": float(max(np.abs(R @ R.T - np.eye(len(R))).max()
                                                  for R in rotations.values())),
        "session_mean_distance": float(_airm_distance(first_mean, second_mean)),
    }
    rows = []
    for model, (X_model, y_model, test_sets) in models.items():
        names = list(test_sets)
        stacked = np.concatenate([test_sets[name] for name in names])
        spdnet, losses, seconds = train_and_predict(X_model, y_model, stacked, network_seed)
        _, mdm, _ = evaluate_mdm(X_model, y_model, stacked)
        for position, name in enumerate(names):
            part = slice(position * len(X_second), (position + 1) * len(X_second))
            rows.append({
                "variant": name,
                "model_training": model,
                **common_columns,
                "train_trials": len(X_model),
                "test_trials": len(X_second),
                "test_right_hand_share": float(np.mean(y_second == "right_hand")),
                **prediction_metrics("spdnet", y_second, spdnet[part]),
                **prediction_metrics("mdm", y_second, mdm[part]),
                "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
            })
    rows.sort(key=lambda row: VARIANTS.index(row["variant"]))
    return rows


def _airm_distance(first, second) -> float:
    from pyriemann.geometry.distance import distance_riemann

    return float(distance_riemann(first, second))


def main(arguments=None) -> None:
    common.run_task("procrustes-alignment", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
