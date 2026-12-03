"""Job 12: rank-one axes of the recentred cross-subject MDM and of within-subject MDMs.

Question: does a model trained on other subjects explain a trial with the same
spatial pattern as a model trained on the subject itself?

Models, for one left-out subject (the "test subject"):

- ``cross``: the recentred leave-one-subject-out MDM of job 5. Each of the 8
  training subjects is whitened by the mean of all its trials. The test
  subject is whitened by the Riemannian mean M of its 288 trials (unsupervised
  variant of job 5);
- ``within``: an MDM trained on trials of the test subject only. Two
  protocols (column ``protocol``):

  - ``other_session``: the MDM of one session classifies the trials of the
    other session, so every trial of the subject has a model that did not see
    it (288 trials);
  - ``split_0``: the MDM of job 1 (80/20 split, ``random_state=0``), on its
    58 test trials.

For each trial that both models classify correctly (same target class), the
gradient rank-one axis of each model (`dominant_rank_one` of the MDM margin
gradient, as in notebook 05) gives an axis ``u``, in the whitened coordinates
of the trial, and a sign (+1: the power of the filtered signal increases).

Mapping of the cross-subject axis to the original trial. The cross model sees
the whitened trial C~ = M^-1/2 C M^-1/2, and its axis u~ is in the whitened
coordinates of C~. Its rank-one ray is
C~(r) = C~^1/2 exp(s r u~ u~ᵀ) C~^1/2 = C~ + (e^{s r} - 1) v~ v~ᵀ with
v~ = C~^1/2 u~. The recentring is a congruence, so the same change of the
original trial is
C(r) = M^1/2 C~(r) M^1/2 = C + (e^{s r} - 1) v vᵀ, with the pattern
v = M^1/2 v~ = M^1/2 C~^1/2 u~ in the sensor space of the original trial.
The AIRM distance is invariant under congruence, so r is the same distance in
both spaces. In the whitened coordinates of C, the axis is u = C^-1/2 v = Qᵀ u~
with the orthogonal matrix Q = C~^-1/2 M^-1/2 C^1/2 (`recentring_rotation`):
a rank-one ray of the cross model is a rank-one ray of the original trial with
the same sign and distance. The within-subject pattern is v = C^1/2 u.

Columns:

- ``cross_eigenvalue``, ``within_eigenvalue``, ``same_sign``;
- ``cosine_axis``: ``|cos|`` between the two axes in the whitened coordinates
  of C (after the mapping); ``cosine_axis_without_mapping``: the same without
  the rotation Q (u~ compared directly with u), for comparison only;
- ``cosine_pattern``: ``|cos|`` between the two patterns v in the sensor space;
- ``<model>_top_electrode`` (largest v^2) and ``<model>_share_<region>``: share
  of v^2 in the regions of `REGIONS`; ``top_electrode_agreement``;
- transfer of the axes between the models (budget = distance to the opposite
  centre of the model that is moved, grid of 65 points, bisection to 1e-6):
  ``within_own_distance`` (within axis, within model),
  ``within_cross_axis_distance`` (cross axis mapped with Qᵀ, cross sign,
  within model), ``cross_own_distance`` and ``cross_within_axis_distance``
  (the within axis mapped with Q, within sign, cross model). A failure is an
  infinite distance.

``cross_pattern`` and ``within_pattern`` are the two unit patterns (22
space-separated numbers each; the sign of a pattern is arbitrary). The merge
writes them to a separate table.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.leave_one_subject_out_recentred import recentre_by_group, riemannian_mean, whiten

# Regions of the 22 electrodes of BNCI2014_001, without overlap.
REGIONS = {
    "c3": ("FC3", "C5", "C3", "C1", "CP3"),
    "c4": ("FC4", "C6", "C4", "C2", "CP4"),
    "cz": ("FC1", "FCz", "FC2", "Cz", "CP1", "CPz", "CP2"),
    "other": ("Fz", "P1", "Pz", "P2", "POz"),
}
PROTOCOLS = ("other_session", "split_0")
SPLIT_SEED = 0


def recentring_rotation(C, mean) -> np.ndarray:
    """Orthogonal Q = C~^-1/2 M^-1/2 C^1/2 with C~ = M^-1/2 C M^-1/2.

    An axis u~ in the whitened coordinates of C~ is the axis Qᵀ u~ in the
    whitened coordinates of C. A symmetric direction S~ of C~ is Qᵀ S~ Q for C.
    """
    from pyriemann.geometry.base import invsqrtm, sqrtm

    whitened = whiten(np.asarray(C, dtype=float)[None], mean)[0]
    return invsqrtm(whitened) @ invsqrtm(mean) @ sqrtm(C)


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def absolute_cosine(first, second) -> float:
    return float(abs(unit(first) @ unit(second)))


def pattern(C, u) -> np.ndarray:
    """Pattern v = C^1/2 u of an axis u in the whitened coordinates of C."""
    from pyriemann.geometry.base import sqrtm

    return sqrtm(C) @ np.asarray(u, dtype=float)


def pattern_columns(prefix: str, v, channel_names) -> dict:
    """Top electrode and share of v^2 in each region of `REGIONS`."""
    channel_names = [str(name) for name in channel_names]
    weights = np.asarray(v, dtype=float) ** 2
    weights = weights / weights.sum()
    columns = {f"{prefix}_top_electrode": channel_names[int(np.argmax(weights))]}
    for region, names in REGIONS.items():
        mask = np.isin(channel_names, names)
        columns[f"{prefix}_share_{region}"] = float(weights[mask].sum())
    return columns


def format_vector(vector) -> str:
    return " ".join(f"{value:.10g}" for value in np.asarray(vector, dtype=float))


def within_models(X_subject, y_subject, sessions, fit) -> list[tuple[str, object, np.ndarray]]:
    """(protocol, model, indices of the trials it classifies) for the within-subject protocols.

    ``fit(X, y)`` returns a fitted model. ``other_session`` gives one model per
    session, applied to the other session. ``split_0`` is the 80/20 split of
    job 1 with ``random_state=0``.
    """
    from utilities.preprocessing import split_stratified

    names = np.unique(sessions)
    if len(names) != 2:
        raise ValueError(f"expected 2 sessions, found {list(names)}")
    models = []
    for name in names:
        train = sessions == name
        models.append(("other_session", fit(X_subject[train], y_subject[train]), np.flatnonzero(~train)))
    train_index, test_index = split_stratified(y_subject, test_size=common.TEST_SIZE, random_state=SPLIT_SEED)
    models.append(("split_0", fit(X_subject[train_index], y_subject[train_index]), np.asarray(test_index)))
    return models


def flip_distance(model, C, target, u, sign, budget) -> float:
    """Flip distance of the rank-one ray (u, sign) of an MDM, ``inf`` on failure."""
    from utilities.rank_one_optimization import prepare_rank_one_problem, rank_one_flip_distance

    problem = prepare_rank_one_problem(model, C, target)
    result = rank_one_flip_distance(problem, unit(u), sign, budget, grid_size=common.GRID_SIZE,
                                    tolerance=common.DISTANCE_TOLERANCE)
    return float(result["distance"])


def budget_of(model, C, target) -> float:
    from utilities.counterfactuals import whitened_log

    index = list(model.classes_).index(target)
    return float(np.linalg.norm(whitened_log(C, model.covmeans_[index])))


def compute(data, test_subject: int) -> list[dict]:
    """One row per trial and protocol that both models classify correctly."""
    from pyriemann.classification import MDM

    from utilities.counterfactuals import dominant_rank_one, mdm_margin_gradient

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    channel_names = data["channel_names"]
    train_mask = subjects != test_subject
    X_subject, y_subject = covariances[~train_mask], labels[~train_mask]
    sessions = data["sessions"][~train_mask]

    cross = MDM(metric="riemann").fit(recentre_by_group(covariances[train_mask], subjects[train_mask]),
                                      labels[train_mask])
    mean = riemannian_mean(X_subject)
    X_whitened = whiten(X_subject, mean)
    cross_predictions = cross.predict(X_whitened)
    cross_accuracy = float(np.mean(cross_predictions == y_subject))

    rows = []
    for protocol, within, indices in within_models(X_subject, y_subject, sessions,
                                                   lambda X, y: MDM(metric="riemann").fit(X, y)):
        within_predictions = within.predict(X_subject[indices])
        within_accuracy = float(np.mean(within_predictions == y_subject[indices]))
        both = indices[(within_predictions == y_subject[indices]) & (cross_predictions[indices] == y_subject[indices])]
        for index in both:
            C, C_whitened = X_subject[index], X_whitened[index]
            truth = y_subject[index]
            target = cross.classes_[cross.classes_ != truth][0]
            row = {"protocol": protocol, "subject_trial_index": int(index), "session": str(sessions[index]),
                   "true_class": truth, "target_class": target, "status": "ok", "error": "",
                   "cross_pattern": "", "within_pattern": ""}
            try:
                cross_eigenvalue, cross_u_whitened, _ = dominant_rank_one(mdm_margin_gradient(cross, C_whitened, target))
                within_eigenvalue, within_u, _ = dominant_rank_one(mdm_margin_gradient(within, C, target))
                Q = recentring_rotation(C, mean)
                cross_u = Q.T @ cross_u_whitened
                cross_sign, within_sign = float(np.sign(cross_eigenvalue)), float(np.sign(within_eigenvalue))
                cross_v, within_v = pattern(C, cross_u), pattern(C, within_u)
                cross_columns = pattern_columns("cross", cross_v, channel_names)
                within_columns = pattern_columns("within", within_v, channel_names)
                within_budget = budget_of(within, C, target)
                cross_budget = budget_of(cross, C_whitened, target)
                row.update(
                    cross_eigenvalue=float(cross_eigenvalue), within_eigenvalue=float(within_eigenvalue),
                    same_sign=bool(cross_sign == within_sign),
                    cosine_axis=absolute_cosine(cross_u, within_u),
                    cosine_axis_without_mapping=absolute_cosine(cross_u_whitened, within_u),
                    cosine_pattern=absolute_cosine(cross_v, within_v),
                    rotation_orthogonality_error=float(np.abs(Q @ Q.T - np.eye(len(Q))).max()),
                    **cross_columns, **within_columns,
                    top_electrode_agreement=bool(cross_columns["cross_top_electrode"]
                                                 == within_columns["within_top_electrode"]),
                    within_budget=within_budget, cross_budget=cross_budget,
                    within_own_distance=flip_distance(within, C, target, within_u, within_sign, within_budget),
                    within_cross_axis_distance=flip_distance(within, C, target, cross_u, cross_sign, within_budget),
                    cross_own_distance=flip_distance(cross, C_whitened, target, cross_u_whitened, cross_sign,
                                                     cross_budget),
                    cross_within_axis_distance=flip_distance(cross, C_whitened, target, Q @ within_u, within_sign,
                                                             cross_budget),
                )
                row.update(cross_pattern=format_vector(unit(cross_v)), within_pattern=format_vector(unit(within_v)))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
            row.update(cross_accuracy=cross_accuracy, within_accuracy=within_accuracy,
                       protocol_trials=len(indices), both_correct_trials=len(both))
            rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("cross-subject-axes-mdm", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
