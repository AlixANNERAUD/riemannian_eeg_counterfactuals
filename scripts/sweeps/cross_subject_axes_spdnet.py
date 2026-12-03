"""Job 13: rank-one axes of the recentred cross-subject SPDNet and of within-subject SPDNets.

Same question, models, protocols and mapping as job 12 (`cross_subject_axes_mdm`),
for the SPDNet of notebook 06 (settings of job 2, network seed of the task):

- ``cross``: the SPDNet trained on the 8 recentred training subjects (the
  recentred network of job 5), applied to the test subject whitened by the
  mean of its 288 trials;
- ``within``: ``other_session`` (one network per session, applied to the
  other session) and ``split_0`` (the network of job 3 for split 0 and the
  same seed).

Every network is frozen in float64 (`freeze_spdnet_float64`), as in jobs 3
and 6, and only the trials that both frozen networks classify correctly are
kept. The SPDNet margin gradient has two strong axes of opposite signs
(job 6). For each model, let G be the gradient in the whitened coordinates of
the original trial C. For the cross model, G = Qᵀ G~ Q, where G~ is the
gradient at the whitened trial C~ and Q is the orthogonal matrix of
`recentring_rotation`: the eigenvalues are the same, and the axes map with Qᵀ.

Axes of each G: ``first`` (largest ``|eigenvalue|``), ``positive`` (largest
eigenvalue) and ``negative`` (smallest eigenvalue). Columns:

- ``cosine_first_axis``, ``cosine_positive_axis``, ``cosine_negative_axis``:
  ``|cos|`` between the axes of the two models, in the whitened coordinates of C;
- ``cosine_first_pattern``, ``cosine_positive_pattern``,
  ``cosine_negative_pattern``: the same for the patterns v = C^1/2 u;
- ``cosine_plane``: norm of the projection of the within first axis on the
  plane of the two strongest cross axes;
- ``first_same_sign``: the two first axes have the same sign;
- ``<model>_first_eigenvalue``, ``<model>_second_eigenvalue``;
- ``<model>_<axis>_top_electrode`` and ``<model>_<axis>_share_<region>`` for
  the first, positive and negative axes (regions of job 12);
- ``<model>_<axis>_pattern``: unit patterns of the first, positive and
  negative axes (22 numbers; the sign is arbitrary).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.cross_subject_axes_mdm import (
    absolute_cosine,
    format_vector,
    pattern,
    pattern_columns,
    recentring_rotation,
    unit,
    within_models,
)
from scripts.sweeps.leave_one_subject_out_recentred import recentre_by_group, riemannian_mean, whiten

AXES = ("first", "positive", "negative")


def train_frozen(X, y_int, network_seed: int):
    """Train the SPDNet of notebook 06 on the CPU and freeze it in float64."""
    from utilities.classification.spdnet import build_spdnet, train_spdnet
    from utilities.spdnet_counterfactuals import freeze_spdnet_float64

    network = build_spdnet(input_dim=X.shape[1], n_outputs=2, seed=network_seed)
    network, losses, seconds = train_spdnet(
        network, X, y_int, epochs=common.EPOCHS, learning_rate=common.LEARNING_RATE,
        batch_size=common.BATCH_SIZE, lr_step=common.LR_STEP, lr_gamma=common.LR_GAMMA,
        seed=network_seed, device="cpu",
    )
    return freeze_spdnet_float64(network)


def named_axes(gradient) -> tuple[dict, np.ndarray, np.ndarray]:
    """First, positive and negative axes of a symmetric matrix, with the eigenvalues by decreasing magnitude."""
    eigenvalues, vectors = np.linalg.eigh(gradient)
    order = np.argsort(np.abs(eigenvalues))[::-1]
    axes = {"first": vectors[:, order[0]], "positive": vectors[:, -1], "negative": vectors[:, 0]}
    return axes, eigenvalues[order], vectors[:, order]


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    from sklearn.preprocessing import LabelEncoder

    from utilities.spdnet_counterfactuals import spdnet_logits, spdnet_margin_gradient

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    channel_names = data["channel_names"]
    encoder = LabelEncoder().fit(labels)
    train_mask = subjects != test_subject
    X_subject, y_subject = covariances[~train_mask], encoder.transform(labels[~train_mask])
    sessions = data["sessions"][~train_mask]

    cross = train_frozen(recentre_by_group(covariances[train_mask], subjects[train_mask]),
                         encoder.transform(labels[train_mask]), network_seed)
    mean = riemannian_mean(X_subject)
    X_whitened = whiten(X_subject, mean)
    cross_predictions = spdnet_logits(cross, X_whitened).argmax(axis=1)
    cross_accuracy = float(np.mean(cross_predictions == y_subject))

    rows = []
    fit = lambda X, y: train_frozen(X, y, network_seed)  # noqa: E731
    for protocol, within, indices in within_models(X_subject, y_subject, sessions, fit):
        within_predictions = spdnet_logits(within, X_subject[indices]).argmax(axis=1)
        within_accuracy = float(np.mean(within_predictions == y_subject[indices]))
        both = indices[(within_predictions == y_subject[indices]) & (cross_predictions[indices] == y_subject[indices])]
        for index in both:
            C, C_whitened = X_subject[index], X_whitened[index]
            target = 1 - int(y_subject[index])
            row = {"protocol": protocol, "subject_trial_index": int(index), "session": str(sessions[index]),
                   "true_class": encoder.classes_[y_subject[index]], "target_class": encoder.classes_[target],
                   "status": "ok", "error": "",
                   **{f"{model}_{axis}_pattern": "" for model in ("cross", "within") for axis in AXES}}
            try:
                Q = recentring_rotation(C, mean)
                cross_gradient = Q.T @ spdnet_margin_gradient(cross, C_whitened, target) @ Q
                within_gradient = spdnet_margin_gradient(within, C, target)
                cross_axes, cross_values, cross_vectors = named_axes((cross_gradient + cross_gradient.T) / 2)
                within_axes, within_values, _ = named_axes(within_gradient)
                for name in ("cross", "within"):
                    values = cross_values if name == "cross" else within_values
                    row[f"{name}_first_eigenvalue"] = float(values[0])
                    row[f"{name}_second_eigenvalue"] = float(values[1])
                row["first_same_sign"] = bool(np.sign(cross_values[0]) == np.sign(within_values[0]))
                for axis in AXES:
                    cross_v, within_v = pattern(C, cross_axes[axis]), pattern(C, within_axes[axis])
                    row[f"cosine_{axis}_axis"] = absolute_cosine(cross_axes[axis], within_axes[axis])
                    row[f"cosine_{axis}_pattern"] = absolute_cosine(cross_v, within_v)
                    row.update(pattern_columns(f"cross_{axis}", cross_v, channel_names))
                    row.update(pattern_columns(f"within_{axis}", within_v, channel_names))
                    row[f"cross_{axis}_pattern"] = format_vector(unit(cross_v))
                    row[f"within_{axis}_pattern"] = format_vector(unit(within_v))
                projection = cross_vectors[:, :2].T @ within_axes["first"]
                row["cosine_plane"] = float(np.linalg.norm(projection))
                row["rotation_orthogonality_error"] = float(np.abs(Q @ Q.T - np.eye(len(Q))).max())
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
                row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
            row.update(cross_accuracy=cross_accuracy, within_accuracy=within_accuracy,
                       protocol_trials=len(indices), both_correct_trials=len(both))
            rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("cross-subject-axes-spdnet", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
