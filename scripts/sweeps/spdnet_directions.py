"""Job 3: SPDNet rank-one counterfactuals for one subject, one 80/20 split and one network seed.

Protocol of notebook 07, sections 1, 3 and 5: the SPDNet of notebook 06 is
trained on the CPU, frozen in float64 (`freeze_spdnet_float64`), then
`compare_spdnet_directions` runs on all the test trials that the frozen network
classifies correctly (budget 1x the AIRM distance to the opposite MDM centre,
20 random rank-one directions with seed 0). One row per trial, failures
included.

Added columns, for the trials that the MDM also classifies correctly
(``mdm_correct``), as in notebook 07, section 5:

- ``cosine_first_axis``: ``|cos|`` between the strongest axis of the SPDNet
  margin gradient and the strongest axis of the MDM margin gradient;
- ``cosine_second_axis``: the same with the second SPDNet axis;
- ``cosine_plane``: norm of the projection of the MDM axis on the plane of the
  two SPDNet axes.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_cross_validation import train_network


def prepare_spdnet_task(data, subject: int, split_seed: int, network_seed: int) -> dict:
    """Train the SPDNet and the MDM of one task, freeze the SPDNet in float64.

    Returns the frozen network (``model``), the trained float32 network
    (``network``, not modified by the freeze), the MDM (``mdm``), the label
    encoder, the test trials (``X_test``, ``y_test``, ``y_test_int``,
    ``test_index``), the MDM test predictions, the MDM centres by integer
    class (``centres``), the training indices (``train_index``) and the task
    columns of the result rows.
    """
    from pyriemann.classification import MDM
    from sklearn.preprocessing import LabelEncoder

    from utilities.classification.spdnet import predict_spdnet
    from utilities.spdnet_counterfactuals import freeze_spdnet_float64, spdnet_logits

    covariances, labels, train_index, test_index = common.split_subject(data, subject, split_seed)
    X_train, X_test = covariances[train_index], covariances[test_index]
    y_train, y_test = labels[train_index], labels[test_index]

    encoder = LabelEncoder().fit(y_train)
    y_train_int, y_test_int = encoder.transform(y_train), encoder.transform(y_test)
    network, losses, seconds = train_network(X_train, y_train_int, 2, network_seed)
    float32_predictions = predict_spdnet(network, X_test, device="cpu")
    model = freeze_spdnet_float64(network)
    float64_predictions = spdnet_logits(model, X_test).argmax(axis=1)

    mdm = MDM(metric="riemann").fit(X_train, y_train)
    mdm_predictions = mdm.predict(X_test)
    centres = {}
    for code in (0, 1):
        centres[code] = mdm.covmeans_[list(mdm.classes_).index(encoder.classes_[code])]
    task_columns = {
        "spdnet_accuracy": float(np.mean(float32_predictions == y_test_int)),
        "spdnet_float64_agreement": float(np.mean(float64_predictions == float32_predictions)),
        "mdm_accuracy": float(np.mean(mdm_predictions == y_test)),
        "final_loss": losses[-1],
        "training_seconds": seconds,
        "test_trials": len(test_index),
    }
    return {
        "model": model, "network": network, "mdm": mdm, "encoder": encoder, "X_test": X_test, "y_test": y_test,
        "y_test_int": y_test_int, "train_index": train_index, "test_index": test_index,
        "mdm_predictions": mdm_predictions,
        "float64_predictions": float64_predictions, "centres": centres, "task_columns": task_columns,
    }


def correct_trials(task: dict):
    """For each test trial that the frozen network classifies correctly (task of `prepare_spdnet_task`).

    Yields the covariance, the code of the target class, the first columns of a
    result row and whether the MDM also classifies the trial correctly.
    """
    predictions = task["float64_predictions"]
    for index in np.flatnonzero(predictions == task["y_test_int"]):
        initial = int(predictions[index])
        target = 1 - initial
        trial = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
                 "initial_class": initial, "target_class": target}
        mdm_correct = bool(task["mdm_predictions"][index] == task["y_test"][index])
        yield task["X_test"][index], target, trial, mdm_correct


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import dominant_rank_one, mdm_margin_gradient
    from utilities.spdnet_counterfactuals import compare_spdnet_directions, spdnet_margin_gradient

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, mdm, encoder = task["model"], task["mdm"], task["encoder"]
    X_test, y_test, test_index = task["X_test"], task["y_test"], task["test_index"]
    mdm_predictions = task["mdm_predictions"]

    rows = compare_spdnet_directions(
        model, X_test, task["y_test_int"], task["centres"], budget_factor=1, n_random=common.RANDOM_DIRECTIONS,
        seed=common.RANDOM_DIRECTION_SEED, grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE,
    )
    for row in rows:
        index = row["trial_index"]
        row["subject_trial_index"] = int(test_index[index])
        row["mdm_correct"] = bool(mdm_predictions[index] == y_test[index])
        row["cosine_first_axis"] = row["cosine_second_axis"] = row["cosine_plane"] = np.nan
        if row["mdm_correct"]:
            C, target = X_test[index], int(row["target_class"])
            eigenvalues, vectors = np.linalg.eigh(spdnet_margin_gradient(model, C, target))
            order = np.argsort(np.abs(eigenvalues))[::-1]
            _, u_mdm, _ = dominant_rank_one(mdm_margin_gradient(mdm, C, encoder.classes_[target]))
            first = float(abs(vectors[:, order[0]] @ u_mdm))
            second = float(abs(vectors[:, order[1]] @ u_mdm))
            row["cosine_first_axis"], row["cosine_second_axis"] = first, second
            row["cosine_plane"] = float(np.hypot(first, second))
        row.update(task["task_columns"])
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-directions", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
