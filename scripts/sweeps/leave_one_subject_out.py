"""Job 4: SPDNet and MDM trained on 8 subjects and tested on the subject left out.

Same network and settings as the cross-subject part of notebook 06
(section 3): `build_spdnet` and `train_spdnet` with the same seed, 90 epochs,
learning rate 1e-3, batches of 8, StepLR(20, 0.9), scores of the final epoch.
Training runs on the CPU. The test set is the left-out subject only: no trial
of this subject is used for training.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_cross_validation import train_and_predict


def compute(data, test_subject: int, network_seed: int) -> list[dict]:
    from utilities.classification.mdm import evaluate_mdm
    from utilities.classification.metrics import classification_metrics

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    train_mask = subjects != test_subject
    test_mask = ~train_mask
    X_train, y_train = covariances[train_mask], labels[train_mask]
    X_test, y_test = covariances[test_mask], labels[test_mask]

    spdnet_predictions, losses, seconds = train_and_predict(X_train, y_train, X_test, network_seed)
    _, mdm_predictions, _ = evaluate_mdm(X_train, y_train, X_test)
    row = {
        "train_subjects": " ".join(str(subject) for subject in np.unique(subjects[train_mask])),
        "train_trials": int(train_mask.sum()),
        "test_trials": int(test_mask.sum()),
    }
    for name, predictions in (("spdnet", spdnet_predictions), ("mdm", mdm_predictions)):
        metrics = classification_metrics(y_test, predictions)
        row[f"{name}_accuracy"] = metrics["accuracy"]
        row[f"{name}_balanced_accuracy"] = metrics["balanced_accuracy"]
        row[f"{name}_right_hand_share"] = float(np.mean(predictions == "right_hand"))
    row.update(first_loss=losses[0], final_loss=losses[-1], training_seconds=seconds)
    return [row]


def main(arguments=None) -> None:
    common.run_task("leave-one-subject-out", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
