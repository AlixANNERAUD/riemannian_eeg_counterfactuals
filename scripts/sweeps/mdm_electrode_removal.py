"""Batch 15: importance of each electrode for the MDM by removal (de Surrel et al., MLSP 2025).

For one subject and one 80/20 split, the MDM is trained on all the electrodes,
then again without row and column c of every covariance, for each electrode c.
Both models classify the same test trials. One row per electrode:
``accuracy_importance`` is the accuracy with all the electrodes minus the
accuracy without c, ``margin_importance`` the same difference of the mean
margin toward the true class (distance to the other class mean minus distance
to the true class mean).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common


def evaluate(X_train, y_train, X_test, y_test) -> tuple[float, float]:
    """Test accuracy of the MDM and mean margin of the test trials toward their true class."""
    from pyriemann.classification import MDM

    model = MDM(metric="riemann").fit(X_train, y_train)
    distances = model.transform(X_test)
    true_column = np.searchsorted(model.classes_, y_test)
    trials = np.arange(len(y_test))
    margins = distances[trials, 1 - true_column] - distances[trials, true_column]
    accuracy = np.mean(model.predict(X_test) == y_test)
    return float(accuracy), float(np.mean(margins))


def compute(data, subject: int, split_seed: int) -> list[dict]:
    from scripts.sweeps.mdm_electrode_maps import channel_names
    from utilities.preprocessing import split_stratified

    covariances, labels = common.subject_trials(data, subject)
    names = channel_names(data, covariances.shape[1])
    train_index, test_index = split_stratified(labels, test_size=common.TEST_SIZE, random_state=split_seed)
    y_train, y_test = labels[train_index], labels[test_index]
    accuracy, margin = evaluate(covariances[train_index], y_train, covariances[test_index], y_test)

    rows = []
    for electrode, name in enumerate(names):
        keep = np.arange(len(names)) != electrode
        reduced = covariances[:, keep][:, :, keep]
        accuracy_without, margin_without = evaluate(reduced[train_index], y_train,
                                                    reduced[test_index], y_test)
        rows.append({"electrode": name, "accuracy": accuracy, "accuracy_without": accuracy_without,
                     "accuracy_importance": accuracy - accuracy_without, "true_margin": margin,
                     "true_margin_without": margin_without, "margin_importance": margin - margin_without,
                     "test_trials": len(test_index)})
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-electrode-removal", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
