"""Accuracy of the MDM pipeline of Oceane Mille, next to the MDM of this project.

The reference pipeline is the one of ``counterfactual_MDM.py`` in the repository
``Counterfactual_SPD`` (lines of the loop over the subjects and the splits):

1. ``FilterBankMotorImagery(filters=[(7, 35)], events={"left_hand": 1, "right_hand": 2})``,
   one subject at a time;
2. ``train_test_split(data, y, stratify=y, test_size=0.2, random_state=i)`` with
   ``i = 0, 1, ...`` (both sessions mixed);
3. pyRiemann ``Covariances()`` fitted on the training trials, then ``MDM()``.

The original files cannot run as they are. ``counterfactual_MDM.py`` imports a package
``src`` that is not in the repository, and it stores no accuracy. ``computing_scores.py``
prints the score of an unstratified split without seed (``random_state=None``) and does not
store it. This script copies the pipeline and adds one call, ``clf.score(C_test, y_test)``.

For each subject and each split, the script also trains the MDM of this project
(``utilities``) on the same split and compares the predictions trial by trial.
Run it one subject at a time to limit the memory:

    python -m scripts.baselines.oceane_mdm --subjects 1 --output results/baselines/oceane_mdm_subject1.csv
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np

SUBJECTS = tuple(range(1, 10))
DRAWS = 10
EVENTS = {"left_hand": 1, "right_hand": 2}
FILTER = [(7, 35)]
FIELDS = [
    "subject", "draw", "train_trials", "test_trials", "oceane_accuracy",
    "project_accuracy", "same_split", "same_predictions",
]


def oceane_pipeline(data, labels, draw):
    """Lines of ``counterfactual_MDM.py`` for one subject and one split."""
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(labels))
    X_train, X_test, y_train, y_test, index_train, index_test = train_test_split(
        data, labels, indices, stratify=labels, test_size=0.2, random_state=draw
    )
    covs = Covariances()
    C_train = covs.fit_transform(X_train)
    C_test = covs.transform(X_test)
    clf = MDM()
    clf.fit(C_train, y_train)
    # The added call: the original code never computes the accuracy of this split.
    score = clf.score(C_test, y_test)
    return score, clf.predict(C_test), index_train, index_test


def project_pipeline(covariances, labels, draw):
    """Same split with the helpers of this project."""
    from utilities.classification.mdm import evaluate_mdm
    from utilities.preprocessing import split_stratified

    train, test = split_stratified(labels, test_size=0.2, random_state=draw)
    _, predictions, _ = evaluate_mdm(covariances[train], labels[train], covariances[test])
    return float(np.mean(predictions == labels[test])), predictions, train, test


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subjects", type=int, nargs="+", default=list(SUBJECTS))
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--output", default="results/baselines/oceane_mdm.csv")
    options = parser.parse_args(arguments)

    import mne
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import FilterBankMotorImagery

    from utilities.covariances import compute_covariances

    mne.set_log_level("WARNING")
    warnings.filterwarnings("ignore")
    dataset = BNCI2014_001()
    paradigm = FilterBankMotorImagery(filters=FILTER, events=EVENTS)

    rows = []
    for subject in options.subjects:
        data, labels, _ = paradigm.get_data(dataset=dataset, subjects=[subject])
        labels = np.asarray(labels)
        # The project computes its covariances from the same epochs. ``compute_covariances``
        # converts volts to microvolts itself, so the covariances are in microvolts squared.
        project_covariances = compute_covariances(np.asarray(data, dtype=float).reshape(len(labels), 22, -1))
        for draw in range(options.draws):
            score, predictions, train, test = oceane_pipeline(data, labels, draw)
            own_score, own_predictions, own_train, own_test = project_pipeline(project_covariances, labels, draw)
            rows.append({
                "subject": subject,
                "draw": draw,
                "train_trials": len(train),
                "test_trials": len(test),
                "oceane_accuracy": score,
                "project_accuracy": own_score,
                "same_split": bool(np.array_equal(np.sort(train), own_train) and np.array_equal(np.sort(test), own_test)),
                "same_predictions": bool(np.array_equal(np.asarray(predictions)[np.argsort(test)], own_predictions)),
            })
            print(f"subject {subject} draw {draw}: Oceane {score:.4f}, project {own_score:.4f}", flush=True)
        del data, project_covariances

    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written {output}")


if __name__ == "__main__":
    main()
