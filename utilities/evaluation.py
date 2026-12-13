"""Scores of a classifier over repeated splits, folds and subjects.

A *prediction function* has the signature `predict(X_train, y_train, X_test)`.
It trains a new model on the training trials and returns the predicted labels
of the test trials. The loops below call it once per split, so a model never
sees its test trials.
"""

import numpy as np

from utilities.classification.mdm import evaluate_mdm
from utilities.classification.metrics import classification_metrics
from utilities.preprocessing import split_stratified, split_stratified_folds


def mdm_prediction(X_train, y_train, X_test) -> np.ndarray:
    """Prediction function of the MDM classifier (pyRiemann, AIRM distance)."""
    _, predicted, _ = evaluate_mdm(X_train, y_train, X_test)
    return predicted


def score_split(predict, covariances, labels, train_index, test_index, metric: str = "accuracy") -> float:
    """Score of one split. `metric` is a key of `classification_metrics`."""
    predicted = predict(covariances[train_index], labels[train_index], covariances[test_index])
    split_metrics = classification_metrics(labels[test_index], predicted)
    return split_metrics[metric]


def scores_over_random_splits(
    predict, covariances, labels, *, n_splits: int, test_size: float = 0.2, metric: str = "accuracy"
) -> np.ndarray:
    """One score per stratified random split. The split seeds are 0, ..., n_splits - 1."""
    scores = []
    for seed in range(n_splits):
        train_index, test_index = split_stratified(labels, test_size=test_size, random_state=seed)
        scores.append(score_split(predict, covariances, labels, train_index, test_index, metric))
    return np.array(scores)


def scores_over_folds(
    predict, covariances, labels, *, n_folds: int, seed: int, metric: str = "accuracy"
) -> np.ndarray:
    """One score per fold of a stratified cross-validation."""
    folds = split_stratified_folds(labels, n_splits=n_folds, random_state=seed)
    scores = []
    for train_index, test_index in folds:
        scores.append(score_split(predict, covariances, labels, train_index, test_index, metric))
    return np.array(scores)


def fold_scores_per_subject(
    predict, covariances, labels, subjects, *, n_folds: int, seed: int, metric: str = "accuracy"
) -> dict:
    """Cross-validation scores of each subject. The result maps a subject to its fold scores."""
    scores = {}
    for subject in np.unique(subjects):
        in_subject = np.flatnonzero(subjects == subject)
        scores[subject] = scores_over_folds(
            predict, covariances[in_subject], labels[in_subject], n_folds=n_folds, seed=seed, metric=metric
        )
    return scores
