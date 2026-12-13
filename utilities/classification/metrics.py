"""Métriques communes aux classifieurs."""

from __future__ import annotations

import numpy as np

from utilities.preprocessing import split_stratified, split_stratified_folds


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, balanced accuracy, matrice de confusion et rapport par classe.

    - **accuracy** : part d'essais bien classés ;
    - **balanced accuracy** : moyenne des taux de réussite de chaque classe
      (utile si une classe est plus réussie que l'autre) ;
    - **matrice de confusion** : ligne = vraie classe, colonne = classe prédite,
      dans l'ordre alphabétique des classes.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
    )

    truth = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    if truth.ndim != 1 or predictions.ndim != 1 or len(truth) != len(predictions):
        raise ValueError("y_true and y_pred must have the same number of 1D labels")
    if len(truth) == 0:
        raise ValueError("classification metrics require at least one sample")
    classes = np.unique(np.concatenate((truth, predictions)))

    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=classes),
        "classification_report": classification_report(
            truth,
            predictions,
            labels=classes,
            output_dict=True,
            zero_division=0,
        ),
    }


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
