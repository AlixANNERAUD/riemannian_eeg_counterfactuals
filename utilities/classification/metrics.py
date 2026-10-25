"""Métriques communes aux classifieurs."""

from __future__ import annotations

import numpy as np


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
