"""Entraînement et prédiction avec le classifieur MDM."""

from __future__ import annotations

import time

import numpy as np

from utilities import covariances


def evaluate_mdm(
    X_train,
    y_train,
    X_test,
    *,
    metric: str = "riemann",
) -> tuple[object, np.ndarray, float]:
    """Entraîne un MDM puis prédit le test une seule fois.

    Le MDM calcule une covariance moyenne par classe (le « centre »), puis
    attribue chaque essai à la classe du centre le plus proche, avec la
    distance AIRM (``metric="riemann"``). Renvoie (modèle ajusté, prédictions,
    durée d'entraînement en s).
    """
    from pyriemann.classification import MDM

    train = covariances.validate_covariances(X_train)
    test = covariances.validate_covariances(X_test, expected_channels=train.shape[1])
    labels = np.asarray(y_train)

    if labels.ndim != 1 or len(labels) != len(train):
        raise ValueError("X_train and y_train must have the same number of samples")

    if len(np.unique(labels)) < 2:
        raise ValueError("training data must contain at least two classes")

    model = MDM(metric=metric)
    start = time.perf_counter()
    model.fit(train, labels)
    fit_seconds = time.perf_counter() - start
    return model, model.predict(test), fit_seconds


def mdm_prediction(X_train, y_train, X_test) -> np.ndarray:
    """Prediction function of the MDM: train a new model and predict the test trials.

    A prediction function has the signature `predict(X_train, y_train, X_test)`.
    The functions of `utilities/classification/metrics.py` call it once per split.
    """
    _, predicted, _ = evaluate_mdm(X_train, y_train, X_test)
    return predicted
