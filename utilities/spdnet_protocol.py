"""Training and prediction of the reference SPDNet with class names as labels.

The functions of `utilities/classification/spdnet.py` need integer labels.
The notebooks use class names (`'left_hand'`, `'right_hand'`). This module
converts the labels and keeps the training settings in one object.
"""

from dataclasses import dataclass

import numpy as np

from utilities.classification.spdnet import build_spdnet, predict_spdnet, train_spdnet


@dataclass(frozen=True)
class SPDNetSettings:
    """Training settings. The default values are the intra-subject settings of the reference work.

    - `seed`: seed of the initial weights and of the order of the batches.
    - `epochs`: number of passes over the training trials.
    - `learning_rate`: initial step of the Adam optimiser.
    - `batch_size`: number of trials in a batch.
    - `lr_step` and `lr_gamma`: the learning rate is multiplied by `lr_gamma` every `lr_step` epochs.
    """

    seed: int = 42
    epochs: int = 90
    learning_rate: float = 1e-3
    batch_size: int = 8
    lr_step: int = 20
    lr_gamma: float = 0.9


def encode_labels(labels, classes) -> np.ndarray:
    """Return the position of each label in `classes`. `classes` is sorted, as `LabelEncoder.classes_`."""
    return np.searchsorted(np.asarray(classes), np.asarray(labels))


def fit_spdnet(X_train, y_train, classes, settings: SPDNetSettings, device=None):
    """Build a new SPDNet and train it on the training trials.

    Return the trained model, the mean loss of each epoch and the duration in
    seconds. `device=None` selects the GPU when PyTorch finds one.
    """
    codes = encode_labels(y_train, classes)
    model = build_spdnet(input_dim=X_train.shape[1], n_outputs=len(classes), seed=settings.seed)
    return train_spdnet(
        model,
        X_train,
        codes,
        epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        batch_size=settings.batch_size,
        lr_step=settings.lr_step,
        lr_gamma=settings.lr_gamma,
        seed=settings.seed,
        device=device,
    )


def predict_spdnet_labels(model, X, classes, device=None) -> np.ndarray:
    """Predict the class name of each matrix. The model is put in evaluation mode."""
    codes = predict_spdnet(model, X, device=device)
    return np.asarray(classes)[codes]


def spdnet_prediction(classes, settings: SPDNetSettings, device=None):
    """Return a prediction function (see `utilities.evaluation`) that trains a new SPDNet at each call."""

    def predict(X_train, y_train, X_test):
        model, _, _ = fit_spdnet(X_train, y_train, classes, settings, device=device)
        return predict_spdnet_labels(model, X_test, classes, device=device)

    return predict
