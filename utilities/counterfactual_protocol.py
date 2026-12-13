"""Steps that the counterfactual notebooks repeat: class centres, budgets and trial collections.

The functions use the helpers of `utilities/counterfactuals.py`. They do not
change the behaviour of these helpers.
"""

from typing import NamedTuple

import numpy as np

from utilities.counterfactuals import whitened_log


def centres_by_label(mdm) -> dict:
    """Map each class label of a fitted pyRiemann MDM to its class centre."""
    return dict(zip(mdm.classes_, mdm.covmeans_))


def centres_by_code(mdm, classes) -> dict:
    """Map the integer code of each class to its MDM centre.

    The code of a class is its position in `classes`. A neural network uses
    these codes as targets.
    """
    by_label = centres_by_label(mdm)
    centres = {}
    for code, label in enumerate(classes):
        centres[code] = by_label[label]
    return centres


def other_class(classes, label):
    """Return the other class of a two-class problem."""
    others = [candidate for candidate in classes if candidate != label]
    if len(others) != 1:
        raise ValueError("other_class needs exactly two classes")
    return others[0]


def distance_to_centre(C, centre) -> float:
    """AIRM distance between a trial and a class centre.

    This distance is the budget of the notebooks: a counterfactual may move
    the trial by at most the distance to the centre of the other class.
    """
    direction_to_centre = whitened_log(C, centre)
    return float(np.linalg.norm(direction_to_centre))


class FlipTrials(NamedTuple):
    """Correctly classified trials with what a counterfactual search needs.

    The fields are lists with one entry per trial: the index of the trial in
    the test set, its covariance matrix, its target class, its budget and the
    gradient of the margin towards the target.
    """

    trial_indices: np.ndarray
    matrices: list
    targets: list
    budgets: list
    gradients: list


def collect_flip_trials(X_test, trial_indices, targets, centres: dict, gradient_function) -> FlipTrials:
    """Collect the matrix, target, budget and margin gradient of each trial.

    `targets[k]` is the target of trial `trial_indices[k]`. A key of `centres`
    is a target. `gradient_function(C, target)` returns the margin gradient.
    """
    matrices = []
    budgets = []
    gradients = []
    for trial, target in zip(trial_indices, targets):
        matrix = X_test[trial]
        matrices.append(matrix)
        budgets.append(distance_to_centre(matrix, centres[target]))
        gradients.append(gradient_function(matrix, target))
    return FlipTrials(np.asarray(trial_indices), matrices, list(targets), budgets, gradients)
