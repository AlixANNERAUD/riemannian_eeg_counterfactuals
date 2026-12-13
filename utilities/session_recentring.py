"""Recentring of the covariance matrices of each recording session."""

import numpy as np
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann


def recentre_sessions(matrices, sessions, train_index) -> np.ndarray:
    """Bring each session to the identity matrix.

    For each session, the function computes the Riemannian mean of the
    training trials of this session. It ignores the classes and the test
    trials. Then it whitens all the trials of the session with this mean: a
    trial `C` becomes `W C W` with `W = mean^(-1/2)`.

    A whitening is a congruence. It keeps the AIRM distance between two
    matrices of the same session and keeps the rank of their difference. A
    counterfactual computed on the recentred matrices therefore maps back to
    the original matrices with the same distance and the same rank.

    `matrices` has shape (trials, electrodes, electrodes), `sessions[i]` is
    the session of trial `i` and `train_index` holds the training trials.
    """
    recentred = matrices.copy()
    for session in np.unique(sessions):
        in_session = sessions == session
        reference_trials = np.intersect1d(np.flatnonzero(in_session), train_index)
        whitener = invsqrtm(mean_riemann(matrices[reference_trials]))
        recentred[in_session] = whitener @ matrices[in_session] @ whitener
    return recentred
