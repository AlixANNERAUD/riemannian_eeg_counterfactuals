"""Strongest axes of a margin gradient.

A margin gradient `G` is a symmetric matrix. Its eigenvectors are the axes of
the gradient. Its eigenvalues are the intensities of the axes. The strongest
axis has the largest absolute intensity. Notebook 07 compares the strongest
axis with the second one.
"""

import numpy as np


def strongest_axes(G, count: int = 2):
    """Return the intensities and the axes of the `count` strongest axes of a symmetric matrix.

    The axes are sorted by decreasing absolute intensity. The result is a
    pair `(intensities, axes)`: `intensities` has `count` values and the
    columns of `axes` are the matching unit vectors.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(G)
    order = np.argsort(np.abs(eigenvalues))[::-1][:count]
    return eigenvalues[order], eigenvectors[:, order]


def axis_gap(G):
    """Compare the two strongest axes of a symmetric matrix.

    Return `(relative_gap, opposite_signs)`. The relative gap is
    `(|first| - |second|) / |first|`, where `first` and `second` are the two
    strongest intensities. A small gap means that the second axis is almost as
    strong as the first one. `opposite_signs` is true when the two
    intensities have opposite signs.
    """
    intensities, _ = strongest_axes(G, count=2)
    first = intensities[0]
    second = intensities[1]
    relative_gap = (abs(first) - abs(second)) / abs(first)
    return float(relative_gap), bool(first * second < 0)
