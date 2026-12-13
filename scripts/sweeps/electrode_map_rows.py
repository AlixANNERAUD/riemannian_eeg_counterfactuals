"""Electrode maps of one counterfactual: rows of jobs 20 and 21 (batch 6).

Notation (coordinates of `utilities/counterfactuals.py`):

- ``C``: covariance of the original trial (n x n, SPD), ``X``: counterfactual
  at the first flip on a ray, ``delta``: AIRM distance;
- rank-one ray along the axis ``u`` with sign ``s``:
  ``X = C^1/2 exp(s r u u^T) C^1/2 = C + a v v^T`` with ``a = e^(s r) - 1``,
  pattern ``v = C^1/2 u`` and filter ``w = C^-1/2 u``;
- normalised pattern ``v~_i = v_i / sqrt(C_ii)`` and normalised filter
  ``w~_i = w_i / sqrt((C^-1)_ii)``.

Riemannian electrode map (method of de Surrel, Venot, Corsi and Yger, MLSP
2025): for each electrode ``c``, ``C^(-c)`` and ``X^(-c)`` are ``C`` and ``X``
without row and column ``c``. A principal submatrix of an SPD matrix is SPD.
The share of electrode ``c`` is ``1 - delta(C^(-c), X^(-c)) / delta(C, X)``.
It is in [0, 1]: a principal submatrix is a contraction for the AIRM
distance, so the distance cannot increase. For a rank-one change the closed
form below shows it directly.

Closed form for a rank-one counterfactual. ``X^(-c) = C^(-c) + a v_(-c) v_(-c)^T``
has one generalised eigenvalue ``1 + a q_c`` (the others are 1), with
``q_c = v_(-c)^T (C^(-c))^-1 v_(-c)``. The Schur complement gives
``q_c = v^T C^-1 v - w_c^2 / (C^-1)_cc = 1 - f_c`` with ``f_c = w~_c^2`` (the
squared normalised filter, before the normalisation to unit norm). So the share is
``1 - |log(1 + a (1 - f_c))| / |log(1 + a)|``, an increasing function of
``f_c``. For a rank-one counterfactual, the Riemannian map ranks the
electrodes as the normalised filter, and the diagonal power map
``10 log10(X_ii / C_ii) = 10 log10(1 + a v~_i^2)`` ranks them as the
normalised pattern. The column ``closed_form_error`` checks the identity.
"""

from __future__ import annotations

import numpy as np

DIRECTION_RANKS = {"reference": "full", "gradient": "full", "gradient_rank1": "one"}


def airm_distance(A, B) -> float:
    """AIRM distance: the norm of the logarithms of the generalised eigenvalues of (B, A)."""
    from scipy.linalg import eigvalsh

    eigenvalues = eigvalsh(B, A)
    if not np.all(eigenvalues > 0):
        raise ValueError("the generalised eigenvalues must be positive")
    return float(np.sqrt(np.sum(np.log(eigenvalues) ** 2)))


def without_electrode(matrix, electrode: int) -> np.ndarray:
    """Principal submatrix without row and column ``electrode``."""
    keep = np.arange(matrix.shape[0]) != electrode
    return matrix[np.ix_(keep, keep)]


def riemannian_shares(C, X) -> tuple[float, np.ndarray]:
    """``delta(C, X)`` and the share ``1 - delta(C^(-c), X^(-c)) / delta(C, X)`` of each electrode."""
    full = airm_distance(C, X)
    if not full > 0:
        raise ValueError("C and X must differ")
    reduced = np.array([airm_distance(without_electrode(C, c), without_electrode(X, c)) for c in range(len(C))])
    return full, 1 - reduced / full


def power_change_db(C, X) -> np.ndarray:
    """Power change of each electrode in dB, ``10 log10(X_ii / C_ii)``."""
    return 10 * np.log10(np.diag(X) / np.diag(C))


def diagonal_share(C, X) -> float:
    """Share of the squared Frobenius norm of ``(X - C)_ij / sqrt(C_ii C_jj)`` on the diagonal.

    For a rank-one change, it is ``sum v~_i^4 / (sum v~_i^2)^2``.
    """
    scale = np.sqrt(np.diag(C))
    change = (X - C) / np.outer(scale, scale)
    total = float(np.sum(change ** 2))
    if not total > 0:
        raise ValueError("C and X must differ")
    return float(np.sum(np.diag(change) ** 2) / total)


def fixed_sign(vector) -> np.ndarray:
    """Unit vector with its largest absolute entry positive (``v`` and ``-v`` give the same ``v v^T``)."""
    vector = np.asarray(vector, dtype=float)
    vector = vector / np.linalg.norm(vector)
    return vector * np.sign(vector[np.argmax(np.abs(vector))])


def raw_pattern(C, u) -> np.ndarray:
    """Pattern ``v = C^1/2 u`` in the units of the electrodes, scaled to unit norm, sign fixed."""
    from pyriemann.geometry.base import sqrtm

    return fixed_sign(sqrtm(C) @ u)


def normalised_pattern(C, u) -> np.ndarray:
    """``v~ = v / sqrt(diag(C))`` with ``v = C^1/2 u``, scaled to unit norm, sign fixed."""
    return fixed_sign(raw_pattern(C, u) / np.sqrt(np.diag(C)))


def normalised_filter(C, u) -> np.ndarray:
    """``w~ = w / sqrt(diag(C^-1))`` with ``w = C^-1/2 u``, scaled to unit norm, sign fixed."""
    from pyriemann.geometry.base import invsqrtm

    precision = np.linalg.inv(C)
    return fixed_sign((invsqrtm(C) @ u) / np.sqrt(np.diag(precision)))


def closed_form_shares(C, u, sign: float, distance: float) -> np.ndarray:
    """Riemannian shares of the rank-one counterfactual from the closed form of the module docstring."""
    from pyriemann.geometry.base import invsqrtm

    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    filter_weights = invsqrtm(C) @ u
    f = filter_weights ** 2 / np.diag(np.linalg.inv(C))
    a = np.expm1(sign * distance)
    return 1 - np.abs(np.log1p(a * (1 - f))) / abs(np.log1p(a))


def spearman(first, second) -> float:
    """Spearman rank correlation of two electrode maps."""
    from scipy.stats import spearmanr

    return float(spearmanr(first, second).statistic)


def electrode_columns(prefix: str, channel_names, values) -> dict:
    """One column per electrode, ``<prefix>_<electrode>``."""
    if values is None:
        return {f"{prefix}_{name}": np.nan for name in channel_names}
    return {f"{prefix}_{name}": float(value) for name, value in zip(channel_names, values)}


def counterfactual_row(C, found: dict, budget: float, channel_names, *, axis=None, sign=None,
                       random_axis=None) -> dict:
    """Electrode maps of one search result ``found`` (keys ``success``, ``distance``, ``covariance``).

    ``axis`` and ``sign``: the rank-one axis ``u`` and its sign, for a rank-one
    ray (None for a full-rank direction). ``random_axis``: a random unit axis,
    whose patterns are the baseline of the pattern maps (rank-one rows only).
    A failed search gives NaN maps of the counterfactual (``riemannian_share``
    and ``power_change_db``), but the patterns of the axis are kept.

    Columns per electrode: ``riemannian_share_<electrode>``,
    ``power_change_db_<electrode>``, and for a rank-one ray
    ``pattern_<electrode>`` (normalised pattern ``v~``), ``raw_pattern_<electrode>``
    (``v``), ``filter_<electrode>`` (normalised filter ``w~``),
    ``random_pattern_<electrode>`` and ``random_raw_pattern_<electrode>``
    (the same patterns for the random axis). Columns per coordinate of the
    whitened space: ``whitened_axis_<k>`` (the axis ``u``) and
    ``random_whitened_axis_<k>`` (the random axis). Each pattern, filter and
    axis has unit norm and its largest absolute entry is positive.
    """
    rank_one = axis is not None
    row = {"success": bool(found["success"]), "budget": budget,
           "distance": float(found["distance"]) if found["success"] else np.nan}
    row["distance_ratio"] = row["distance"] / budget
    shares = power = pattern = filter_values = None
    row.update(counterfactual_distance=np.nan, diagonal_share=np.nan, spearman_riemannian_power=np.nan,
               eigenvalue_sign=float(sign) if rank_one else np.nan, power_factor=np.nan,
               spearman_riemannian_filter=np.nan, spearman_power_pattern=np.nan, closed_form_error=np.nan)
    if rank_one:
        pattern = normalised_pattern(C, axis)
        filter_values = normalised_filter(C, axis)
    if found["success"]:
        X = found["covariance"]
        full, shares = riemannian_shares(C, X)
        power = power_change_db(C, X)
        row.update(counterfactual_distance=full, diagonal_share=diagonal_share(C, X),
                   spearman_riemannian_power=spearman(shares, np.abs(power)))
        if rank_one:
            row.update(
                power_factor=float(np.exp(sign * row["distance"])),
                spearman_riemannian_filter=spearman(shares, filter_values ** 2),
                spearman_power_pattern=spearman(np.abs(power), pattern ** 2),
                closed_form_error=float(np.max(np.abs(
                    shares - closed_form_shares(C, axis, sign, row["distance"])))),
            )
    row.update(electrode_columns("riemannian_share", channel_names, shares))
    row.update(electrode_columns("power_change_db", channel_names, power))
    row.update(electrode_columns("pattern", channel_names, pattern))
    row.update(electrode_columns("filter", channel_names, filter_values))
    row.update(electrode_columns("raw_pattern", channel_names, raw_pattern(C, axis) if rank_one else None))
    has_random = random_axis is not None
    row.update(electrode_columns("random_pattern", channel_names,
                                 normalised_pattern(C, random_axis) if has_random else None))
    row.update(electrode_columns("random_raw_pattern", channel_names,
                                 raw_pattern(C, random_axis) if has_random else None))
    labels = axis_labels(len(C))
    row.update(electrode_columns("whitened_axis", labels, fixed_sign(axis) if rank_one else None))
    row.update(electrode_columns("random_whitened_axis", labels, fixed_sign(random_axis) if has_random else None))
    return row


def axis_labels(n_channels: int) -> list[str]:
    """Labels of the coordinates of a whitened axis (``01``, ``02``, ...): they are not electrodes."""
    return [f"{index + 1:02d}" for index in range(n_channels)]


def random_axis(seed: int, trial_index: int, n_channels: int) -> np.ndarray:
    """First random axis of `compare_rank_one_directions` for this trial (same generator and draw)."""
    rng = np.random.default_rng([seed, trial_index])
    axis = rng.standard_normal(n_channels)
    return axis / np.linalg.norm(axis)


def gradient_directions(gradient, reference=None) -> dict:
    """Directions of one trial: the full gradient, its strongest axis and, if given, the reference.

    The rank-one direction is ``lambda u u^T`` from `dominant_rank_one`, the
    matrix that the earlier jobs search, so the flip distances are the same.
    """
    from utilities.counterfactuals import dominant_rank_one

    eigenvalue, axis, S_rank_one = dominant_rank_one(gradient)
    directions = {}
    if reference is not None:
        directions["reference"] = {"S": reference}
    directions["gradient"] = {"S": gradient}
    directions["gradient_rank1"] = {"S": S_rank_one, "axis": axis, "sign": float(np.sign(eigenvalue))}
    return directions


def trial_rows(C, directions: dict, search, budget: float, channel_names, random_unit_axis) -> list[dict]:
    """One row per direction for one trial.

    ``directions``: name -> ``{"S": matrix}``, plus ``axis`` and ``sign`` for a
    rank-one direction (see `gradient_directions`). ``search(S)`` returns the
    search result on the ray of ``S`` within the budget.
    """
    rows = []
    for name, direction in directions.items():
        found = search(direction["S"])
        if DIRECTION_RANKS[name] == "one":
            row = counterfactual_row(C, found, budget, channel_names, axis=direction["axis"],
                                     sign=direction["sign"], random_axis=random_unit_axis)
        else:
            row = counterfactual_row(C, found, budget, channel_names)
        rows.append({"direction": name, "direction_rank": DIRECTION_RANKS[name], **row})
    return rows
