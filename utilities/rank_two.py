"""Rank-two counterfactuals of a binary classifier on SPD covariance matrices.

Terms used in this module:

- **Whitened coordinates.** The trial covariance C is mapped to the identity.
  A direction S is a symmetric matrix in this frame. The ray
  ``C(r) = C^1/2 exp(r S / ||S||) C^1/2`` is at AIRM distance r from C.
- **Margin gradient G.** The symmetric matrix that raises the margin the
  fastest, at C, in the whitened coordinates. The module does not compute G.
  The caller supplies it (see `mdm_margin_gradient` in
  `utilities/counterfactuals.py` and `spdnet_margin_gradient` in
  `utilities/spdnet_counterfactuals.py`).
- **Axes of G.** The eigen-decomposition ``G = sum_i lambda_i u_i u_i^T``. The
  axes are sorted by decreasing ``|lambda_i|``. The sign of ``lambda_i`` tells
  if the power of the virtual signal ``u_i`` goes up (positive) or down
  (negative).
- **Rank one.** The direction ``lambda_1 u_1 u_1^T`` (the strongest axis).
- **Rank two.** The direction ``D = lambda_1 u_1 u_1^T + lambda_2 u_2 u_2^T``,
  the part of G in the plane of its two strongest axes. The ray follows
  ``D / ||D||``. One virtual signal changes power by ``exp(lambda_1 r / ||D||)``
  and another one by ``exp(lambda_2 r / ||D||)``. The covariance change is
  of rank two.

The functions work with any model: the caller gives the gradients and a search
function that finds the first flip on a ray.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyriemann.geometry.distance import distance_riemann

from utilities.counterfactuals import _spd, pattern_and_filter, tangent_ray

RANK_TWO_DIRECTIONS = ("gradient", "first_axis", "second_axis", "rank_two")
_COMPUTATION_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError)


# ---------------------------------------------------------------------------
# 1. Axes and directions of a gradient
# ---------------------------------------------------------------------------

def signed_axes(gradient) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors of a symmetric matrix, by decreasing ``|eigenvalue|``.

    The eigenvectors are the columns of the second array. The sign of an
    eigenvector is arbitrary: ``u`` and ``-u`` give the same matrix ``u u^T``.
    """
    gradient = np.asarray(gradient, dtype=float)
    if gradient.ndim != 2 or gradient.shape[0] != gradient.shape[1] or gradient.shape[0] < 2:
        raise ValueError("expected a square matrix with at least two rows")
    if not np.allclose(gradient, gradient.T, rtol=1e-9, atol=1e-12 * max(1.0, np.abs(gradient).max())):
        raise ValueError("matrix must be symmetric")
    eigenvalues, vectors = np.linalg.eigh((gradient + gradient.T) / 2)
    order = np.argsort(np.abs(eigenvalues))[::-1]
    return eigenvalues[order], vectors[:, order]


def rank_two_directions(gradient) -> tuple[dict, dict]:
    """The four directions of the comparison, and the axes of the gradient.

    Directions (not normalised, the ray search normalises them):

    - ``gradient``: G, all axes;
    - ``first_axis``: ``lambda_1 u_1 u_1^T``, the rank-one direction;
    - ``second_axis``: ``lambda_2 u_2 u_2^T``, the second axis alone;
    - ``rank_two``: the sum of the two, with the signs and the weights of G.

    To first order, ``rank_two`` is the steepest direction for the margin among
    all symmetric directions of rank at most two (Eckart-Young theorem: the
    best rank-two approximation of G keeps its two strongest axes). The
    distance at which the margin changes sign is a different question, and
    this function does not answer it.

    Axes: ``eigenvalues`` (all, by decreasing magnitude), ``first_axis``,
    ``second_axis`` (unit vectors in the whitened coordinates).
    """
    gradient = np.asarray(gradient, dtype=float)
    eigenvalues, vectors = signed_axes(gradient)
    first = eigenvalues[0] * np.outer(vectors[:, 0], vectors[:, 0])
    second = eigenvalues[1] * np.outer(vectors[:, 1], vectors[:, 1])
    directions = {
        "gradient": (gradient + gradient.T) / 2,
        "first_axis": first,
        "second_axis": second,
        "rank_two": first + second,
    }
    axes = {"eigenvalues": eigenvalues, "first_axis": vectors[:, 0], "second_axis": vectors[:, 1]}
    return directions, axes


def rank_two_power_factors(eigenvalues, distance: float) -> tuple[float, float]:
    """Power factors of the two virtual signals along the rank-two ray.

    With ``D = lambda_1 u_1 u_1^T + lambda_2 u_2 u_2^T`` and the ray at
    distance ``r``, the power of the signal read by the filter of ``u_i`` is
    multiplied by ``exp(lambda_i r / ||D||)``. The two signals are
    uncorrelated in the trial.
    """
    first, second = float(eigenvalues[0]), float(eigenvalues[1])
    norm = float(np.hypot(first, second))
    if norm == 0:
        raise ValueError("the two strongest eigenvalues are zero")
    return float(np.exp(first * distance / norm)), float(np.exp(second * distance / norm))


def slopes_from_eigenvalues(eigenvalues) -> dict:
    """First-order slope of the margin along each direction, from the eigenvalues of G.

    The slope along D is ``<G, D> / ||D||``. For the four directions this gives
    ``||G||``, ``|lambda_1|``, ``|lambda_2|`` and ``sqrt(lambda_1^2 + lambda_2^2)``.
    The eigenvalues must be sorted by decreasing magnitude (see `signed_axes`).
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    first, second = float(eigenvalues[0]), float(eigenvalues[1])
    return {
        "gradient": float(np.linalg.norm(eigenvalues)),
        "first_axis": abs(first),
        "second_axis": abs(second),
        "rank_two": float(np.hypot(first, second)),
    }


def first_order_slopes(gradient) -> dict:
    """First-order slope of the margin along each direction: ``<G, D> / ||D||``.

    For the four directions this gives ``||G||``, ``|lambda_1|``,
    ``|lambda_2|`` and ``sqrt(lambda_1^2 + lambda_2^2)``.
    """
    eigenvalues, _ = signed_axes(gradient)
    return slopes_from_eigenvalues(eigenvalues)


# ---------------------------------------------------------------------------
# 2. Comparison of the directions on many trials
# ---------------------------------------------------------------------------

def compare_rank_two_directions(matrices, targets, budgets, gradients, search_function, *, trial_indices=None) -> list[dict]:
    """Flip distance of the four directions on each trial.

    ``matrices``, ``targets``, ``budgets`` and ``gradients`` are aligned lists,
    one item per trial. ``search_function(C, direction, target, budget)``
    returns a dictionary with ``success`` and ``distance``: the first flip on
    the ray of ``direction``, at most ``budget`` away. The function does not
    depend on the model.

    Each trial gives one row, also when a search fails. A failed search has
    ``<direction>_success = False`` and a NaN distance. A numerical error
    gives ``status = "error"`` and a message in ``error``, and the other
    trials continue. After an error, all four directions of the row have
    ``success = False`` and a NaN distance and margin, also the directions
    that were searched before the error.

    ``<direction>_margin`` is the margin of the model at the counterfactual
    that the search returns (NaN for a failed search or a search function
    that gives no margin). It is positive, and small when the bisection is
    tight.

    ``trial_indices`` has one item per trial. The function raises a
    ``ValueError`` if its length differs from the length of ``matrices``.
    """
    count = len(matrices)
    if not (len(targets) == len(budgets) == len(gradients) == count):
        raise ValueError("matrices, targets, budgets and gradients must have the same length")
    if trial_indices is None:
        trial_indices = range(count)
    elif len(trial_indices) != count:
        raise ValueError("trial_indices must have one item per trial")
    rows = []
    for position, trial_index in enumerate(trial_indices):
        row = {"trial_index": int(trial_index), "target": targets[position],
               "budget": float(budgets[position]), "status": "ok", "error": ""}
        for name in RANK_TWO_DIRECTIONS:
            row[f"{name}_success"], row[f"{name}_distance"], row[f"{name}_margin"] = False, np.nan, np.nan
        try:
            directions, axes = rank_two_directions(gradients[position])
            eigenvalues = axes["eigenvalues"]
            slopes = slopes_from_eigenvalues(eigenvalues)
            row.update(
                first_eigenvalue=float(eigenvalues[0]),
                second_eigenvalue=float(eigenvalues[1]),
                opposite_signs=bool(np.sign(eigenvalues[0]) != np.sign(eigenvalues[1])),
                spectral_gap=float((abs(eigenvalues[0]) - abs(eigenvalues[1])) / abs(eigenvalues[0])),
                rank_two_share=float(np.hypot(eigenvalues[0], eigenvalues[1]) / np.linalg.norm(eigenvalues)),
            )
            for name in RANK_TWO_DIRECTIONS:
                row[f"{name}_slope"] = slopes[name]
            for name, direction in directions.items():
                result = search_function(matrices[position], direction, targets[position], budgets[position])
                row[f"{name}_success"] = bool(result["success"])
                if result["success"]:
                    row[f"{name}_distance"] = float(result["distance"])
                    margin = result.get("margin")
                    row[f"{name}_margin"] = np.nan if margin is None else float(margin)
        except _COMPUTATION_ERRORS as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
            for name in RANK_TWO_DIRECTIONS:
                row[f"{name}_success"], row[f"{name}_distance"], row[f"{name}_margin"] = False, np.nan, np.nan
        rows.append(row)
    return rows


def ratio_with_failures(numerator, denominator) -> np.ndarray:
    """Ratio of two distance arrays, where NaN means a failed search (infinite distance).

    - finite / finite: the ratio;
    - infinite / finite: infinity;
    - finite / infinite: 0;
    - infinite / infinite: NaN (the ratio is undefined).
    """
    top = np.asarray(numerator, dtype=float)
    bottom = np.asarray(denominator, dtype=float)
    top = np.where(np.isnan(top), np.inf, top)
    bottom = np.where(np.isnan(bottom), np.inf, bottom)
    with np.errstate(invalid="ignore", divide="ignore"):
        return top / bottom


# ---------------------------------------------------------------------------
# 3. Signs and similarity with another axis
# ---------------------------------------------------------------------------

def match_reference_axis(gradient_axes, reference_axis, reference_eigenvalue) -> dict:
    """Which of the two strongest axes of a gradient resembles a reference axis.

    ``gradient_axes`` is the second item of `rank_two_directions`. The
    reference axis and its signed eigenvalue come, for example, from the
    strongest eigenpair of the MDM gradient (`dominant_rank_one`).

    ``cosine_first_axis`` and ``cosine_second_axis`` are the absolute cosines
    with the reference axis. ``cosine_plane`` is the cosine between the
    reference axis and the plane of the two axes. ``matching_axis`` is 1 or 2,
    the axis with the larger cosine. ``matching_axis_same_sign`` tells if this
    axis has the sign of the reference eigenvalue.
    """
    eigenvalues = gradient_axes["eigenvalues"]
    reference_axis = np.asarray(reference_axis, dtype=float)
    first = float(abs(gradient_axes["first_axis"] @ reference_axis))
    second = float(abs(gradient_axes["second_axis"] @ reference_axis))
    matching = 1 if first >= second else 2
    reference_sign = np.sign(reference_eigenvalue)
    return {
        "cosine_first_axis": first,
        "cosine_second_axis": second,
        "cosine_plane": float(np.hypot(first, second)),
        "matching_axis": matching,
        "matching_axis_same_sign": bool(np.sign(eigenvalues[matching - 1]) == reference_sign),
        "first_axis_same_sign": bool(np.sign(eigenvalues[0]) == reference_sign),
    }


# ---------------------------------------------------------------------------
# 4. Reading an axis on the electrodes
# ---------------------------------------------------------------------------

def normalised_profiles(C, axis) -> tuple[np.ndarray, np.ndarray]:
    """Pattern profile and filter profile of an axis: squared weights per electrode, sum 1.

    The pattern ``v = C^1/2 u`` shows where the virtual signal appears on the
    scalp. The filter ``w = C^-1/2 u`` reads this signal from the electrodes.
    A pattern is not the position of a source in the brain.
    """
    pattern, filter_weights = pattern_and_filter(C, axis)
    return pattern**2 / np.sum(pattern**2), filter_weights**2 / np.sum(filter_weights**2)


def top_electrodes(profile, channel_names, count: int = 4) -> tuple[list, float]:
    """Names of the heaviest electrodes of a profile and the share of weight they carry together."""
    profile = np.asarray(profile, dtype=float)
    order = np.argsort(profile)[::-1][:count]
    return [channel_names[i] for i in order], float(profile[order].sum())


# ---------------------------------------------------------------------------
# 5. Checks of a counterfactual
# ---------------------------------------------------------------------------

def axis_profiles(C, axes: dict) -> dict:
    """Pattern profile and filter profile of each axis.

    `axes` maps a name to `(eigenvalue, axis)`. The result maps the same name
    to `(eigenvalue, pattern_profile, filter_profile)`. A profile has one
    non-negative weight per electrode and its sum is 1.
    """
    profiles = {}
    for name, (eigenvalue, axis) in axes.items():
        pattern_profile, filter_profile = normalised_profiles(C, axis)
        profiles[name] = (eigenvalue, pattern_profile, filter_profile)
    return profiles


def reading_table(profiles: dict, channel_names, count: int = 4) -> pd.DataFrame:
    """Heaviest electrodes of the pattern and of the filter of each axis.

    `profiles` is the result of `axis_profiles`. The column `puissance` tells
    whether the power of the virtual signal rises or falls (sign of the
    eigenvalue of the axis).
    """
    rows = []
    for name, (eigenvalue, pattern_profile, filter_profile) in profiles.items():
        power = "augmente" if eigenvalue > 0 else "diminue"
        for kind, profile in (("motif", pattern_profile), ("filtre", filter_profile)):
            names, share = top_electrodes(profile, channel_names, count)
            rows.append({
                "axe": name,
                "puissance": power,
                "vecteur": kind,
                "électrodes principales": ", ".join(names),
                "poids (%)": round(100 * share),
            })
    return pd.DataFrame(rows).set_index(["axe", "vecteur"])


def verify_counterfactual(
    C, counterfactual, target, predict_function, *, budget: float, expected_rank: int,
    reported_distance: float, tolerance: float = 1e-6,
) -> dict:
    """Check a counterfactual after the ray search.

    The SPD, rank and distance checks use computations that the ray search does
    not use. ``predict_function(matrix)`` returns the predicted class of one
    matrix. The ``flipped`` check is independent only if the caller builds this
    function from another code path than the search (for example the original
    float32 network). With the model and the matrix of the search, it only
    confirms the search.

    Checks, each a boolean in the result:

    - ``spd``: the smallest eigenvalue is positive;
    - ``flipped``: the model predicts ``target``;
    - ``rank_ok``: the change ``counterfactual - C`` has at most ``expected_rank``
      singular values above ``1e-10 ||C||``;
    - ``within_budget``: the AIRM distance is at most ``budget + 2 tolerance``;
    - ``distance_ok``: the AIRM distance differs from ``reported_distance`` by at
      most ``tolerance``.

    ``airm_distance`` and ``change_rank`` give the measured values. ``passed``
    is the conjunction of the five checks.
    """
    C = _spd(C)
    counterfactual = np.asarray(counterfactual, dtype=float)
    smallest = float(np.linalg.eigvalsh((counterfactual + counterfactual.T) / 2).min())
    spd = bool(np.isfinite(smallest) and smallest > 0)
    result = {"spd": spd, "flipped": False, "rank_ok": False, "within_budget": False,
              "distance_ok": False, "airm_distance": np.nan, "change_rank": -1}
    if spd:
        rank_tolerance = 1e-10 * np.linalg.norm(C, 2)
        change_rank = int(np.linalg.matrix_rank(counterfactual - C, tol=rank_tolerance))
        airm_distance = float(distance_riemann(C, counterfactual))
        result.update(
            flipped=bool(predict_function(counterfactual) == target),
            rank_ok=change_rank <= expected_rank,
            within_budget=bool(airm_distance <= budget + 2 * tolerance),
            distance_ok=bool(abs(airm_distance - reported_distance) <= tolerance),
            airm_distance=airm_distance, change_rank=change_rank,
        )
    result["passed"] = bool(result["spd"] and result["flipped"] and result["rank_ok"]
                            and result["within_budget"] and result["distance_ok"])
    return result


def check_direction(
    table, matrices, targets, gradients, name, predict_function, *, expected_rank: int, tolerance: float
) -> dict:
    """Rebuild and verify every counterfactual of one direction (see `verify_counterfactual`).

    `table` is the `DataFrame` of `compare_rank_two_directions`. A counterfactual
    is rebuilt on the ray of the direction `name`, at the distance found by the
    search. The result has the keys `flipped` (positions of the trials that
    flip), `rebuilt` (their counterfactual matrices), `n_independent_ok` (SPD,
    rank, budget and distance checks), `n_same_path_ok` (prediction check, which
    follows the path of the search), `max_rank`, `max_distance_gap`, `failed`
    (indices of the trials that fail a check) and `margins` (final margins).
    """
    flipped = np.flatnonzero(table[f"{name}_success"].to_numpy())
    distances = table[f"{name}_distance"].to_numpy()
    budgets = table["budget"].to_numpy()
    trial_ids = table["trial_index"].to_numpy()
    rebuilt = []
    n_independent_ok = 0
    n_same_path_ok = 0
    max_rank = 0
    max_distance_gap = 0.0
    failed = []
    for position in flipped:
        reported_distance = float(distances[position])
        directions, _ = rank_two_directions(gradients[position])
        counterfactual = tangent_ray(matrices[position], directions[name], reported_distance)
        rebuilt.append(counterfactual)
        result = verify_counterfactual(
            matrices[position], counterfactual, targets[position], predict_function,
            budget=float(budgets[position]), expected_rank=expected_rank,
            reported_distance=reported_distance, tolerance=tolerance,
        )
        independent_checks = [
            result["spd"], result["rank_ok"], result["within_budget"], result["distance_ok"],
        ]
        n_independent_ok += int(all(independent_checks))
        n_same_path_ok += int(result["flipped"])
        max_rank = max(max_rank, result["change_rank"])
        max_distance_gap = max(max_distance_gap, abs(result["airm_distance"] - reported_distance))
        if not result["passed"]:
            failed.append(int(trial_ids[position]))
    return {
        "flipped": flipped,
        "rebuilt": rebuilt,
        "n_independent_ok": n_independent_ok,
        "n_same_path_ok": n_same_path_ok,
        "max_rank": max_rank,
        "max_distance_gap": max_distance_gap,
        "failed": failed,
        "margins": table[f"{name}_margin"].to_numpy()[flipped],
    }
