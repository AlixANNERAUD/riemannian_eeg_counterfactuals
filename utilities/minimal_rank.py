"""Minimal-rank counterfactuals: how many rank-one components a counterfactual needs.

Terms used in this module:

- **Whitened coordinates.** The trial covariance C is mapped to the identity.
  A direction S is a symmetric matrix in this frame. The ray
  ``C(r) = C^1/2 exp(r S / ||S||) C^1/2`` is at AIRM distance r from C
  (`tangent_ray` in `utilities/counterfactuals.py`).
- **Margin.** A function of a covariance matrix that is positive when the
  model predicts the target class. A counterfactual must have a margin above
  a minimum margin kappa (0 by default). The caller supplies the margin as a
  function of a stack of matrices, so the module does not depend on the model.
- **Rank-one components.** The eigen-decomposition
  ``S = sum_i lambda_i u_i u_i^T`` of a symmetric direction, with the signs
  of the eigenvalues kept (no singular value decomposition). Each component
  changes the power of one virtual signal: up for a positive eigenvalue, down
  for a negative one.
- **Truncation.** ``S_k = sum_{i in first k of an order} lambda_i u_i u_i^T``:
  the direction made of k components. The change ``C(r) - C`` along its ray
  has rank k.
- **Orders.** By magnitude (decreasing ``|lambda_i|``), or by first-order
  contribution to the margin ``lambda_i u_i^T G u_i``, with G the margin
  gradient at C (decreasing, so components that lower the margin come last).
  The contributions add up to ``<S, G>``, the first-order change of the margin
  along S.
- **Smallest flipping rank.** The smallest k such that the ray of ``S_k``
  reaches a margin above kappa within a distance limit.
"""

from __future__ import annotations

import math

import numpy as np
from pyriemann.geometry.base import sqrtm

from utilities.counterfactuals import _spd, _symmetric, tangent_ray, whitened_log

EFFECTIVE_RANK_THRESHOLD = 0.01


# ---------------------------------------------------------------------------
# 1. Components and truncations of a direction
# ---------------------------------------------------------------------------

def symmetric_components(direction) -> tuple[np.ndarray, np.ndarray]:
    """Signed eigenvalues and eigenvectors (columns) of a symmetric matrix, in the order of `numpy.linalg.eigh`."""
    direction = _symmetric(direction)
    return np.linalg.eigh(direction)


def magnitude_order(eigenvalues) -> np.ndarray:
    """Indices of the components by decreasing ``|eigenvalue|`` (stable for ties)."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    return np.argsort(-np.abs(eigenvalues), kind="stable")


def contributions(eigenvalues, vectors, gradient) -> np.ndarray:
    """First-order contribution of each component to the margin: ``lambda_i u_i^T G u_i``.

    Their sum is ``<S, G>``, the first-order change of the margin for the step S.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    gradient = _symmetric(gradient)
    if vectors.shape != gradient.shape or eigenvalues.shape != (gradient.shape[0],):
        raise ValueError("eigenvalues, vectors and gradient must have matching shapes")
    return eigenvalues * np.einsum("ij,ik,kj->j", vectors, gradient, vectors)


def contribution_order(eigenvalues, vectors, gradient) -> np.ndarray:
    """Indices of the components by decreasing first-order contribution (stable for ties)."""
    return np.argsort(-contributions(eigenvalues, vectors, gradient), kind="stable")


def truncated_direction(eigenvalues, vectors, order, rank: int) -> np.ndarray:
    """``S_k``: the sum of the first ``rank`` components of ``order``, with their signs and weights."""
    order = np.asarray(order)
    if not 1 <= rank <= len(order):
        raise ValueError("rank must be between 1 and the number of components")
    kept = order[:rank]
    selected = np.asarray(vectors, dtype=float)[:, kept]
    return _symmetric((selected * np.asarray(eigenvalues, dtype=float)[kept]) @ selected.T)


def effective_ranks(eigenvalues, threshold: float = EFFECTIVE_RANK_THRESHOLD) -> dict:
    """Three summaries of how many components carry a direction.

    - ``entropy``: ``exp(-sum p_i log p_i)`` with ``p_i = lambda_i^2 / sum lambda^2``
      (1 for one component, n for n equal components);
    - ``threshold``: number of components with ``|lambda_i| > threshold |lambda_1|``;
    - ``first_share``: ``|lambda_1| / ||lambda||``, the share of the length on the
      strongest component.
    """
    magnitudes = np.sort(np.abs(np.asarray(eigenvalues, dtype=float)))[::-1]
    energy = magnitudes**2
    total = float(energy.sum())
    if total == 0:
        raise ValueError("a zero direction has no components")
    shares = energy[energy > 0] / total
    return {
        "entropy": float(np.exp(-np.sum(shares * np.log(shares)))),
        "threshold": int(np.sum(magnitudes > threshold * magnitudes[0])),
        "first_share": float(magnitudes[0] / math.sqrt(total)),
    }


# ---------------------------------------------------------------------------
# 2. First crossing of a minimum margin along a ray
# ---------------------------------------------------------------------------

def ray_grid(budget: float, grid_size: int = 65, budget_multiplier: int = 1) -> np.ndarray:
    """Grid distances of a search up to ``budget_multiplier`` times the budget.

    The step is ``budget / (grid_size - 1)`` for every multiplier, so the grid
    of the 1x budget is a subset of every larger grid. The point at the budget
    is set to ``budget`` exactly, as `numpy.linspace` does in the 1x search of
    `search_target_on_ray`. The first point is the first step (0 is excluded).
    """
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("budget must be finite and positive")
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    if not isinstance(budget_multiplier, (int, np.integer)) or budget_multiplier < 1:
        raise ValueError("budget_multiplier must be a positive integer")
    intervals = grid_size - 1
    grid = np.arange(1, intervals * budget_multiplier + 1) * (budget / intervals)
    grid[intervals - 1] = budget
    return grid


def first_crossing(margin_function, C, S, grid, *, minimum_margin: float = 0.0, tolerance: float = 1e-6,
                   chunk: int = 64) -> dict:
    """First point of the ray of ``S`` with a margin above ``minimum_margin``.

    ``margin_function(matrices)`` returns the margins of a stack of matrices.
    The grid points are evaluated in chunks of ``chunk`` points, in order, and
    the search stops at the first chunk with a crossing. Between the first
    grid point above the minimum margin and the point before it (or 0), a
    bisection reduces the bracket to ``tolerance``. For ``minimum_margin = 0``
    and the 65-point grid of the budget, this is the search of
    `search_target_on_ray` (MDM) and `search_target_on_ray_spdnet`.

    Returns ``success``, ``distance`` (the upper end of the final bracket),
    ``margin``, ``covariance`` and ``evaluations``. A crossing that starts and
    ends between two grid points is not found.
    """
    C = _spd(C)
    tangent_ray(C, S, 0)  # checks S
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.all(np.diff(grid) > 0) or grid[0] <= 0:
        raise ValueError("grid must be increasing and positive")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    initial = float(np.asarray(margin_function(C[None]), dtype=float)[0])
    if initial > minimum_margin:
        raise ValueError("the trial already has a margin above the minimum margin")
    evaluations = 0
    for start in range(0, len(grid), chunk):
        distances = grid[start:start + chunk]
        points = np.stack([tangent_ray(C, S, r) for r in distances])
        margins = np.asarray(margin_function(points), dtype=float)
        evaluations += len(distances)
        hits = np.flatnonzero(margins > minimum_margin)
        if not len(hits):
            continue
        position = start + int(hits[0])
        lower = 0.0 if position == 0 else float(grid[position - 1])
        upper = float(grid[position])
        candidate, margin = points[hits[0]], float(margins[hits[0]])
        while upper - lower > tolerance:
            middle = (lower + upper) / 2
            if middle in (lower, upper):
                break
            middle_C = tangent_ray(C, S, middle)
            middle_margin = float(np.asarray(margin_function(middle_C[None]), dtype=float)[0])
            evaluations += 1
            if middle_margin > minimum_margin:
                upper, candidate, margin = middle, middle_C, middle_margin
            else:
                lower = middle
        return {"success": True, "distance": upper, "margin": margin, "covariance": candidate,
                "evaluations": evaluations}
    return {"success": False, "distance": np.nan, "margin": np.nan, "covariance": None,
            "evaluations": evaluations}


def smallest_rank(distances, limit: float = np.inf) -> float:
    """Smallest k (1-based) whose distance is at most ``limit``; NaN if none.

    ``distances[k - 1]`` is the flip distance of the truncation to k
    components, NaN for a failed search.
    """
    distances = np.asarray(distances, dtype=float)
    hits = np.flatnonzero(np.isfinite(distances) & (distances <= limit))
    return float(hits[0] + 1) if len(hits) else np.nan


def smallest_rank_near_full(distances, ratio: float) -> float:
    """Smallest k whose distance is at most ``ratio`` times the distance of the last truncation.

    NaN if the last truncation (all components) has no finite distance.
    """
    distances = np.asarray(distances, dtype=float)
    full = distances[-1]
    if not np.isfinite(full):
        return np.nan
    return smallest_rank(distances, ratio * full)


# ---------------------------------------------------------------------------
# 3. Iterative full-rank counterfactual (Riemannian ascent of the margin)
# ---------------------------------------------------------------------------

def margin_ascent(margin_function, gradient_function, C, *, step: float, max_steps: int,
                  minimum_margin: float = 0.0, tolerance: float = 1e-6) -> dict:
    """Full-rank counterfactual by Riemannian gradient ascent of the margin.

    At the current point X_t, ``gradient_function(X_t)`` returns the margin
    gradient in the whitened coordinates of X_t (the Riemannian gradient for
    the AIRM metric). The next point is ``tangent_ray(X_t, G_t, step)``: a step
    of AIRM length ``step`` along the normalised gradient. The search stops at
    the first point with a margin above ``minimum_margin``, and a bisection on
    the last step (to ``tolerance``) finds the first crossing on this step.

    There is no ball around C (unlike projected gradient descent with a fixed
    radius): the step count is the only limit. The result is the end point of
    a discretised steepest-ascent curve. It is not the closest counterfactual
    in general.

    Returns ``success``, ``covariance``, ``distance`` (AIRM distance from C to
    the end point, the norm of ``whitened_log(C, end point)``),
    ``path_length`` (sum of the step lengths), ``steps`` and ``margin``.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    start = _spd(C)
    if float(np.asarray(margin_function(start[None]), dtype=float)[0]) > minimum_margin:
        raise ValueError("the trial already has a margin above the minimum margin")
    current = start
    for count in range(1, max_steps + 1):
        gradient = gradient_function(current)
        if not np.linalg.norm(gradient) > 0:
            raise ValueError("the margin gradient is zero")
        following = tangent_ray(current, gradient, step)
        margin = float(np.asarray(margin_function(following[None]), dtype=float)[0])
        if margin > minimum_margin:
            lower, upper = 0.0, step
            while upper - lower > tolerance:
                middle = (lower + upper) / 2
                if middle in (lower, upper):
                    break
                candidate = tangent_ray(current, gradient, middle)
                candidate_margin = float(np.asarray(margin_function(candidate[None]), dtype=float)[0])
                if candidate_margin > minimum_margin:
                    upper, following, margin = middle, candidate, candidate_margin
                else:
                    lower = middle
            return {
                "success": True, "covariance": following, "steps": count, "margin": margin,
                "distance": float(np.linalg.norm(whitened_log(start, following))),
                "path_length": (count - 1) * step + upper,
            }
        current = following
    return {"success": False, "covariance": None, "steps": max_steps, "margin": np.nan,
            "distance": np.nan, "path_length": np.nan}


# ---------------------------------------------------------------------------
# 4. Reconstruction of a truncated counterfactual without a matrix exponential
# ---------------------------------------------------------------------------

def rebuild_on_ray(C, eigenvalues, vectors, distance: float) -> np.ndarray:
    """Point at AIRM distance ``distance`` on the ray of ``sum_i lambda_i u_i u_i^T``.

    The axes ``u_i`` (columns of ``vectors``) must be orthonormal. Then
    ``exp(r S / ||S||) = I + sum_i (exp(r lambda_i / ||lambda||) - 1) u_i u_i^T``,
    and the point is ``C + sum_i (exp(r lambda_i / ||lambda||) - 1) v_i v_i^T``
    with the patterns ``v_i = C^1/2 u_i``. This formula uses no matrix
    exponential, so it checks `tangent_ray` by another computation.
    """
    C = _spd(C)
    eigenvalues = np.atleast_1d(np.asarray(eigenvalues, dtype=float))
    vectors = np.asarray(vectors, dtype=float).reshape(len(C), len(eigenvalues))
    if not np.allclose(vectors.T @ vectors, np.eye(len(eigenvalues)), atol=1e-8):
        raise ValueError("the axes must be orthonormal")
    norm = float(np.linalg.norm(eigenvalues))
    if norm == 0:
        raise ValueError("the direction is zero")
    patterns = sqrtm(C) @ vectors
    factors = np.expm1(distance * eigenvalues / norm)
    matrix = C + (patterns * factors) @ patterns.T
    return (matrix + matrix.T) / 2
