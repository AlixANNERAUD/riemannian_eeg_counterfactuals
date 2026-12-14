"""Rank-one axis optimisation on the unit sphere for a frozen binary SPDNet.

Port of `utilities/rank_one_optimization.py` (MDM) to the SPDNet margin of
`utilities/spdnet_counterfactuals.py`. The notation is the same:

- ``u``: unit vector of R^n (a point of the unit sphere), in the whitened
  coordinates of the trial ``C``;
- ``sign`` (s): +1 or -1;
- rank-one ray: C(r) = C^1/2 exp(s r u uᵀ) C^1/2 = C + (e^{s r} - 1) v vᵀ,
  with the pattern v = C^1/2 u. The parameter ``r`` is the AIRM distance to C;
- flip distance r*(u): first ``r`` of the ray, inside the budget, where the
  margin logit(target) - logit(other class) is larger than ``minimum_margin``.

Differences with the MDM module:

- The margin has no closed form. Each evaluation is a forward pass of the
  network on C(r). The grid of the search is evaluated in one batch.
- The final bracket of the search is refined with batches of
  ``refinement_points`` equally spaced points instead of a bisection. Each
  batch makes the bracket ``refinement_points + 1`` times smaller. The result
  obeys the same rule: the upper end of the final bracket, where the margin is
  above ``minimum_margin``, with a bracket width of at most ``tolerance``.
- The partial derivatives dm/du and dm/dr come from PyTorch automatic
  differentiation of u, r -> margin(C + expm1(s r) (C^1/2 u)(C^1/2 u)ᵀ).

The gradient of r* comes from the implicit function theorem, as for the MDM:
dr*/du = -(dm/du) / (dm/dr), valid when dm/dr > 0. The descent loop is
`descend_on_sphere`, shared with the MDM.

The ReEig layer of the network is not differentiable where an eigenvalue
equals its threshold. The derivatives are only one-sided there. The problem
is not convex: the result is a local minimum at best.
"""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import sqrtm

from utilities.counterfactuals import _check_search_settings, _spd, dominant_rank_one, tangent_ray
from utilities.rank_one_optimization import (
    _check_sign,
    _check_unit_vector,
    descend_on_sphere,
    project_on_sphere_tangent,
)
from utilities.spdnet_counterfactuals import spdnet_margin_gradient


def _torch():
    import torch
    return torch


class SpdnetRankOneProblem:
    """Margin of a frozen two-output SPDNet along the rank-one rays of one trial."""

    def __init__(self, model, C, target: int):
        torch = _torch()
        if target not in (0, 1):
            raise ValueError("target must be 0 or 1")
        self.model = model
        self.C = _spd(C)
        self.target = int(target)
        self.dtype = next(model.parameters()).dtype
        self.root = sqrtm(self.C)
        self._C = torch.as_tensor(self.C, dtype=self.dtype)
        self._root = torch.as_tensor(self.root, dtype=self.dtype)

    def _margin_of_logits(self, logits):
        if logits.shape[-1] != 2:
            raise ValueError("this prototype requires exactly two outputs")
        return logits[..., self.target] - logits[..., 1 - self.target]

    def margins(self, u, sign, distances) -> np.ndarray:
        """Margin at C(r) for each ``r`` of ``distances`` (one batch through the network)."""
        torch = _torch()
        u = _check_unit_vector(u, len(self.C))
        sign = _check_sign(sign)
        distances = np.atleast_1d(np.asarray(distances, dtype=float))
        v = self.root @ u
        scales = np.expm1(sign * distances)
        batch = self.C[None] + scales[:, None, None] * np.outer(v, v)[None]
        batch = (batch + np.swapaxes(batch, 1, 2)) / 2
        with torch.no_grad():
            logits = self.model(torch.as_tensor(batch, dtype=self.dtype))
        return self._margin_of_logits(logits).double().numpy()

    def margin_derivatives(self, u, sign, distance) -> tuple[float, np.ndarray, float]:
        """Margin, dm/du (Euclidean gradient in R^n) and dm/dr at C(r), by automatic differentiation.

        The margin depends on ``u`` only through u uᵀ. Only the projection
        (I - u uᵀ) dm/du is a move on the sphere.
        """
        torch = _torch()
        u = _check_unit_vector(u, len(self.C))
        sign = _check_sign(sign)
        u_tensor = torch.as_tensor(u, dtype=self.dtype).requires_grad_(True)
        r_tensor = torch.tensor(float(distance), dtype=self.dtype, requires_grad=True)
        v = self._root @ u_tensor
        matrix = self._C + torch.expm1(sign * r_tensor) * torch.outer(v, v)
        margin = self._margin_of_logits(self.model(((matrix + matrix.T) / 2)[None])[0])
        margin.backward()
        return float(margin.item()), u_tensor.grad.double().numpy(), float(r_tensor.grad.item())


def spdnet_gradient_axis(model, C, target: int) -> tuple[np.ndarray, float]:
    """Axis ``u`` and sign ``s`` of the ``gradient_rank1`` direction of notebook 07."""
    eigenvalue, u, _ = dominant_rank_one(spdnet_margin_gradient(model, C, target))
    return u, float(np.sign(eigenvalue))


def batched_first_flip_on_ray(
    margins_at, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
    refinement_points: int = 16,
) -> dict:
    """First point of a ray where the margin is above ``minimum_margin``, with batched evaluations.

    ``margins_at(distances)`` returns the margin at each distance of an array
    (one batch through the network). Grid of ``grid_size`` points between 0
    and ``max_distance`` (the budget), first grid point above
    ``minimum_margin``, then batched refinement of the bracket until its width
    is at most ``tolerance``. Returns ``success``, ``distance`` (upper end of
    the final bracket), ``margin``, ``bracket_width`` and ``evaluations``
    (number of margins computed). A failure returns ``distance = inf``. Used
    for rank one (`spdnet_rank_one_flip_distance`) and rank two
    (`utilities/spdnet_rank_two_optimization.py`).
    """
    _check_search_settings(grid_size, tolerance)
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    if not np.isfinite(minimum_margin) or minimum_margin < 0:
        raise ValueError("minimum_margin must be finite and non-negative")
    if not isinstance(refinement_points, (int, np.integer)) or refinement_points < 1:
        raise ValueError("refinement_points must be a positive integer")
    if margins_at([0.0])[0] > minimum_margin:
        raise ValueError("the trial already reaches the minimum margin")

    grid = np.linspace(0, max_distance, grid_size)[1:]
    margins = margins_at(grid)
    evaluations = 1 + len(grid)
    hits = np.flatnonzero(margins > minimum_margin)
    if not len(hits):
        return {"success": False, "distance": np.inf, "margin": None,
                "bracket_width": None, "evaluations": evaluations}
    first = int(hits[0])
    lower = 0.0 if first == 0 else float(grid[first - 1])
    upper, margin = float(grid[first]), float(margins[first])
    while upper - lower > tolerance:
        points = np.linspace(lower, upper, refinement_points + 2)[1:-1]
        points = points[(points > lower) & (points < upper)]
        if not len(points):
            break  # floating-point resolution reached
        values = margins_at(points)
        evaluations += len(points)
        hits = np.flatnonzero(values > minimum_margin)
        if len(hits):
            index = int(hits[0])
            lower = lower if index == 0 else float(points[index - 1])
            upper, margin = float(points[index]), float(values[index])
        else:
            lower = float(points[-1])
    return {"success": True, "distance": upper, "margin": margin,
            "bracket_width": upper - lower, "evaluations": evaluations}


def spdnet_rank_one_flip_distance(
    problem: SpdnetRankOneProblem, u, sign, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
    refinement_points: int = 16,
) -> dict:
    """First point of the ray s·u·uᵀ where the margin is above ``minimum_margin``.

    See `batched_first_flip_on_ray` for the search and the result.
    """
    return batched_first_flip_on_ray(
        lambda distances: problem.margins(u, sign, distances), max_distance,
        grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
        refinement_points=refinement_points,
    )


def spdnet_flip_distance_gradient(problem: SpdnetRankOneProblem, u, sign, distance) -> tuple[np.ndarray, float]:
    """Riemannian gradient of r*(u) on the sphere (implicit function theorem).

    Returns ``(gradient, dm/dr)`` with
    ``gradient = (I - u uᵀ) (-(dm/du) / (dm/dr))``. If dm/dr <= 0, the
    formula does not apply and the gradient is ``None``.
    """
    u = _check_unit_vector(u, len(problem.C))
    _, gradient_u, derivative_r = problem.margin_derivatives(u, sign, distance)
    if not derivative_r > 0:
        return None, derivative_r
    return project_on_sphere_tangent(u, -gradient_u / derivative_r), derivative_r


def optimize_spdnet_rank_one_direction(
    model, C, target: int, max_distance: float, *,
    initial_u=None, initial_sign=None, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
    refinement_points: int = 16,
) -> dict:
    """Axis ``u`` (fixed sign) whose rank-one ray flips the SPDNet first.

    Same rules and same result keys as `optimize_rank_one_direction` (MDM).
    The start is the gradient axis (`spdnet_gradient_axis`) when
    ``initial_u`` is not given. A step is accepted only if r* decreases, so
    the result is never worse than the start.
    """
    problem = SpdnetRankOneProblem(model, C, target)
    if initial_u is None:
        initial_u, default_sign = spdnet_gradient_axis(model, problem.C, target)
        if initial_sign is None:
            initial_sign = default_sign
    if initial_sign is None:
        raise ValueError("initial_sign is required when initial_u is given")
    u = _check_unit_vector(initial_u, len(problem.C))
    sign = _check_sign(initial_sign)
    search = dict(grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
                  refinement_points=refinement_points)
    return descend_on_sphere(
        lambda axis: spdnet_rank_one_flip_distance(problem, axis, sign, max_distance, **search),
        lambda axis, distance: spdnet_flip_distance_gradient(problem, axis, sign, distance),
        u, sign, max_iterations=max_iterations, initial_step=initial_step, max_step=max_step,
        max_halvings=max_halvings, armijo=armijo, gradient_tolerance=gradient_tolerance,
    )


def spdnet_rank_one_counterfactual(C, u, sign, distance) -> np.ndarray:
    """Covariance C(r) = C^1/2 exp(s r u uᵀ) C^1/2, computed again with `tangent_ray`."""
    u = np.asarray(u, dtype=float)
    return tangent_ray(C, _check_sign(sign) * np.outer(u, u), distance)
