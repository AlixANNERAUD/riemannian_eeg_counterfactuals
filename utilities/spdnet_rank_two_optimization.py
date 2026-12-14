"""Rank-two direction optimisation for a frozen binary SPDNet.

Port of `utilities/rank_two_optimization.py` (MDM) to the SPDNet margin
logit(target) - logit(other class). The notation is the same:

- ``U``: n x 2 matrix with orthonormal columns (a point of St(n, 2)), in the
  whitened coordinates of the trial ``C``;
- ``angle`` (theta): the eigenvalues of the direction are cos(theta) and sin(theta);
- rank-two ray: C(r) = C + V diag(e^{r cos theta} - 1, e^{r sin theta} - 1) Vᵀ,
  with the patterns V = C^1/2 U. This is C^1/2 exp(r S) C^1/2 with
  S = U diag(cos theta, sin theta) Uᵀ, at AIRM distance r from C.

Differences with the MDM module:

- Each margin is a forward pass of the network. The search evaluates the
  grid in one batch and refines the bracket with batches
  (`batched_first_flip_on_ray`, as for rank one).
- The partial derivatives dm/dU, dm/dtheta and dm/dr come from PyTorch
  automatic differentiation of (U, theta, r) -> margin(C(r)).

The gradient of r* (implicit function theorem), the Stiefel projection, the
polar retraction and the descent loop are those of the MDM module. The ReEig
layer of the network is not differentiable where an eigenvalue equals its
threshold. The derivatives are only one-sided there. The problem is not
convex: the result is a local minimum at best.
"""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import sqrtm

from utilities.counterfactuals import _spd
from utilities.rank_two_optimization import (
    check_angle,
    angle_eigenvalues,
    check_stiefel_point,
    descend_on_rank_two,
    gradient_plane,
    implicit_gradient,
)
from utilities.spdnet_rank_one_optimization import batched_first_flip_on_ray


def _torch():
    import torch
    return torch


class SpdnetRankTwoProblem:
    """Margin of a frozen two-output SPDNet along the rank-two rays of one trial."""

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

    def margins(self, U, angle, distances) -> np.ndarray:
        """Margin at C(r) for each ``r`` of ``distances`` (one batch through the network)."""
        torch = _torch()
        U = check_stiefel_point(U, len(self.C))
        eigenvalues = angle_eigenvalues(angle)
        distances = np.atleast_1d(np.asarray(distances, dtype=float))
        V = self.root @ U
        scales = np.expm1(distances[:, None] * eigenvalues[None, :])
        changes = np.einsum("ik,bk,jk->bij", V, scales, V)
        batch = self.C[None] + changes
        batch = (batch + np.swapaxes(batch, 1, 2)) / 2
        with torch.no_grad():
            logits = self.model(torch.as_tensor(batch, dtype=self.dtype))
        return self._margin_of_logits(logits).double().numpy()

    def margin_derivatives(self, U, angle, distance) -> dict:
        """Margin, dm/dU (Euclidean, n x 2), dm/dtheta and dm/dr at C(r), by automatic differentiation.

        The keys are those of `rank_two_ray_margin_derivatives` (MDM).
        """
        torch = _torch()
        U = check_stiefel_point(U, len(self.C))
        angle = check_angle(angle)
        U_tensor = torch.as_tensor(U, dtype=self.dtype).clone().requires_grad_(True)
        angle_tensor = torch.tensor(angle, dtype=self.dtype, requires_grad=True)
        distance_tensor = torch.tensor(float(distance), dtype=self.dtype, requires_grad=True)
        eigenvalues = torch.stack([torch.cos(angle_tensor), torch.sin(angle_tensor)])
        V = self._root @ U_tensor
        scales = torch.expm1(distance_tensor * eigenvalues)
        matrix = self._C + (V * scales) @ V.T
        margin = self._margin_of_logits(self.model(((matrix + matrix.T) / 2)[None])[0])
        margin.backward()
        return {
            "margin": float(margin.item()),
            "gradient_U": U_tensor.grad.double().numpy(),
            "derivative_angle": float(angle_tensor.grad.item()),
            "derivative_distance": float(distance_tensor.grad.item()),
        }


def spdnet_gradient_plane(model, C, target: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Start point of the SPDNet: `gradient_plane` of `spdnet_margin_gradient`."""
    from utilities.spdnet_counterfactuals import spdnet_margin_gradient

    return gradient_plane(spdnet_margin_gradient(model, C, target))


def spdnet_rank_two_flip_distance(
    problem: SpdnetRankTwoProblem, U, angle, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
    refinement_points: int = 16,
) -> dict:
    """First point of the ray of S(U, theta) where the margin is above ``minimum_margin``.

    See `batched_first_flip_on_ray` for the search and the result.
    """
    U = check_stiefel_point(U, len(problem.C))
    angle = check_angle(angle)
    return batched_first_flip_on_ray(
        lambda distances: problem.margins(U, angle, distances), max_distance,
        grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
        refinement_points=refinement_points,
    )


def spdnet_rank_two_flip_distance_gradient(problem: SpdnetRankTwoProblem, U, angle, distance) -> tuple:
    """Riemannian gradient of r*(U, theta) on St(n, 2) x R (see `implicit_gradient`)."""
    U = check_stiefel_point(U, len(problem.C))
    derivatives = problem.margin_derivatives(U, angle, distance)
    return implicit_gradient(derivatives, U)


def optimize_spdnet_rank_two_direction(
    model, C, target: int, max_distance: float, *,
    initial_U=None, initial_angle=None, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
    refinement_points: int = 16,
) -> dict:
    """Rank-two direction S(U, theta) whose ray flips the SPDNet first.

    Same rules and same result keys as `optimize_rank_two_direction` (MDM).
    The start is `spdnet_gradient_plane` when ``initial_U`` is not given.
    """
    problem = SpdnetRankTwoProblem(model, C, target)
    if initial_U is None:
        initial_U, default_angle, _ = spdnet_gradient_plane(model, problem.C, target)
        if initial_angle is None:
            initial_angle = default_angle
    if initial_angle is None:
        raise ValueError("initial_angle is required when initial_U is given")
    search = dict(grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
                  refinement_points=refinement_points)
    return descend_on_rank_two(
        lambda U, angle: spdnet_rank_two_flip_distance(problem, U, angle, max_distance, **search),
        lambda U, angle, distance: spdnet_rank_two_flip_distance_gradient(problem, U, angle, distance),
        initial_U, initial_angle, max_iterations=max_iterations, initial_step=initial_step,
        max_step=max_step, max_halvings=max_halvings, armijo=armijo, gradient_tolerance=gradient_tolerance,
    )
