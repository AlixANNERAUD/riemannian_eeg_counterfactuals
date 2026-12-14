"""Optimise the direction of a rank-two counterfactual of the MDM.

`utilities/rank_two.py` builds the rank-two direction from the two strongest
axes of the margin gradient G and keeps it fixed. This module searches the
rank-two direction whose ray flips the model first.

Notation (whitened coordinates of the trial ``C``, as in
`utilities/counterfactuals.py`):

- ``U``: a 22 x 2 matrix with orthonormal columns, that is a point of the
  Stiefel manifold St(n, 2). Its columns u_1, u_2 span a plane;
- ``angle`` (theta): the eigenvalues of the direction are cos(theta) and
  sin(theta). The angle sets the ratio and the signs of the two eigenvalues;
- rank-two direction: S(U, theta) = U diag(cos theta, sin theta) Uᵀ. Its
  Frobenius norm is 1 for every (U, theta);
- rank-two ray: C(r) = C^1/2 exp(r S) C^1/2 = C + V diag(e^{r cos theta} - 1,
  e^{r sin theta} - 1) Vᵀ, with the patterns V = C^1/2 U. The parameter ``r``
  is the AIRM distance to C, and the change C(r) - C has rank at most two;
- flip distance r*(U, theta): first ``r`` of the ray, inside the budget, where
  the margin is above ``minimum_margin`` (0 by default).

The start (`gradient_plane`) is the rank-two direction of `utilities/rank_two.py`:
U = [u_1, u_2], the two strongest axes of G, and theta = atan2(lambda_2,
lambda_1), so that S = (lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ) / ||(lambda_1, lambda_2)||.

**Fast margin along a rank-two ray.** For a centre M, let K = M^-1/2 C^1/2,
P = K Kᵀ and Q = K U. Then M^-1/2 C(r) M^-1/2 = P + Q E Qᵀ with
E = diag(e^{r cos theta} - 1, e^{r sin theta} - 1), and
d(C(r), M) = ||log(P + Q E Qᵀ)||. This is the rank-one formula of
`utilities/rank_one_optimization.py` with two columns.

**Exact derivatives.** With D = log(B) B^-1 / d (the derivative of
d = ||log B|| with respect to B):

- dd/dU = 2 Kᵀ D Q E;
- dd/dE_ii = q_iᵀ D q_i, with q_i the column i of Q;
- dE_ii/dr = lambda_i e^{r lambda_i} and dE_ii/dtheta = r e^{r lambda_i}
  dlambda_i/dtheta, with lambda = (cos theta, sin theta).

**Gradient of r*.** At the flip point, margin(U, theta, r*) = minimum_margin.
The implicit function theorem gives dr*/d(U, theta) = -(dm/d(U, theta)) / (dm/dr).
It is valid if dm/dr > 0. The Riemannian gradient on St(n, 2) (embedded
metric) is the projection Z - U sym(Uᵀ Z) of the Euclidean gradient Z.

**Descent.** The point is (U, theta) on St(n, 2) x R, with the product metric.
A step moves U along the tangent direction and retracts it with the polar
retraction (`retract_on_stiefel`), and adds the step of theta. The rules are
those of `descend_on_sphere` (rank one): Armijo line search, the step is halved
until the flip distance decreases enough, and a step is accepted only if r*
decreases. The result is never worse than the start.

**Symmetries.** The direction S does not change when a column of U changes
sign, or when the two columns are swapped and theta becomes pi/2 - theta. When
cos theta = sin theta (equal eigenvalues, equal signs), S = U Uᵀ / sqrt(2) and
S does not change when U turns inside its plane (U -> U R for every 2 x 2
orthogonal R). Only the plane is defined then. The descent does not need a
special case for this:

- the margin does not change along U Ω (Ω skew-symmetric), so the Euclidean
  gradient Z satisfies Uᵀ Z = Zᵀ U and the Riemannian gradient has no part
  along these directions. The descent never moves along them;
- the polar retraction is equivariant: R(U Q, ξ Q) = R(U, ξ) Q for every
  orthogonal Q. Its result does not depend on the basis of the plane;
- the reports compare planes with principal angles (`principal_angles`),
  which do not depend on the basis, and give the eigenvalues in canonical
  order (`canonical_eigenvalues`).

When the eigenvalues have opposite signs (the usual case for the SPDNet, and
the case of theta = 3 pi / 4), a turn inside the plane changes S, and U is
defined up to the signs and the order of its columns only.

The problem is not convex: the result is a local minimum at best, not the
closest rank-two counterfactual.
"""

from __future__ import annotations

import numpy as np

from utilities.counterfactuals import _check_search_settings, _spd, mdm_margin_gradient, tangent_ray
from utilities.rank_one_optimization import first_flip_on_ray, prepare_rank_one_problem

ORTHONORMALITY_TOLERANCE = 1e-8


# ---------------------------------------------------------------------------
# 1. Rank-two directions and the Stiefel manifold St(n, 2)
# ---------------------------------------------------------------------------

def check_stiefel_point(U, n_channels: int | None = None) -> np.ndarray:
    """Return ``U`` as a float array after a check: n x 2, finite, orthonormal columns."""
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != 2 or U.shape[0] < 2:
        raise ValueError("U must be an n x 2 matrix with n >= 2")
    if n_channels is not None and U.shape[0] != n_channels:
        raise ValueError("U must have one row per channel")
    if not np.isfinite(U).all():
        raise ValueError("U must be finite")
    if np.abs(U.T @ U - np.eye(2)).max() > ORTHONORMALITY_TOLERANCE:
        raise ValueError("the columns of U must be orthonormal")
    return U


def check_angle(angle) -> float:
    """Return the angle theta as a float after a check: finite."""
    angle = float(angle)
    if not np.isfinite(angle):
        raise ValueError("angle must be finite")
    return angle


def angle_eigenvalues(angle) -> np.ndarray:
    """The two eigenvalues (cos theta, sin theta) of the direction S(U, theta)."""
    angle = check_angle(angle)
    return np.array([np.cos(angle), np.sin(angle)])


def rank_two_direction(U, angle) -> np.ndarray:
    """S = U diag(cos theta, sin theta) Uᵀ, a symmetric matrix of rank two and norm 1."""
    U = check_stiefel_point(U)
    eigenvalues = angle_eigenvalues(angle)
    direction = (U * eigenvalues) @ U.T
    return (direction + direction.T) / 2


def gradient_plane(gradient) -> tuple[np.ndarray, float, np.ndarray]:
    """Start point: the two strongest axes of a gradient G and the angle of their eigenvalues.

    Returns ``(U, theta, eigenvalues)``. ``U`` has the axes u_1, u_2 of the two
    eigenvalues of G with the largest ``|lambda|`` (``|lambda_1| >= |lambda_2|``),
    and theta = atan2(lambda_2, lambda_1). Then S(U, theta) is the rank-two
    direction of `utilities.rank_two.rank_two_directions`, normalised.
    ``eigenvalues`` are all the signed eigenvalues of G, by decreasing magnitude.
    """
    gradient = np.asarray(gradient, dtype=float)
    if gradient.ndim != 2 or gradient.shape[0] != gradient.shape[1] or gradient.shape[0] < 2:
        raise ValueError("expected a square matrix with at least two rows")
    values, vectors = np.linalg.eigh((gradient + gradient.T) / 2)
    order = np.argsort(np.abs(values))[::-1]
    values = values[order]
    vectors = vectors[:, order]
    if np.hypot(values[0], values[1]) == 0:
        raise ValueError("the two strongest eigenvalues are zero")
    angle = float(np.arctan2(values[1], values[0]))
    return vectors[:, :2].copy(), angle, values


def canonical_eigenvalues(angle) -> tuple[float, float]:
    """The two signed eigenvalues of S(U, theta), the larger magnitude first.

    This form does not depend on the order and the signs of the columns of U.
    """
    first, second = angle_eigenvalues(angle)
    if abs(second) > abs(first):
        return float(second), float(first)
    return float(first), float(second)


def project_on_stiefel_tangent(U, Z) -> np.ndarray:
    """Projection Z - U sym(Uᵀ Z) on the tangent space of St(n, 2) at ``U`` (embedded metric)."""
    U = np.asarray(U, dtype=float)
    Z = np.asarray(Z, dtype=float)
    inner = U.T @ Z
    symmetric = (inner + inner.T) / 2
    return Z - U @ symmetric


def retract_on_stiefel(U, step) -> np.ndarray:
    """Polar retraction: the orthonormal factor of ``U + step``.

    With the thin singular value decomposition U + step = W Σ Vᵀ, the result is
    W Vᵀ, the matrix with orthonormal columns closest to U + step (Frobenius
    norm). It is equivariant: the result for (U Q, step Q) is the result for
    (U, step) times Q, for every orthogonal 2 x 2 matrix Q.
    """
    moved = np.asarray(U, dtype=float) + np.asarray(step, dtype=float)
    if not np.isfinite(moved).all():
        raise ValueError("the retraction is undefined for this step")
    left, singular_values, right = np.linalg.svd(moved, full_matrices=False)
    if singular_values.min() <= 1e-12 * max(1.0, singular_values.max()):
        raise ValueError("the retraction is undefined for this step")
    return left @ right


def principal_angles(first, second) -> np.ndarray:
    """Principal angles (radians, increasing) between the planes spanned by two St(n, 2) points.

    The angles do not depend on the basis of each plane. Both are 0 for the
    same plane; the largest is pi/2 when a direction of one plane is
    orthogonal to the other plane.
    """
    first = check_stiefel_point(first)
    second = check_stiefel_point(second, first.shape[0])
    cosines = np.linalg.svd(first.T @ second, compute_uv=False)
    cosines = np.clip(cosines, 0.0, 1.0)
    return np.sort(np.arccos(cosines))


# ---------------------------------------------------------------------------
# 2. MDM margin along a rank-two ray and its exact derivatives
# ---------------------------------------------------------------------------

def _distance_and_derivatives(centre, U, scales, with_derivatives: bool):
    """d = ||log(P + Q E Qᵀ)||, dd/dE_ii and dd/dU (Q = K U, E = diag(scales))."""
    Q = centre["K"] @ U
    B = centre["P"] + (Q * scales) @ Q.T
    B = (B + B.T) / 2
    if not with_derivatives:
        eigenvalues = np.linalg.eigvalsh(B)
        if eigenvalues.min() <= 0:
            raise ValueError("the ray left the SPD cone")
        return float(np.sqrt(np.sum(np.log(eigenvalues) ** 2))), None, None
    eigenvalues, vectors = np.linalg.eigh(B)
    if eigenvalues.min() <= 0:
        raise ValueError("the ray left the SPD cone")
    logarithms = np.log(eigenvalues)
    distance = float(np.sqrt(np.sum(logarithms**2)))
    if distance == 0:
        raise ValueError("the margin is not differentiable at a class centre")
    D = (vectors * (logarithms / eigenvalues)) @ vectors.T / distance
    DQ = D @ Q
    derivative_scales = np.sum(Q * DQ, axis=0)
    gradient_U = 2 * centre["K"].T @ (DQ * scales)
    return distance, derivative_scales, gradient_U


def rank_two_ray_margin(problem, U, angle, distance) -> float:
    """Margin toward the target at C(r) on the ray of S(U, theta) (same value as `mdm_margin`).

    ``problem`` comes from `prepare_rank_one_problem`: it only depends on the
    trial and the class centres.
    """
    U = check_stiefel_point(U, len(problem["C"]))
    scales = np.expm1(distance * angle_eigenvalues(angle))
    current, _, _ = _distance_and_derivatives(problem["centres"]["current"], U, scales, False)
    target, _, _ = _distance_and_derivatives(problem["centres"]["target"], U, scales, False)
    return current - target


def rank_two_ray_margin_derivatives(problem, U, angle, distance) -> dict:
    """Margin and its exact partial derivatives at C(r) on the ray of S(U, theta).

    Returns a dictionary with ``margin``, ``gradient_U`` (Euclidean gradient,
    n x 2), ``derivative_angle`` and ``derivative_distance``. Only the
    projection of ``gradient_U`` on the tangent space of St(n, 2) is a move of
    the direction.
    """
    U = check_stiefel_point(U, len(problem["C"]))
    eigenvalues = angle_eigenvalues(angle)
    eigenvalue_slopes = np.array([-eigenvalues[1], eigenvalues[0]])
    growth = np.exp(distance * eigenvalues)
    scales = np.expm1(distance * eigenvalues)
    current = _distance_and_derivatives(problem["centres"]["current"], U, scales, True)
    target = _distance_and_derivatives(problem["centres"]["target"], U, scales, True)
    derivative_scales = current[1] - target[1]
    scale_slopes_distance = eigenvalues * growth
    scale_slopes_angle = distance * growth * eigenvalue_slopes
    return {
        "margin": current[0] - target[0],
        "gradient_U": current[2] - target[2],
        "derivative_angle": float(derivative_scales @ scale_slopes_angle),
        "derivative_distance": float(derivative_scales @ scale_slopes_distance),
    }


# ---------------------------------------------------------------------------
# 3. Flip distance r*(U, theta) and its gradient
# ---------------------------------------------------------------------------

def rank_two_flip_distance(
    problem, U, angle, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
) -> dict:
    """First flip on the ray of S(U, theta), with the rules of `rank_one_flip_distance`.

    Grid of ``grid_size`` points between 0 and ``max_distance`` (the budget),
    first point where the margin is above ``minimum_margin``, then bisection
    to ``tolerance``. Returns ``success``, ``distance`` (upper end of the
    final bracket, ``inf`` on failure), ``margin``, ``bracket_width`` and
    ``evaluations``.
    """
    U = check_stiefel_point(U, len(problem["C"]))
    angle = check_angle(angle)
    return first_flip_on_ray(
        lambda distance: rank_two_ray_margin(problem, U, angle, distance), max_distance,
        grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
    )


def implicit_gradient(derivatives: dict, U) -> tuple[np.ndarray | None, float | None, float]:
    """Riemannian gradient of r* from the partial derivatives of the margin.

    Returns ``(gradient_U, gradient_angle, dm/dr)``. ``gradient_U`` is the
    projection of -(dm/dU) / (dm/dr) on the tangent space of St(n, 2), and
    ``gradient_angle`` = -(dm/dtheta) / (dm/dr). If dm/dr <= 0, the implicit
    function theorem does not apply and both gradients are ``None``.
    """
    slope = derivatives["derivative_distance"]
    if not slope > 0:
        return None, None, slope
    euclidean = -derivatives["gradient_U"] / slope
    gradient_U = project_on_stiefel_tangent(U, euclidean)
    gradient_angle = -derivatives["derivative_angle"] / slope
    return gradient_U, float(gradient_angle), slope


def rank_two_flip_distance_gradient(problem, U, angle, distance) -> tuple:
    """Riemannian gradient of r*(U, theta) at the flip distance ``distance`` (see `implicit_gradient`)."""
    U = check_stiefel_point(U, len(problem["C"]))
    derivatives = rank_two_ray_margin_derivatives(problem, U, angle, distance)
    return implicit_gradient(derivatives, U)


# ---------------------------------------------------------------------------
# 4. Riemannian descent on St(n, 2) x R
# ---------------------------------------------------------------------------

def descend_on_rank_two(
    flip_distance, flip_gradient, initial_U, initial_angle, *, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
) -> dict:
    """Riemannian gradient descent of r* on St(n, 2) x R, for any model.

    ``flip_distance(U, angle)`` returns a dictionary with ``success``,
    ``distance`` (``inf`` on failure) and ``evaluations``.
    ``flip_gradient(U, angle, distance)`` returns ``(gradient_U,
    gradient_angle, slope)`` (see `implicit_gradient`).

    The rules are those of `descend_on_sphere`. The gradient norm is
    g = sqrt(||gradient_U||_F^2 + gradient_angle^2) (product metric). Each
    iteration:

    1. tries U' = retract(U, -t gradient_U / g) and theta' = theta - t gradient_angle / g;
    2. accepts the step if r*(U', theta') <= r*(U, theta) - armijo t g; else
       t is halved, at most ``max_halvings`` times;
    3. after an accepted step, the next step starts from min(2 t, ``max_step``).

    Stop: ``max_iterations`` accepted steps, g below ``gradient_tolerance``
    (``stationary``), no decrease found (``no_decrease``) or dm/dr <= 0
    (``non_positive_slope``). A start that does not flip
    (``initial_failure``) is not optimised.

    Returns ``success``, ``U``, ``angle``, ``distance``, ``initial_U``,
    ``initial_angle``, ``initial_distance``, ``iterations``, ``evaluations``,
    ``stop_reason``, ``gradient_norm`` (g at the last point, NaN if not
    computed) and ``history`` (r* after each accepted step).
    """
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValueError("max_iterations must be a non-negative integer")
    if not (0 < initial_step <= max_step) or not np.isfinite(max_step):
        raise ValueError("steps must satisfy 0 < initial_step <= max_step")
    U = check_stiefel_point(initial_U)
    angle = check_angle(initial_angle)

    start = flip_distance(U, angle)
    evaluations = start["evaluations"]
    result = {
        "success": start["success"], "U": U.copy(), "angle": angle, "distance": start["distance"],
        "initial_U": U.copy(), "initial_angle": angle, "initial_distance": start["distance"],
        "iterations": 0, "evaluations": evaluations, "stop_reason": "initial_failure",
        "gradient_norm": np.nan, "history": [start["distance"]],
    }
    if not start["success"]:
        return result

    distance = start["distance"]
    step = initial_step
    stop_reason = "max_iterations"
    iterations = 0
    gradient_norm = np.nan
    while True:
        gradient_U, gradient_angle, _ = flip_gradient(U, angle, distance)
        if gradient_U is None:
            gradient_norm = np.nan
            stop_reason = "non_positive_slope"
            break
        gradient_norm = float(np.sqrt(np.sum(gradient_U**2) + gradient_angle**2))
        if iterations >= max_iterations:
            break
        if gradient_norm < gradient_tolerance:
            stop_reason = "stationary"
            break
        descent_U = -gradient_U / gradient_norm
        descent_angle = -gradient_angle / gradient_norm
        accepted = False
        trial_step = step
        for _ in range(max_halvings + 1):
            candidate_U = retract_on_stiefel(U, trial_step * descent_U)
            candidate_angle = angle + trial_step * descent_angle
            found = flip_distance(candidate_U, candidate_angle)
            evaluations += found["evaluations"]
            required = distance - armijo * trial_step * gradient_norm
            if found["success"] and found["distance"] <= required:
                accepted = True
                break
            trial_step /= 2
        if not accepted:
            stop_reason = "no_decrease"
            break
        U = candidate_U
        angle = candidate_angle
        distance = found["distance"]
        iterations += 1
        result["history"].append(distance)
        step = min(2 * trial_step, max_step)

    result.update(U=U, angle=angle, distance=distance, iterations=iterations,
                  evaluations=evaluations, stop_reason=stop_reason, gradient_norm=gradient_norm)
    return result


def optimize_rank_two_direction(
    model, C, target, max_distance: float, *,
    initial_U=None, initial_angle=None, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
) -> dict:
    """Rank-two direction S(U, theta) whose ray flips the MDM first.

    The start is the rank-two direction of the margin gradient
    (`gradient_plane` of `mdm_margin_gradient`) when ``initial_U`` is not
    given. The rules and the result are those of `descend_on_rank_two`.
    """
    problem = prepare_rank_one_problem(model, C, target)
    if initial_U is None:
        initial_U, default_angle, _ = gradient_plane(mdm_margin_gradient(model, problem["C"], target))
        if initial_angle is None:
            initial_angle = default_angle
    if initial_angle is None:
        raise ValueError("initial_angle is required when initial_U is given")
    _check_search_settings(grid_size, tolerance)
    search = dict(grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin)
    return descend_on_rank_two(
        lambda U, angle: rank_two_flip_distance(problem, U, angle, max_distance, **search),
        lambda U, angle, distance: rank_two_flip_distance_gradient(problem, U, angle, distance),
        initial_U, initial_angle, max_iterations=max_iterations, initial_step=initial_step,
        max_step=max_step, max_halvings=max_halvings, armijo=armijo, gradient_tolerance=gradient_tolerance,
    )


# ---------------------------------------------------------------------------
# 5. Counterfactual matrix for the independent checks
# ---------------------------------------------------------------------------

def rank_two_counterfactual(C, U, angle, distance) -> np.ndarray:
    """C(r) = C^1/2 exp(r S) C^1/2 with S = S(U, theta), computed with `tangent_ray`.

    `tangent_ray` uses a matrix exponential and a matrix square root, not the
    closed form of the search, so it is an independent computation of the
    counterfactual.
    """
    C = _spd(C)
    return tangent_ray(C, rank_two_direction(U, angle), distance)
