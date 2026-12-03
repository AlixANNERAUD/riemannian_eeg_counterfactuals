"""Limit of the MDM margin along a rank-one ray, and its supremum.

Notation (whitened coordinates of the trial ``C``, as in
`utilities/rank_one_optimization.py`): ``u`` is a unit vector, ``s`` (sign)
is +1 or -1, and the rank-one ray is

    C(r) = C^1/2 exp(s r u uᵀ) C^1/2,   r >= 0 (the AIRM distance to C).

For a class centre M, let K = M^-1/2 C^1/2. The AIRM distance to M is
d(r) = ||log(K exp(s r u uᵀ) Kᵀ)||. The norm of a matrix logarithm does not
change when the matrix is inverted, so with

    J = K (s = +1)   or   J = K^-ᵀ = M^1/2 C^-1/2 (s = -1),

d(r) = ||log A(r)|| with A(r) = J exp(r u uᵀ) Jᵀ for both signs. One
eigenvalue of A(r) grows like e^r. The other n - 1 eigenvalues converge.

**Stable evaluation for any r.** A(r)^-1 = N + e^-r y yᵀ with y = J^-ᵀ u and
N = J^-ᵀ (I - u uᵀ) J^-1. Its entries stay bounded, so its eigenvalues
nu_1 <= ... <= nu_n have a small absolute error. The logarithms of the
eigenvalues of A(r) are l_i = -log nu_i for i >= 2, and the determinant gives
the last one without nu_1: l_1 = log det(J Jᵀ) + r + sum_{i>=2} log nu_i.
Then d(r) = sqrt(sum l_i^2). This is exact for every r. It only avoids the
inaccurate eigenvalue nu_1 (about e^-r).

**Limit.** When r -> infinity, l_1 = r + log ||J u||^2 + o(1) and the other
l_i converge to -log of the n - 1 non-zero eigenvalues of N. With
D^2 = sum_{i>=2} l_i^2 at the limit,

    d(r) = r + log ||J u||^2 + D^2 / (2 r) + O(1 / r^2).

The margin m(r) = d_current(r) - d_target(r) therefore tends to

    L(u, s) = log( uᵀ Q_current u / uᵀ Q_target u ),  Q = C^(s/2) M^(-s) C^(s/2),

that is Q = C^1/2 M^-1 C^1/2 for s = +1 and Q = C^-1/2 M C^-1/2 for s = -1.
The correction is m(r) - L = (D_current^2 - D_target^2) / (2 r) + O(1 / r^2):
the margin approaches its limit from above when D_current > D_target, and it
can then be larger than its limit at a finite r.

**Best limit over all axes.** L(u, s) is the logarithm of a generalised
Rayleigh quotient. Its maximum over the unit sphere is the logarithm of the
largest generalised eigenvalue of (Q_current, Q_target). This eigenvalue is
the largest eigenvalue of M_target^s M_current^-s, so it does not depend on
the trial. With gamma_i the eigenvalues of M_current^-1/2 M_target M_current^-1/2:

- s = +1: max L = log(max gamma_i) (more power along the direction where the
  target centre has the largest power ratio to the current centre);
- s = -1: max L = -log(min gamma_i).

The larger of the two is max |log gamma_i|, the Thompson distance between the
two centres. The AIRM distance between the centres, sqrt(sum log^2 gamma_i),
bounds the margin of every matrix (triangle inequality), and the target
centre reaches this bound. So a rank-one ray cannot reach a margin above the
Thompson distance in the limit, while a change of full rank can reach the
AIRM distance.
"""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import invsqrtm, sqrtm
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

SUPREMUM_GRID_SIZE = 400
SUPREMUM_LARGEST_FRACTION = 1 - 1e-4  # largest t of the grid: r = scale * t / (1 - t) = 1e4 * scale
FINITE_GRADIENT_LIMIT = 20.0  # above this r, the ascent uses the gradient of the limit


def _check_sign(sign) -> int:
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    return int(sign)


def _unit(u, n_channels: int) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    if u.shape != (n_channels,) or not np.isfinite(u).all():
        raise ValueError("u must be a finite vector with one value per channel")
    norm = float(np.linalg.norm(u))
    if abs(norm - 1) > 1e-8:
        raise ValueError("u must have unit norm")
    return u


class RankOneMarginProblem:
    """The factors J of a trial and of the two centres, for both signs.

    ``current`` and ``target`` are the class centres (SPD matrices).
    """

    def __init__(self, C, current, target):
        C = np.asarray(C, dtype=float)
        self.C = (C + C.T) / 2
        self.n_channels = len(self.C)
        root, inverse_root = sqrtm(self.C), invsqrtm(self.C)
        self.centres = {"current": np.asarray(current, dtype=float), "target": np.asarray(target, dtype=float)}
        self.factors = {}
        for name, M in self.centres.items():
            positive = invsqrtm(M) @ root
            negative = sqrtm(M) @ inverse_root
            for sign, J in ((1, positive), (-1, negative)):
                inverse = np.linalg.inv(J)
                gram = J @ J.T
                self.factors[name, sign] = {
                    "J": J,
                    "inverse": inverse,
                    "log_det": float(np.linalg.slogdet(gram)[1]),
                    "Q": J.T @ J,
                }

    # -- distances --------------------------------------------------------

    def log_eigenvalues(self, name: str, u, sign, distances) -> np.ndarray:
        """Logarithms of the eigenvalues of A(r), one row per distance (first column: the growing one)."""
        sign = _check_sign(sign)
        u = _unit(u, self.n_channels)
        distances = np.atleast_1d(np.asarray(distances, dtype=float))
        if (distances < 0).any() or not np.isfinite(distances).all():
            raise ValueError("distances must be finite and non-negative")
        factor = self.factors[name, sign]
        inverse = factor["inverse"]
        y = inverse.T @ u
        N = inverse.T @ inverse - np.outer(y, y)
        N = (N + N.T) / 2
        matrices = N[None] + np.exp(-distances)[:, None, None] * np.outer(y, y)[None]
        eigenvalues = np.linalg.eigvalsh(matrices)
        others = eigenvalues[:, 1:]
        if (others <= 0).any():
            raise FloatingPointError("an eigenvalue of the inverse ray matrix is not positive")
        logs = np.empty_like(eigenvalues)
        logs[:, 1:] = -np.log(others)
        logs[:, 0] = factor["log_det"] + distances + np.log(others).sum(axis=1)
        return logs

    def distances(self, name: str, u, sign, distances) -> np.ndarray:
        """AIRM distance from C(r) to the centre ``name`` (``current`` or ``target``)."""
        logs = self.log_eigenvalues(name, u, sign, distances)
        return np.sqrt(np.sum(logs**2, axis=1))

    def margins(self, u, sign, distances) -> np.ndarray:
        """Margin d_current - d_target at each distance of the ray."""
        return self.distances("current", u, sign, distances) - self.distances("target", u, sign, distances)

    # -- limit ------------------------------------------------------------

    def limit(self, u, sign) -> float:
        """Closed-form limit L(u, s) of the margin when r -> infinity."""
        sign = _check_sign(sign)
        u = _unit(u, self.n_channels)
        current = float(u @ self.factors["current", sign]["Q"] @ u)
        target = float(u @ self.factors["target", sign]["Q"] @ u)
        return float(np.log(current / target))

    def limit_offset(self, name: str, u, sign) -> float:
        """log ||J u||^2: the limit of d(r) - r for the centre ``name``."""
        sign = _check_sign(sign)
        u = _unit(u, self.n_channels)
        return float(np.log(u @ self.factors[name, sign]["Q"] @ u))

    def limit_spread(self, name: str, u, sign) -> float:
        """D^2: sum of the squared logarithms of the n - 1 bounded eigenvalues at the limit."""
        sign = _check_sign(sign)
        u = _unit(u, self.n_channels)
        inverse = self.factors[name, sign]["inverse"]
        y = inverse.T @ u
        N = inverse.T @ inverse - np.outer(y, y)
        eigenvalues = np.linalg.eigvalsh((N + N.T) / 2)[1:]
        return float(np.sum(np.log(eigenvalues) ** 2))

    def limit_correction(self, u, sign) -> float:
        """(D_current^2 - D_target^2) / 2: the margin is about L + correction / r for a large r."""
        return (self.limit_spread("current", u, sign) - self.limit_spread("target", u, sign)) / 2

    def limit_gradient(self, u, sign) -> np.ndarray:
        """Euclidean gradient of L(u, s) in R^n."""
        sign = _check_sign(sign)
        u = _unit(u, self.n_channels)
        current, target = self.factors["current", sign]["Q"], self.factors["target", sign]["Q"]
        return 2 * current @ u / float(u @ current @ u) - 2 * target @ u / float(u @ target @ u)

    def best_limit(self, sign) -> tuple[float, np.ndarray]:
        """Largest L(u, s) over the unit sphere, and the axis that reaches it."""
        sign = _check_sign(sign)
        current, target = self.factors["current", sign]["Q"], self.factors["target", sign]["Q"]
        values, vectors = eigh((current + current.T) / 2, (target + target.T) / 2)
        axis = vectors[:, -1] / np.linalg.norm(vectors[:, -1])
        return float(np.log(values[-1])), axis

    # -- supremum and crossings --------------------------------------------

    def scan(self, u, sign, scale: float, grid_size: int = SUPREMUM_GRID_SIZE) -> tuple[np.ndarray, np.ndarray]:
        """Margins on the grid r = scale * t / (1 - t), t uniform in [0, 1 - 1e-4] (r up to 1e4 * scale)."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        t = np.linspace(0, SUPREMUM_LARGEST_FRACTION, grid_size)
        grid = scale * t / (1 - t)
        return grid, self.margins(u, sign, grid)

    def supremum(self, u, sign, scale: float, grid_size: int = SUPREMUM_GRID_SIZE) -> dict:
        """Supremum of the margin over r >= 0.

        Grid of `scan`, then a bounded scalar search between the two neighbours
        of the best grid point. The supremum is the larger of this maximum and
        the limit L. ``distance`` is the r of the maximum, or ``inf`` when the
        limit is larger (the supremum is then not reached at a finite r).
        """
        grid, values = self.scan(u, sign, scale, grid_size)
        best = int(np.argmax(values))
        distance, value = float(grid[best]), float(values[best])
        evaluations = len(grid)
        if 0 < best < len(grid) - 1:
            found = minimize_scalar(lambda r: -float(self.margins(u, sign, [r])[0]),
                                    bounds=(float(grid[best - 1]), float(grid[best + 1])), method="bounded",
                                    options={"xatol": 1e-10 * max(1.0, distance)})
            evaluations += int(found.nfev)
            if -found.fun > value:
                distance, value = float(found.x), float(-found.fun)
        limit = self.limit(u, sign)
        if limit >= value:
            return {"supremum": limit, "distance": np.inf, "finite_maximum": value,
                    "finite_maximum_distance": distance, "limit": limit, "evaluations": evaluations}
        return {"supremum": value, "distance": distance, "finite_maximum": value,
                "finite_maximum_distance": distance, "limit": limit, "evaluations": evaluations}

    def first_crossing(self, u, sign, minimum_margin: float, scale: float,
                       grid_size: int = SUPREMUM_GRID_SIZE, tolerance: float = 1e-9) -> float:
        """First r where the margin is above ``minimum_margin``, with any budget (``inf`` if never).

        Grid of `scan`, then bisection to ``tolerance`` (upper end of the final
        bracket, as `search_target_on_ray`). If no grid point is above the
        threshold, the supremum decides: a refined maximum above the threshold
        gives a bisection before it, a limit above the threshold gives a search
        beyond the grid, else the result is ``inf``.
        """
        grid, values = self.scan(u, sign, scale, grid_size)
        above = np.flatnonzero(values > minimum_margin)
        if len(above):
            index = int(above[0])
            if index == 0:
                return 0.0
            lower, upper = float(grid[index - 1]), float(grid[index])
        else:
            peak = self.supremum(u, sign, scale, grid_size)
            if peak["finite_maximum"] > minimum_margin:
                upper = peak["finite_maximum_distance"]
                lower = float(grid[grid < upper].max())
            elif peak["limit"] > minimum_margin:
                lower = upper = float(grid[-1])
                while self.margins(u, sign, [upper])[0] <= minimum_margin:
                    lower, upper = upper, 2 * upper
                    if upper > 1e12 * scale:
                        return np.inf
            else:
                return np.inf
        while upper - lower > tolerance * max(1.0, upper):
            middle = (lower + upper) / 2
            if middle in (lower, upper):
                break
            if self.margins(u, sign, [middle])[0] > minimum_margin:
                upper = middle
            else:
                lower = middle
        return upper


def margin_derivatives_at(mdm_problem, u, sign, distance) -> np.ndarray:
    """Euclidean gradient of the margin with respect to ``u`` at a finite distance.

    Uses `rank_one_ray_margin_derivatives` of `utilities/rank_one_optimization.py`
    (accurate for moderate distances) on ``mdm_problem`` (`prepare_rank_one_problem`).
    """
    from utilities.rank_one_optimization import rank_one_ray_margin_derivatives

    _, gradient, _ = rank_one_ray_margin_derivatives(mdm_problem, u, sign, distance)
    return gradient


def maximise_supremum(problem: RankOneMarginProblem, mdm_problem, initial_u, sign, scale: float, *,
                      max_iterations: int = 100, initial_step: float = 0.1, max_step: float = 0.5,
                      grid_size: int = SUPREMUM_GRID_SIZE) -> dict:
    """Riemannian gradient ascent of the supremum of the margin on the unit sphere (sign fixed).

    Reuses `descend_on_sphere` with the objective -supremum(u). Gradient
    (Danskin's theorem): the gradient of the margin with respect to ``u`` at
    the distance of the maximum, when this distance is at most
    ``FINITE_GRADIENT_LIMIT``; else the gradient of the limit L. A step is
    accepted only if the supremum increases (Armijo rule), so the result is
    never below the start. The problem is not concave: the result is a local
    maximum at best.
    """
    from utilities.rank_one_optimization import descend_on_sphere, project_on_sphere_tangent

    sign = _check_sign(sign)
    cache = {}

    def objective(axis):
        found = problem.supremum(axis, sign, scale, grid_size)
        cache[tuple(np.round(axis, 15))] = found
        return {"success": True, "distance": -found["supremum"], "evaluations": found["evaluations"]}

    def gradient(axis, _value):
        found = cache.get(tuple(np.round(axis, 15))) or problem.supremum(axis, sign, scale, grid_size)
        if np.isfinite(found["distance"]) and found["distance"] <= FINITE_GRADIENT_LIMIT:
            euclidean = margin_derivatives_at(mdm_problem, axis, sign, found["distance"])
        else:
            euclidean = problem.limit_gradient(axis, sign)
        return project_on_sphere_tangent(axis, -euclidean), 1.0

    result = descend_on_sphere(objective, gradient, _unit(initial_u, problem.n_channels), sign,
                               max_iterations=max_iterations, initial_step=initial_step, max_step=max_step)
    final = problem.supremum(result["u"], sign, scale, grid_size)
    return {"u": result["u"], "sign": sign, "supremum": final["supremum"], "distance": final["distance"],
            "limit": final["limit"], "initial_supremum": -result["initial_distance"],
            "iterations": result["iterations"], "stop_reason": result["stop_reason"]}


def centre_statistics(current, target) -> dict:
    """Eigenvalues gamma_i of current^-1/2 target current^-1/2 and the distances between the centres."""
    whitened = invsqrtm(current) @ target @ invsqrtm(current)
    logs = np.log(np.linalg.eigvalsh((whitened + whitened.T) / 2))
    return {
        "centre_distance": float(np.sqrt(np.sum(logs**2))),
        "centre_thompson_distance": float(np.max(np.abs(logs))),
        "best_limit_positive": float(logs.max()),
        "best_limit_negative": float(-logs.min()),
    }
