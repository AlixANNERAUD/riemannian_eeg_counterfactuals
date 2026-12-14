"""Optimiser l'axe d'un contrefactuel de rang 1 du MDM sur la sphère unité.

Le notebook 05 cherche le basculement sur des rayons de rang 1 **fixés à
l'avance** (le meilleur : l'axe le plus fort du gradient de la marge, calculé
au départ). Ce module cherche au contraire l'axe ``u`` dont le rayon bascule
le plus tôt.

Notation (coordonnées blanchies de l'essai ``C``, comme dans
`utilities/counterfactuals.py`) :

- ``u`` : vecteur de norme 1 de R^n, c'est-à-dire un point de la sphère unité
  (la variété de Stiefel St(n, 1)) ;
- ``sign`` (s) : +1 (la puissance du signal lu par le filtre augmente) ou -1
  (elle diminue) ;
- rayon de rang 1 : C(r) = C^1/2 exp(s r u uᵀ) C^1/2 = C + (e^{s r} - 1) v vᵀ,
  avec le motif v = C^1/2 u. Le paramètre ``r`` est la distance AIRM à C ;
- distance de basculement r*(u) : premier ``r`` du rayon, dans le budget, où
  la marge dépasse ``minimum_margin`` (0 par défaut, comme au notebook 05).

**Calcul rapide de la marge le long d'un rayon de rang 1.** Pour un centre M,
on pose K = M^-1/2 C^1/2, P = K Kᵀ et q = K u. Alors
M^-1/2 C(r) M^-1/2 = P + a q qᵀ avec a = e^{s r} - 1, et
d(C(r), M) = ‖log(P + a q qᵀ)‖ : une seule décomposition en valeurs propres
d'une matrice symétrique n × n, sans racine carrée ni exponentielle à
recalculer. Le résultat est le même que ``model.transform`` (vérifié par les
tests).

**Gradient de r*.** Au point de basculement, marge(u, r*(u)) = minimum_margin.
Le théorème des fonctions implicites donne
dr*/du = -(∂marge/∂u) / (∂marge/∂r), valable si ∂marge/∂r > 0 (la marge
monte en traversant le seuil). Les dérivées partielles viennent de
∂‖log B‖/∂B = log(B) B^-1 / ‖log B‖.

**Optimisation.** Descente de gradient riemannienne sur la sphère : projection
du gradient sur le plan tangent, (I - u uᵀ) g, pas dans la direction opposée,
puis rétraction par normalisation. Le pas est réglé par une recherche
linéaire d'Armijo (on divise le pas par 2 jusqu'à une baisse suffisante). Le
signe ``s`` reste fixé. Un pas n'est accepté que si r* baisse : le résultat
n'est jamais moins bon que le point de départ.

Le problème n'est pas convexe : le résultat est un minimum local (au mieux),
pas le meilleur contrefactuel de rang 1 possible.
"""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import invsqrtm, sqrtm

from utilities.counterfactuals import (
    _check_search_settings,
    _spd,
    _target_index,
    dominant_rank_one,
    mdm_margin,
    mdm_margin_gradient,
    tangent_ray,
)


# ---------------------------------------------------------------------------
# 1. La marge le long d'un rayon de rang 1, et ses dérivées
# ---------------------------------------------------------------------------

def prepare_rank_one_problem(model, C, target) -> dict:
    """Calcule une fois pour toutes ce qui ne dépend que de l'essai et des centres.

    Renvoie un dictionnaire avec la racine ``root`` = C^1/2 et, pour le centre
    cible et le centre de la classe actuelle, ``K = M^-1/2 C^1/2`` et
    ``P = K Kᵀ`` (voir la docstring du module).
    """
    target_index = _target_index(model, target)
    C = _spd(C)
    root = sqrtm(C)
    centres = {}
    for name, index in (("target", target_index), ("current", 1 - target_index)):
        K = invsqrtm(model.covmeans_[index]) @ root
        P = K @ K.T
        centres[name] = {"K": K, "P": (P + P.T) / 2}
    return {"C": C, "root": root, "target": target, "centres": centres}


def _check_unit_vector(u, n_channels: int) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    if u.shape != (n_channels,) or not np.isfinite(u).all():
        raise ValueError("u must be a finite vector with one value per channel")
    norm = float(np.linalg.norm(u))
    if abs(norm - 1) > 1e-8:
        raise ValueError("u must have unit norm")
    return u


def _check_sign(sign) -> float:
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    return float(sign)


def _distance_and_derivatives(centre, u, a, with_derivatives: bool):
    """d = ‖log(P + a q qᵀ)‖ et, si demandé, ∂d/∂a et ∂d/∂u (q = K u)."""
    q = centre["K"] @ u
    B = centre["P"] + a * np.outer(q, q)
    if not with_derivatives:
        eigenvalues = np.linalg.eigvalsh(B)
        return float(np.sqrt(np.sum(np.log(eigenvalues) ** 2))), None, None
    eigenvalues, vectors = np.linalg.eigh(B)
    logarithms = np.log(eigenvalues)
    distance = float(np.sqrt(np.sum(logarithms**2)))
    if distance == 0:
        raise ValueError("the margin is not differentiable at a class centre")
    # D = ∂d/∂B = log(B) B^-1 / d, qui est symétrique.
    D = (vectors * (logarithms / eigenvalues)) @ vectors.T / distance
    Dq = D @ q
    derivative_a = float(q @ Dq)
    gradient_u = 2 * a * (centre["K"].T @ Dq)
    return distance, derivative_a, gradient_u


def rank_one_ray_margin(problem, u, sign, distance) -> float:
    """Marge vers la cible au point C(r) du rayon s·u·uᵀ (même valeur que `mdm_margin`)."""
    u = _check_unit_vector(u, len(problem["C"]))
    sign = _check_sign(sign)
    a = np.expm1(sign * distance)
    current, _, _ = _distance_and_derivatives(problem["centres"]["current"], u, a, False)
    target, _, _ = _distance_and_derivatives(problem["centres"]["target"], u, a, False)
    return current - target


def rank_one_ray_margin_derivatives(problem, u, sign, distance) -> tuple[float, np.ndarray, float]:
    """Marge, ∂marge/∂u (gradient euclidien dans R^n) et ∂marge/∂r au point C(r).

    La marge ne dépend de ``u`` que par u uᵀ : la composante de ∂marge/∂u le
    long de ``u`` ne correspond à aucun déplacement sur la sphère. Seule sa
    projection (I - u uᵀ) ∂marge/∂u sert à l'optimisation.
    """
    u = _check_unit_vector(u, len(problem["C"]))
    sign = _check_sign(sign)
    a = np.expm1(sign * distance)
    derivative_a_r = sign * np.exp(sign * distance)  # da/dr
    current = _distance_and_derivatives(problem["centres"]["current"], u, a, True)
    target = _distance_and_derivatives(problem["centres"]["target"], u, a, True)
    margin = current[0] - target[0]
    gradient_u = current[2] - target[2]
    derivative_r = (current[1] - target[1]) * derivative_a_r
    return margin, gradient_u, float(derivative_r)


# ---------------------------------------------------------------------------
# 2. Distance de basculement r*(u) et son gradient
# ---------------------------------------------------------------------------

def first_flip_on_ray(
    margin_at, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
) -> dict:
    """Premier basculement d'un rayon, pour une marge ``margin_at(r)`` quelconque.

    Grille de ``grid_size`` points entre 0 et ``max_distance`` (le budget),
    premier point où marge > ``minimum_margin``, puis dichotomie jusqu'à
    ``tolerance``. Renvoie ``success``, ``distance`` (borne haute de
    l'intervalle final, comme `search_target_on_ray`), ``margin``,
    ``bracket_width`` et le nombre d'``evaluations``. Un échec renvoie
    ``distance = inf``. Sert au rang 1 (`rank_one_flip_distance`) et au rang 2
    (`utilities/rank_two_optimization.py`).
    """
    _check_search_settings(grid_size, tolerance)
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    if not np.isfinite(minimum_margin) or minimum_margin < 0:
        raise ValueError("minimum_margin must be finite and non-negative")
    if margin_at(0.0) > minimum_margin:
        raise ValueError("the trial already reaches the minimum margin")

    evaluations = 0
    lower = 0.0
    for upper in np.linspace(0, max_distance, grid_size)[1:]:
        evaluations += 1
        margin = margin_at(upper)
        if margin <= minimum_margin:
            lower = float(upper)
            continue
        upper = float(upper)
        while upper - lower > tolerance:
            middle = (lower + upper) / 2
            if middle == lower or middle == upper:
                break
            evaluations += 1
            middle_margin = margin_at(middle)
            if middle_margin > minimum_margin:
                upper, margin = middle, middle_margin
            else:
                lower = middle
        return {"success": True, "distance": upper, "margin": margin,
                "bracket_width": upper - lower, "evaluations": evaluations}
    return {"success": False, "distance": np.inf, "margin": None,
            "bracket_width": None, "evaluations": evaluations}


def rank_one_flip_distance(
    problem, u, sign, max_distance: float, *,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
) -> dict:
    """Premier basculement sur le rayon s·u·uᵀ, avec les règles de `search_target_on_ray`.

    Voir `first_flip_on_ray` pour la recherche et le résultat.
    """
    u = _check_unit_vector(u, len(problem["C"]))
    sign = _check_sign(sign)
    return first_flip_on_ray(
        lambda distance: rank_one_ray_margin(problem, u, sign, distance), max_distance,
        grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin,
    )


def flip_distance_gradient(problem, u, sign, distance) -> tuple[np.ndarray, float]:
    """Gradient riemannien de r*(u) sur la sphère, par le théorème des fonctions implicites.

    ``distance`` est la distance de basculement r*(u) déjà trouvée. Renvoie
    ``(gradient, ∂marge/∂r)`` où ``gradient = (I - u uᵀ) · (-(∂marge/∂u) / (∂marge/∂r))``.
    Si ∂marge/∂r <= 0, la formule ne s'applique pas (la marge ne monte pas en
    traversant le seuil) : le gradient renvoyé est ``None``.
    """
    u = _check_unit_vector(u, len(problem["C"]))
    _, gradient_u, derivative_r = rank_one_ray_margin_derivatives(problem, u, sign, distance)
    if not derivative_r > 0:
        return None, derivative_r
    euclidean = -gradient_u / derivative_r
    return project_on_sphere_tangent(u, euclidean), derivative_r


def project_on_sphere_tangent(u, vector) -> np.ndarray:
    """Projection (I - u uᵀ) v sur le plan tangent de la sphère en ``u``."""
    u = np.asarray(u, dtype=float)
    vector = np.asarray(vector, dtype=float)
    return vector - (u @ vector) * u


def retract_on_sphere(u, step) -> np.ndarray:
    """Rétraction : on avance de ``step`` (vecteur tangent) puis on renormalise."""
    moved = np.asarray(u, dtype=float) + np.asarray(step, dtype=float)
    norm = float(np.linalg.norm(moved))
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("the retraction is undefined for this step")
    return moved / norm


# ---------------------------------------------------------------------------
# 3. Descente de gradient riemannienne sur la sphère
# ---------------------------------------------------------------------------

def gradient_axis(model, C, target) -> tuple[np.ndarray, float]:
    """Axe ``u`` et signe ``s`` de la direction ``gradient_rank1`` du notebook 05."""
    eigenvalue, u, _ = dominant_rank_one(mdm_margin_gradient(model, C, target))
    return u, float(np.sign(eigenvalue))


def optimize_rank_one_direction(
    model, C, target, max_distance: float, *,
    initial_u=None, initial_sign=None, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
    grid_size: int = 65, tolerance: float = 1e-6, minimum_margin: float = 0.0,
) -> dict:
    """Cherche l'axe ``u`` (signe fixé) dont le rayon de rang 1 bascule le plus tôt.

    Départ : l'axe du gradient (`gradient_axis`) si ``initial_u`` n'est pas
    donné. À chaque itération :

    1. gradient riemannien g de r* (`flip_distance_gradient`) ;
    2. essai du pas u' = normaliser(u - t · g / ‖g‖) ;
    3. accepté si r*(u') <= r*(u) - armijo · t · ‖g‖ ; sinon t est divisé par
       2, au plus ``max_halvings`` fois ;
    4. après un pas accepté, le pas suivant part de min(2t, ``max_step``).

    Arrêt : ``max_iterations`` pas acceptés, gradient plus petit que
    ``gradient_tolerance``, aucune baisse trouvée, ou ∂marge/∂r <= 0.

    Un échec du rayon (pas de basculement dans le budget) compte comme une
    distance infinie et n'est jamais accepté. Si le point de départ échoue
    lui-même, aucune optimisation n'est faite (``success = False``).

    Renvoie ``u``, ``sign``, ``distance`` (r* final), ``initial_distance``,
    ``iterations`` (pas acceptés), ``evaluations`` (évaluations de la marge),
    ``stop_reason`` et ``history`` (r* après chaque pas accepté).
    """
    problem = prepare_rank_one_problem(model, C, target)
    if initial_u is None:
        initial_u, default_sign = gradient_axis(model, problem["C"], target)
        if initial_sign is None:
            initial_sign = default_sign
    if initial_sign is None:
        raise ValueError("initial_sign is required when initial_u is given")
    u = _check_unit_vector(initial_u, len(problem["C"]))
    sign = _check_sign(initial_sign)
    search = dict(grid_size=grid_size, tolerance=tolerance, minimum_margin=minimum_margin)
    return descend_on_sphere(
        lambda axis: rank_one_flip_distance(problem, axis, sign, max_distance, **search),
        lambda axis, distance: flip_distance_gradient(problem, axis, sign, distance),
        u, sign, max_iterations=max_iterations, initial_step=initial_step, max_step=max_step,
        max_halvings=max_halvings, armijo=armijo, gradient_tolerance=gradient_tolerance,
    )


def descend_on_sphere(
    flip_distance, flip_gradient, initial_u, sign, *, max_iterations: int = 30,
    initial_step: float = 0.1, max_step: float = 0.5, max_halvings: int = 10,
    armijo: float = 1e-4, gradient_tolerance: float = 1e-6,
) -> dict:
    """Descent loop of `optimize_rank_one_direction`, for any model.

    ``flip_distance(u)`` returns a dictionary with ``success``, ``distance``
    (``inf`` on failure) and ``evaluations``. ``flip_gradient(u, distance)``
    returns ``(gradient, slope)``: the Riemannian gradient of r* on the sphere,
    or ``None`` when the slope of the margin is not positive. The steps, the
    Armijo rule and the stop reasons are those of `optimize_rank_one_direction`.
    """
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValueError("max_iterations must be a non-negative integer")
    if not (0 < initial_step <= max_step) or not np.isfinite(max_step):
        raise ValueError("steps must satisfy 0 < initial_step <= max_step")
    u = np.asarray(initial_u, dtype=float)

    start = flip_distance(u)
    evaluations = start["evaluations"]
    result = {
        "success": start["success"], "u": u.copy(), "sign": sign,
        "distance": start["distance"], "initial_u": u.copy(),
        "initial_distance": start["distance"], "iterations": 0,
        "evaluations": evaluations, "stop_reason": "initial_failure",
        "history": [start["distance"]],
    }
    if not start["success"]:
        return result

    distance = start["distance"]
    step = initial_step
    stop_reason = "max_iterations"
    iterations = 0
    while iterations < max_iterations:
        gradient, derivative_r = flip_gradient(u, distance)
        if gradient is None:
            stop_reason = "non_positive_slope"
            break
        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm < gradient_tolerance:
            stop_reason = "stationary"
            break
        descent = -gradient / gradient_norm
        accepted = False
        trial_step = step
        for _ in range(max_halvings + 1):
            candidate = retract_on_sphere(u, trial_step * descent)
            found = flip_distance(candidate)
            evaluations += found["evaluations"]
            required = distance - armijo * trial_step * gradient_norm
            if found["success"] and found["distance"] <= required:
                accepted = True
                break
            trial_step /= 2
        if not accepted:
            stop_reason = "no_decrease"
            break
        u = candidate
        distance = found["distance"]
        iterations += 1
        result["history"].append(distance)
        step = min(2 * trial_step, max_step)

    result.update(u=u, distance=distance, iterations=iterations,
                  evaluations=evaluations, stop_reason=stop_reason)
    return result


# ---------------------------------------------------------------------------
# 4. Vérifications indépendantes
# ---------------------------------------------------------------------------

def rank_one_counterfactual(C, u, sign, distance) -> np.ndarray:
    """Covariance C(r) = C^1/2 exp(s r u uᵀ) C^1/2, recalculée avec `tangent_ray`."""
    u = np.asarray(u, dtype=float)
    return tangent_ray(C, _check_sign(sign) * np.outer(u, u), distance)


def margin_floor(model, C, target, minimum_margin: float = 0.0) -> float:
    """Plus petite distance AIRM possible d'un contrefactuel, de n'importe quel rang.

    Chaque distance AIRM varie d'au plus 1 par unité de déplacement (inégalité
    triangulaire), donc la marge varie d'au plus 2. Pour passer de la marge
    de départ m0 < 0 à ``minimum_margin``, il faut au moins
    (minimum_margin - m0) / 2.
    """
    start = mdm_margin(model, C, target)
    if start > minimum_margin:
        raise ValueError("the trial already reaches the minimum margin")
    return (minimum_margin - start) / 2
