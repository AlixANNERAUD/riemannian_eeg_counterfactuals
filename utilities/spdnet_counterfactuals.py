"""Contrefactuels de rang 1 pour un SPDNet binaire (prototype, sur le modèle du MDM).

Même idée que `utilities/counterfactuals.py`, mais le modèle à faire changer
d'avis est un SPDNet entraîné puis **gelé** (ses poids ne bougent plus).

Différences avec le MDM, sans formules :

- **Marge** : le réseau donne un score par classe (« logit »). La marge vers la
  cible est score(cible) − score(classe actuelle). Négative = le réseau garde
  sa réponse ; positive = il a basculé. Ce n'est pas une probabilité.
- **Gradient** : pour le MDM, la direction qui fait monter la marge le plus
  vite se calcule à la main. Pour SPDNet, on la fait calculer par PyTorch
  (dérivation automatique), dans les **mêmes coordonnées blanchies** que pour
  le MDM : on écrit C(S) = C^1/2 · exp(S) · C^1/2 et on dérive la marge par
  rapport à S en S = 0. Le résultat est une matrice symétrique, comparable au
  gradient du MDM ; on peut donc lui appliquer `dominant_rank_one`.
- **Précision** : le réseau est entraîné en float32 (comme au notebook 04),
  puis copié en float64 pour les gradients et les recherches. Attention :
  la couche ReEig de spd-learn choisit son seuil (le plancher des valeurs
  propres) **selon la précision** (~1,2·10⁻³ en float32, ~2·10⁻¹² en
  float64). `freeze_spdnet_float64` fixe donc le seuil float32 dans la copie
  pour que ce soit bien la même fonction.
- **Points délicats** : ReEig prend max(λ, seuil) : la fonction a un « coude »
  au seuil, où la dérivée n'existe pas. `reeig_headroom` mesure à quelle
  distance du seuil sont les valeurs propres, pour savoir si cela compte.

Ce module réutilise les rayons et les outils de rang 1 du module MDM ; ce
n'est **pas** R-PGD, sauf `iterative_rank_one`, qui recalcule le gradient à
chaque pas (variante gloutonne, voir sa docstring).
"""

from __future__ import annotations

import copy

import numpy as np
from pyriemann.geometry.base import sqrtm

from utilities.classification import validate_covariances
from utilities.counterfactuals import (
    _check_search_settings,
    _spd,
    _symmetric,
    dominant_rank_one,
    random_rank_one,
    tangent_ray,
    whitened_log,
)


def _torch():
    import torch
    return torch


# ---------------------------------------------------------------------------
# 1. Geler le réseau et lire ses scores
# ---------------------------------------------------------------------------

def freeze_spdnet_float64(model):
    """Copie gelée du réseau, en float64, avec le **même** seuil ReEig qu'en float32.

    Le modèle d'origine n'est pas modifié. La copie est en mode évaluation et
    ses poids ne demandent plus de gradient : seules les entrées en auront.
    """
    torch = _torch()
    from spd_learn.functional.numerical import get_epsilon
    from spd_learn.modules import ReEig

    frozen = copy.deepcopy(model).to("cpu").double().eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    float32_threshold = get_epsilon(torch.float32, "eigval_clamp")
    for module in frozen.modules():
        if isinstance(module, ReEig) and module._use_dynamic_threshold:
            module._use_dynamic_threshold = False
            module.threshold_ = torch.tensor(float32_threshold, dtype=torch.float64)
    return frozen


def spdnet_logits(model, matrices) -> np.ndarray:
    """Scores (logits) du réseau pour une pile de covariances, en float64."""
    torch = _torch()
    dtype = next(model.parameters()).dtype
    batch = torch.as_tensor(np.asarray(matrices, dtype=float), dtype=dtype)
    with torch.no_grad():
        return model(batch).double().numpy()


def spdnet_margin(model, C, target: int) -> float:
    """marge = score(cible) − score(autre classe), pour un réseau à 2 sorties."""
    logits = spdnet_logits(model, _spd(C)[None])[0]
    if len(logits) != 2:
        raise ValueError("this prototype requires exactly two outputs")
    return float(logits[target] - logits[1 - target])


def reeig_headroom(model, C) -> list[float]:
    """Pour chaque couche ReEig : plus petite valeur propre reçue / seuil.

    Proche de 1 (ou moins) = on est au « coude » de ReEig, où la marge n'est
    pas dérivable et où le gradient peut sauter. Très grand = pas de souci.
    """
    torch = _torch()
    from spd_learn.modules import ReEig

    ratios, hooks = [], []

    def record(module, inputs, _output):
        smallest = torch.linalg.eigvalsh(inputs[0]).min().item()
        ratios.append(smallest / float(module._get_threshold(inputs[0])))

    for module in model.modules():
        if isinstance(module, ReEig):
            hooks.append(module.register_forward_hook(record))
    try:
        spdnet_logits(model, _spd(C)[None])
    finally:
        for hook in hooks:
            hook.remove()
    return ratios


# ---------------------------------------------------------------------------
# 2. Le gradient, dans les coordonnées blanchies de l'essai
# ---------------------------------------------------------------------------

def spdnet_margin_gradient(model, C, target: int) -> np.ndarray:
    """Direction, depuis ``C``, qui fait monter la marge le plus vite (coordonnées blanchies).

    On fait calculer par PyTorch la dérivée de S ↦ marge(C^1/2 · exp(S) · C^1/2)
    en S = 0. Cette dérivée est ensuite rendue symétrique (seule sa partie
    symétrique compte pour une direction symétrique). C'est l'équivalent, pour
    SPDNet, de `mdm_margin_gradient`. Information **locale**, comme pour le MDM.
    """
    torch = _torch()
    C = _spd(C)
    dtype = next(model.parameters()).dtype
    root = torch.as_tensor(sqrtm(C), dtype=dtype)
    S = torch.zeros_like(root, requires_grad=True)
    moved = root @ torch.linalg.matrix_exp(S) @ root
    logits = model(((moved + moved.T) / 2)[None])[0]
    if logits.shape[0] != 2:
        raise ValueError("this prototype requires exactly two outputs")
    (logits[target] - logits[1 - target]).backward()
    gradient = S.grad.double().numpy()
    return _symmetric((gradient + gradient.T) / 2)


def finite_difference_check(model, C, target: int, direction, steps=(1e-2, 1e-3, 1e-4, 1e-5)):
    """Compare la pente donnée par le gradient à une pente mesurée « à la main ».

    Pente mesurée : (marge un peu en avant − marge un peu en arrière) / (2 × pas),
    le long du rayon de direction ``direction`` (normalisée). Renvoie la pente
    prédite et, pour chaque pas, la pente mesurée.
    """
    direction = _symmetric(direction)
    direction = direction / np.linalg.norm(direction)
    predicted = float(np.sum(spdnet_margin_gradient(model, C, target) * direction))
    measured = {}
    for h in steps:
        forward = spdnet_margin(model, tangent_ray(C, direction, h), target)
        backward = spdnet_margin(model, tangent_ray(C, -direction, h), target)
        measured[h] = (forward - backward) / (2 * h)
    return predicted, measured


# ---------------------------------------------------------------------------
# 3. Chercher le premier basculement sur un rayon (grille puis dichotomie)
# ---------------------------------------------------------------------------

def search_target_on_ray_spdnet(
    model, C, S, target: int, max_distance: float, *, grid_size: int = 65, tolerance: float = 1e-6,
) -> dict:
    """Comme `search_target_on_ray` (MDM), mais pour SPDNet.

    Grille de ``grid_size`` points entre 0 et ``max_distance`` (évaluée en un
    seul passage du réseau), premier point où marge > 0, puis dichotomie
    jusqu'à ``tolerance``. Mêmes limites que pour le MDM : un basculement bref
    entre deux points de grille peut être manqué ; rien ne garantit le point
    le plus proche.
    """
    C = _spd(C)
    tangent_ray(C, S, 0)  # valide S
    if spdnet_margin(model, C, target) > 0:
        raise ValueError("target must differ from the initial prediction")
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    _check_search_settings(grid_size, tolerance)

    grid = np.linspace(0, max_distance, grid_size)[1:]
    points = np.stack([tangent_ray(C, S, r) for r in grid])
    logits = spdnet_logits(model, points)
    margins = logits[:, target] - logits[:, 1 - target]
    evaluations = len(grid)
    hits = np.flatnonzero(margins > 0)
    if not len(hits):
        return {"success": False, "covariance": None, "distance": None, "margin": None,
                "evaluations": evaluations}
    first = hits[0]
    lower = 0.0 if first == 0 else float(grid[first - 1])
    upper, candidate, margin = float(grid[first]), points[first], float(margins[first])
    while upper - lower > tolerance:
        middle = (lower + upper) / 2
        if middle in (lower, upper):
            break
        middle_C = tangent_ray(C, S, middle)
        middle_margin = spdnet_margin(model, middle_C, target)
        evaluations += 1
        if middle_margin > 0:
            upper, candidate, margin = middle, middle_C, middle_margin
        else:
            lower = middle
    return {"success": True, "covariance": candidate, "distance": upper, "margin": margin,
            "evaluations": evaluations}


# ---------------------------------------------------------------------------
# 4. Variante itérative (type R-PGD, mais un seul axe à chaque pas)
# ---------------------------------------------------------------------------

def iterative_rank_one(model, C, target: int, step: float, max_steps: int) -> dict:
    """Avance par petits pas de rang 1, en recalculant le gradient à chaque pas.

    À chaque pas : gradient au point courant (dans ses propres coordonnées
    blanchies), on garde son axe le plus fort (signé), on avance de ``step``
    (distance AIRM) sur cet axe. On s'arrête au premier basculement ; le
    dernier pas est raccourci par dichotomie.

    Attention : chaque pas est de rang 1, mais **la somme des pas ne l'est
    plus** (axes différents à chaque pas). On renvoie donc aussi le « rang
    effectif » du changement total et la part de sa longueur portée par son
    axe le plus fort. Pas de projection sur une boule : le budget sert
    seulement à borner le nombre de pas.
    """
    C0 = _spd(C)
    current = C0
    for k in range(1, max_steps + 1):
        _, _, axis = dominant_rank_one(spdnet_margin_gradient(model, current, target))
        # grid_size=2 : on teste seulement le bout du pas, puis dichotomie s'il a basculé.
        result = search_target_on_ray_spdnet(model, current, axis, target, step, grid_size=2)
        if result["success"]:
            final = result["covariance"]
            total = whitened_log(C0, final)
            values = np.sort(np.abs(np.linalg.eigvalsh(total)))[::-1]
            return {
                "success": True, "steps": k, "covariance": final,
                "distance": float(np.linalg.norm(total)),  # distance AIRM au départ
                "path_length": (k - 1) * step + result["distance"],
                "effective_rank": int(np.sum(values > 0.01 * values[0])),
                "dominant_share": float(values[0] / np.linalg.norm(values)),
            }
        current = tangent_ray(current, axis, step)
    return {"success": False, "steps": max_steps, "covariance": None, "distance": None,
            "path_length": None, "effective_rank": None, "dominant_share": None}


# ---------------------------------------------------------------------------
# 5. Comparer les directions sur tous les essais bien classés
# ---------------------------------------------------------------------------

SPDNET_DIRECTIONS = ("reference", "gradient", "gradient_rank1", "gradient_rank1_flipped")


def compare_spdnet_directions(
    model, X_test, y_test, budget_centres, *, budget_factor: float = 1.0,
    n_random: int = 20, seed: int = 0, grid_size: int = 65, tolerance: float = 1e-6,
) -> list[dict]:
    """Met les directions en concurrence sur chaque essai test bien classé par SPDNet.

    ``y_test`` : classes entières (0, 1), comme à la sortie du réseau.
    ``budget_centres[c]`` : centre MDM (appris sur l'entraînement) de la classe
    ``c``. Budget = ``budget_factor`` × distance AIRM de l'essai au centre de
    l'autre classe, comme au notebook 05, pour que les chiffres se comparent.

    Directions (même budget, une recherche par direction, sens fixé) :
    ``reference`` (droit vers le centre MDM de l'autre classe), ``gradient``,
    ``gradient_rank1`` (axe le plus fort du gradient), son sens inverse, et
    ``n_random`` directions de rang 1 tirées au hasard (même tirage que pour
    le MDM : il dépend seulement de ``seed`` et de la position de l'essai).
    """
    matrices = validate_covariances(X_test)
    labels = np.asarray(y_test)
    predictions = spdnet_logits(model, matrices).argmax(axis=1)
    search = dict(grid_size=grid_size, tolerance=tolerance)
    records = []
    for index in np.flatnonzero(predictions == labels):
        C, initial = matrices[index], int(predictions[index])
        target = 1 - initial
        # Mêmes colonnes pour toutes les lignes, même quand un essai échoue.
        row = {"trial_index": int(index), "initial_class": initial, "target_class": target,
               **{f"{name}_{field}": (False if field == "success" else np.nan)
                  for name in SPDNET_DIRECTIONS for field in ("success", "distance")},
               "random_success_fraction": np.nan, "random_median_distance": np.nan,
               "status": "ok", "error": ""}
        try:
            S_reference = whitened_log(C, budget_centres[target])
            budget = budget_factor * float(np.linalg.norm(S_reference))
            gradient = spdnet_margin_gradient(model, C, target)
            eigenvalue, u, S_rank1 = dominant_rank_one(gradient)
            magnitudes = np.sort(np.abs(np.linalg.eigvalsh(gradient)))[::-1]
            row.update(
                budget=budget, initial_margin=spdnet_margin(model, C, target),
                gradient_norm=float(np.linalg.norm(gradient)),
                gradient_rank1_share=float(abs(eigenvalue) / np.linalg.norm(gradient)),
                spectral_gap=float((magnitudes[0] - magnitudes[1]) / magnitudes[0]),
                reeig_min_headroom=float(min(reeig_headroom(model, C))),
            )
            directions = {"reference": S_reference, "gradient": gradient,
                          "gradient_rank1": S_rank1, "gradient_rank1_flipped": -S_rank1}
            for name, direction in directions.items():
                result = search_target_on_ray_spdnet(model, C, direction, target, budget, **search)
                row[f"{name}_success"] = result["success"]
                row[f"{name}_distance"] = result["distance"] if result["success"] else np.nan
            rng = np.random.default_rng([seed, int(index)])
            random_distances = []
            for _ in range(n_random):
                result = search_target_on_ray_spdnet(
                    model, C, random_rank_one(rng, len(C)), target, budget, **search)
                if result["success"]:
                    random_distances.append(result["distance"])
            row["random_success_fraction"] = len(random_distances) / n_random if n_random else np.nan
            row["random_median_distance"] = float(np.median(random_distances)) if random_distances else np.nan
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        records.append(row)
    return records
