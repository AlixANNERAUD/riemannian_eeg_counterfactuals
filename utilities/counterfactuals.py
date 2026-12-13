"""Contrefactuels pour un MDM binaire : « que faut-il changer pour que le modèle change d'avis ? »

Petit lexique, sans formules :

- **Covariance d'un essai** : un tableau 22 × 22 (un par paire de capteurs) qui
  résume l'intensité de chaque capteur et la façon dont les capteurs varient
  ensemble. Ces tableaux sont « SPD » : ils décrivent une forme d'ellipsoïde
  valide, sans axe de taille nulle ou négative.
- **Distance AIRM** : la façon « naturelle » de mesurer l'écart entre deux
  covariances. Elle compare des rapports (doubler une variance compte autant
  que la diviser par deux) plutôt que des différences de valeurs.
- **MDM** : le classifieur garde une covariance moyenne (un « centre ») par
  classe et prédit la classe du centre le plus proche.
- **Marge** : distance au centre de la classe actuelle moins distance au centre
  de la classe visée. Négative = le modèle prédit encore la classe actuelle ;
  positive = il a basculé.
- **Direction / rayon** : on modifie une covariance en avançant en ligne droite
  « à la manière AIRM » dans une direction choisie. La distance parcourue est
  exactement la distance AIRM à la covariance de départ.
- **Coordonnées blanchies** : on regarde la covariance de départ comme si elle
  était parfaitement « ronde » (la matrice identité). Toutes les directions sont
  décrites dans ce repère propre à chaque essai.
- **Rang 1** : une direction faite d'un **seul axe** ``u`` (exprimé dans les
  coordonnées blanchies de l'essai, pas directement sur les électrodes). Sur les
  électrodes, elle se lit avec deux vecteurs liés (voir `pattern_and_filter`) :

  - le **filtre** ``w`` : la recette pour combiner les électrodes et lire un
    signal « virtuel ». C'est la puissance de **ce signal** qui est multipliée
    par e^{±r} ;
  - le **motif** ``v`` : la façon dont ce signal apparaît sur les électrodes.
    La covariance change exactement de (e^{±r} − 1) · v·vᵀ.

  C'est le motif qu'on affiche sur le scalp (convention habituelle en EEG, cf.
  Haufe et al., 2014) ; le filtre, lui, peut être centré sur d'autres électrodes.
  Rang 1 ne veut pas dire « un seul capteur », ni « une seule électrode
  modifiée » : toute combinaison qui « voit » le motif change un peu.

Ce module n'est **pas** R-PGD : chaque recherche suit une direction fixée à
l'avance, sans optimisation itérative.
"""

from __future__ import annotations

import numpy as np
from pyriemann.geometry.base import expm, invsqrtm, logm, sqrtm

from utilities.covariances import is_symmetric, validate_covariances

# ---------------------------------------------------------------------------
# 1. Briques géométriques
# ---------------------------------------------------------------------------

def _symmetric(matrix) -> np.ndarray:
    """Vérifie qu'une matrice est carrée, finie et symétrique, puis gomme les arrondis."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("expected a non-empty square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix must be finite")
    if not is_symmetric(matrix):  # même règle que validate_covariances
        raise ValueError("matrix must be symmetric")
    return (matrix + matrix.T) / 2


def _spd(matrix) -> np.ndarray:
    """Comme `_symmetric`, mais exige en plus une covariance valide (SPD)."""
    matrix = _symmetric(matrix)
    return validate_covariances(matrix[None])[0]


def whitened_log(C, target) -> np.ndarray:
    """Direction qui mène de ``C`` à ``target``, vue depuis ``C``.

    Intuition : on « arrondit » d'abord C (coordonnées blanchies), on regarde
    où tombe ``target`` dans ce repère, puis on prend un logarithme pour
    transformer « multiplier » en « ajouter ». Le résultat ``S`` est une
    matrice symétrique ordinaire :

    - avancer de ``S`` depuis C ramène exactement sur ``target`` ;
    - la taille de ``S`` (norme de Frobenius) est la distance AIRM entre les deux.

    Formule : S = log(C^-1/2 · target · C^-1/2).
    """
    C, target = _spd(C), _spd(target)
    if C.shape != target.shape:
        raise ValueError("C and target must have the same shape")
    inverse_root = invsqrtm(C)
    whitened = inverse_root @ target @ inverse_root
    return _symmetric(logm((whitened + whitened.T) / 2))


def tangent_ray(C, S, distance: float) -> np.ndarray:
    """Avance depuis ``C`` dans la direction ``S`` sur une distance AIRM donnée.

    Seule la direction de ``S`` compte (sa taille est normalisée à 1), et son
    signe aussi : ``S`` et ``-S`` partent dans des sens opposés. Le résultat
    reste toujours une covariance valide, sans correction.

    Formule : C(r) = C^1/2 · exp(r · S / ||S||) · C^1/2, à distance AIRM r de C.
    """
    C, S = _spd(C), _symmetric(S)
    if C.shape != S.shape:
        raise ValueError("C and S must have the same shape")
    norm = float(np.linalg.norm(S, "fro"))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("S must have finite non-zero Frobenius norm")
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("distance must be finite and non-negative")
    root = sqrtm(C)
    candidate = root @ expm(distance * (S / norm)) @ root
    return _spd((candidate + candidate.T) / 2)


def dominant_rank_one(S) -> tuple[float, np.ndarray, np.ndarray]:
    """Garde la partie la plus forte d'une direction ``S`` et jette le reste.

    Une direction symétrique se décompose en plusieurs « axes » indépendants
    (ses vecteurs propres), chacun avec une intensité signée (sa valeur
    propre). On garde l'axe d'intensité la plus grande **en valeur absolue**,
    avec son signe : positif = le signal correspondant gagne en puissance,
    négatif = il en perd (voir `pattern_and_filter` pour le lire sur les
    électrodes).

    Renvoie ``(intensité λ, vecteur u, matrice de rang 1 λ·u·uᵀ)``, avec ``u``
    dans les coordonnées blanchies de l'essai.

    Part du déplacement portée par cet axe : |λ| / ‖S‖ en **longueur**, ou
    λ² / ‖S‖² en **énergie** (longueur au carré, toujours plus petite).

    C'est un résumé géométrique de ``S``, pas une direction choisie pour
    faire basculer le modèle. Si deux axes ont presque la même intensité, le
    choix entre eux est fragile.
    """
    S = _symmetric(S)
    values, vectors = np.linalg.eigh(S)
    index = np.argmax(np.abs(values))
    eigenvalue = float(values[index])
    if eigenvalue == 0:
        raise ValueError("a zero tangent has no dominant direction")
    u = vectors[:, index]
    return eigenvalue, u, eigenvalue * np.outer(u, u)


def random_rank_one(rng, n_channels: int) -> np.ndarray:
    """Tire une direction de rang 1 au hasard : un axe ``u`` (coordonnées blanchies) et un sens."""
    u = rng.standard_normal(n_channels)
    u /= np.linalg.norm(u)
    return rng.choice([-1.0, 1.0]) * np.outer(u, u)


def pattern_and_filter(C, u) -> tuple[np.ndarray, np.ndarray]:
    """Traduit un axe ``u`` (coordonnées blanchies de ``C``) sur les électrodes.

    Renvoie ``(motif v, filtre w)`` :

    - ``w = C^-1/2 · u`` : le **filtre**. Le signal wᵀx (une somme pondérée des
      électrodes) a une puissance 1 dans l'essai d'origine ; le long du rayon
      de rang 1, cette puissance est multipliée par e^{±r} ;
    - ``v = C^1/2 · u = C · w`` : le **motif**. C'est la forme que prend ce
      signal sur les électrodes ; la covariance change de (e^{±r} − 1) · v·vᵀ.

    Le motif s'interprète sur le scalp ; le filtre non (il compense aussi le
    bruit des autres électrodes). Les deux peuvent pointer vers des électrodes
    différentes.
    """
    C = _spd(C)
    u = np.asarray(u, dtype=float)
    return sqrtm(C) @ u, invsqrtm(C) @ u


# ---------------------------------------------------------------------------
# 2. Le score du MDM
# ---------------------------------------------------------------------------

def _target_index(model, target) -> int:
    """Vérifie que le modèle convient (MDM AIRM, 2 classes) et renvoie la position de ``target``."""
    from pyriemann.classification import MDM

    if not isinstance(model, MDM) or not hasattr(model, "covmeans_"):
        raise ValueError("expected a fitted pyRiemann MDM")
    if model.metric != "riemann":
        raise ValueError("this prototype requires MDM(metric='riemann')")
    if len(model.classes_) != 2:
        raise ValueError("this prototype requires exactly two classes")
    matches = np.flatnonzero(model.classes_ == target)
    if len(matches) != 1:
        raise ValueError("target must be one of the model's classes")
    return int(matches[0])


def mdm_margin(model, C, target) -> float:
    """À quel point ``C`` est du côté de la classe ``target`` (> 0 = côté cible).

    marge = distance à l'autre centre − distance au centre cible.
    Ce n'est pas une probabilité, juste un écart de distances.
    """
    target_index = _target_index(model, target)
    distances = model.transform(_spd(C)[None])[0]
    return float(distances[1 - target_index] - distances[target_index])


def mdm_margin_gradient(model, C, target) -> np.ndarray:
    """Direction, depuis ``C``, qui fait monter la marge le plus vite.

    Intuition : pour s'éloigner d'un centre, il faut partir à l'opposé de la
    direction qui y mène ; pour s'approcher de l'autre, aller vers lui. Le
    gradient additionne ces deux envies (chacune ramenée à une taille 1) :

        G = (direction vers le centre cible) / (sa longueur)
          − (direction vers le centre actuel) / (sa longueur)

    C'est une information **locale** : elle vaut au point de départ, pas
    forcément tout le long du chemin.
    """
    target_index = _target_index(model, target)
    C = _spd(C)
    gradient = np.zeros_like(C)
    for index, sign in ((target_index, 1.0), (1 - target_index, -1.0)):
        L = whitened_log(C, model.covmeans_[index])
        norm = float(np.linalg.norm(L, "fro"))
        if norm == 0:
            raise ValueError("the margin is not differentiable at a class centre")
        gradient += sign * L / norm
    return _symmetric(gradient)


# ---------------------------------------------------------------------------
# 3. Chercher le point de basculement sur un rayon
# ---------------------------------------------------------------------------

def _check_search_settings(grid_size, tolerance) -> None:
    if not isinstance(grid_size, (int, np.integer)) or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")


def search_target_on_ray(
    model,
    C,
    S,
    target,
    max_distance: float,
    *,
    grid_size: int = 65,
    tolerance: float = 1e-6,
) -> dict:
    """Avance sur un rayon jusqu'à ce que le modèle prédise ``target``.

    Deux temps :

    1. **Grille** : on teste ``grid_size`` points régulièrement espacés entre
       0 et ``max_distance`` (le « budget ») et on s'arrête au premier point
       où le modèle a basculé.
    2. **Dichotomie** : entre ce point et le précédent, on coupe l'intervalle
       en deux jusqu'à une largeur ``tolerance``, pour trouver le basculement
       plus précisément.

    Renvoie un dictionnaire : ``success``, la ``covariance`` trouvée (juste du
    côté cible), sa ``distance`` AIRM à C, sa ``margin``, la largeur finale de
    l'intervalle et le nombre d'évaluations du modèle.

    Limites : un basculement très bref entre deux points de grille peut être
    manqué, et le point trouvé n'est pas garanti le plus proche possible. Un
    échec veut seulement dire « rien trouvé sur ce rayon dans ce budget ».
    """
    _target_index(model, target)
    C = _spd(C)
    tangent_ray(C, S, 0)  # valide S avant de commencer
    if model.predict(C[None])[0] == target:
        raise ValueError("target must differ from the initial prediction")
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be finite and positive")
    _check_search_settings(grid_size, tolerance)

    evaluations = 0

    def evaluate(distance):
        """Covariance à cette distance, et a-t-elle basculé ?"""
        nonlocal evaluations
        evaluations += 1
        matrix = tangent_ray(C, S, distance)
        margin = mdm_margin(model, matrix, target)
        reached = model.predict(matrix[None])[0] == target and margin > 0
        return reached, matrix, margin

    lower = 0.0  # dernier point testé où le modèle n'a pas encore basculé
    for upper in np.linspace(0, max_distance, grid_size)[1:]:
        reached, candidate, margin = evaluate(upper)
        if not reached:
            lower = float(upper)
            continue
        # Basculement entre `lower` et `upper` : on resserre l'intervalle.
        while upper - lower > tolerance:
            middle = (lower + upper) / 2
            if middle == lower or middle == upper:
                break  # limite de précision des nombres à virgule atteinte
            middle_reached, middle_C, middle_margin = evaluate(middle)
            if middle_reached:
                upper, candidate, margin = middle, middle_C, middle_margin
            else:
                lower = middle
        return {
            "success": True,
            "covariance": candidate,
            "distance": float(upper),
            "margin": margin,
            "bracket_width": float(upper - lower),
            "evaluations": evaluations,
        }
    return {
        "success": False,
        "covariance": None,
        "distance": None,
        "margin": None,
        "bracket_width": None,
        "evaluations": evaluations,
    }


# ---------------------------------------------------------------------------
# 4. Expériences sur tous les essais bien classés
# ---------------------------------------------------------------------------

def _correctly_classified_trials(model, X_test, y_test):
    """Pour chaque essai test bien classé : (indice, covariance, classe prédite, classe cible).

    La cible est toujours l'autre classe. Le modèle n'est jamais réentraîné.
    """
    if not hasattr(model, 'classes_') or len(model.classes_) == 0:
        raise ValueError('expected a fitted binary AIRM MDM')
    _target_index(model, model.classes_[0])
    matrices = validate_covariances(X_test, expected_channels=model.covmeans_.shape[1])
    labels = np.asarray(y_test)
    if labels.ndim != 1 or len(labels) != len(matrices):
        raise ValueError('X_test and y_test must have aligned trials')
    if not np.isin(labels, model.classes_).all():
        raise ValueError('test labels must belong to the fitted classes')
    predictions = model.predict(matrices)
    for index in np.flatnonzero(predictions == labels):
        initial = predictions[index]
        target = model.classes_[model.classes_ != initial][0]
        yield int(index), matrices[index], initial, target


def evaluate_mdm_counterfactuals(
    model, X_test, y_test, *, grid_size: int = 65, tolerance: float = 1e-6,
) -> list[dict]:
    """Pour chaque essai bien classé : le trajet vers l'autre centre, puis sa partie rang 1.

    Étapes par essai (une ligne de résultats par essai, même en cas d'échec) :

    1. **Référence** : avancer vers le centre de l'autre classe jusqu'au
       basculement. Le budget est la distance jusqu'à ce centre.
    2. **Partie rang 1** : garder l'axe le plus fort de ce déplacement
       (`dominant_rank_one`).
       - *projection* : cet axe seul, à son intensité d'origine, suffit-il ?
       - *recherche* : en avançant plus loin sur cet axe (même budget), le
         modèle bascule-t-il ?
    3. **Profils capteurs** : poids de chaque électrode dans le motif ``v``
       (``sensor_profile``) et dans le filtre ``w`` (``filter_profile``) de
       l'axe retenu (voir `pattern_and_filter`), gardés même si la recherche échoue.

    ``retained_energy`` / ``retained_length`` : part du déplacement portée par
    l'axe, en énergie (λ²/‖S‖²) et en longueur (|λ|/‖S‖).
    ``variance_factor`` : facteur appliqué à la puissance du signal lu par le
    filtre ``w`` au basculement (pas à la puissance des électrodes).

    Valeurs manquantes : ``None`` pour un test non effectué, ``NaN`` pour une
    distance ou un ratio impossible à calculer (jamais 0 ni l'infini).
    Colonne ``status`` : ``ok``, ``rank1_not_found``, ``reference_not_found``
    ou ``<étape>_error`` (le message est dans ``error``).
    """
    _check_search_settings(grid_size, tolerance)
    search = dict(grid_size=grid_size, tolerance=tolerance)
    records = []
    for index, C, initial, target in _correctly_classified_trials(model, X_test, y_test):
        row = {
            'trial_index': index, 'initial_class': initial, 'target_class': target,
            'reference_success': False, 'projection_success': None, 'rank1_success': None,
            'budget': np.nan, 'reference_distance': np.nan, 'projection_distance': np.nan,
            'rank1_distance': np.nan, 'ratio': np.nan,
            'retained_energy': np.nan, 'retained_length': np.nan,
            'eigenvalue': np.nan, 'spectral_gap': np.nan, 'variance_factor': np.nan,
            'reference_margin': np.nan, 'rank1_margin': np.nan,
            'sensor_profile': None, 'filter_profile': None,
            'status': 'reference_not_found', 'error': '',
        }
        stage = 'reference'
        try:
            # 1. Référence : droit vers le centre de la classe cible.
            S = whitened_log(C, model.covmeans_[_target_index(model, target)])
            row['budget'] = float(np.linalg.norm(S, 'fro'))
            reference = search_target_on_ray(model, C, S, target, row['budget'], **search)
            row['reference_success'] = reference['success']
            if not reference['success']:
                records.append(row)
                continue
            row['reference_distance'] = reference['distance']
            row['reference_margin'] = reference['margin']

            # 2. Axe le plus fort du déplacement trouvé.
            stage = 'rank1'
            S_cf = whitened_log(C, reference['covariance'])
            eigenvalue, u, S1 = dominant_rank_one(S_cf)
            row['eigenvalue'] = eigenvalue
            row['projection_distance'] = abs(eigenvalue)
            # Part du déplacement portée par cet axe (énergie et longueur), et écart avec le 2e axe.
            magnitudes = np.sort(np.abs(np.linalg.eigvalsh(S_cf)))[::-1]
            row['retained_energy'] = float(eigenvalue**2 / np.sum(magnitudes**2))
            row['retained_length'] = float(np.sqrt(row['retained_energy']))
            row['spectral_gap'] = float(
                (magnitudes[0] - magnitudes[1]) / magnitudes[0]
            ) if len(magnitudes) > 1 else 1.0

            # 3. Retour aux électrodes : motif v (forme sur le scalp) et filtre w.
            v, w = pattern_and_filter(C, u)
            row['sensor_profile'] = v**2 / np.sum(v**2)
            row['filter_profile'] = w**2 / np.sum(w**2)

            # 2a. Projection : l'axe seul, à son intensité d'origine.
            projected = tangent_ray(C, S1, abs(eigenvalue))
            row['projection_success'] = bool(
                model.predict(projected[None])[0] == target
                and mdm_margin(model, projected, target) > 0
            )
            # 2b. Recherche : même axe, intensité libre jusqu'au budget.
            result = search_target_on_ray(model, C, S1, target, row['budget'], **search)
            row['rank1_success'] = result['success']
            row['status'] = 'ok' if result['success'] else 'rank1_not_found'
            if result['success']:
                row['rank1_distance'] = result['distance']
                row['rank1_margin'] = result['margin']
                row['ratio'] = result['distance'] / reference['distance']
                # Facteur appliqué à la puissance du signal lu par le filtre w (×e^r ou ×e^-r).
                row['variance_factor'] = float(np.exp(np.sign(eigenvalue) * result['distance']))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            row['status'] = stage + '_error'
            row['error'] = f'{type(error).__name__}: {error}'
        records.append(row)
    return records


def compare_rank_one_directions(
    model, X_test, y_test, *, n_random: int = 20, seed: int = 0,
    grid_size: int = 65, tolerance: float = 1e-6,
) -> list[dict]:
    """Met plusieurs directions en concurrence, à règles identiques, sur chaque essai bien classé.

    Même budget pour toutes (distance au centre de l'autre classe), une seule
    recherche par direction, direction et signe fixés :

    - ``reference`` : droit vers le centre de l'autre classe (tous les axes) ;
    - ``dominant`` : l'axe le plus fort de ce trajet (rang 1) ;
    - ``dominant_flipped`` : le même axe, dans l'autre sens ;
    - ``gradient`` : la direction qui fait monter la marge le plus vite (tous les axes) ;
    - ``gradient_rank1`` : l'axe le plus fort du gradient, c.-à-d. la meilleure
      direction de rang 1 **au point de départ** ;
    - ``random`` : ``n_random`` directions de rang 1 tirées au hasard. Le tirage
      dépend seulement de ``seed`` et de la position de l'essai dans ``X_test`` :
      changer de modèle (donc les essais sélectionnés) ne change pas les
      directions tirées pour un essai donné.

    Pour chaque direction : ``<nom>_success`` et ``<nom>_distance`` (NaN si
    échec). Les directions aléatoires sont résumées par essai : part de
    succès, distance médiane et minimale parmi les succès.
    ``dominant_gradient_cosine`` mesure la ressemblance entre les deux axes de
    rang 1 (0 = perpendiculaires, 1 = identiques ; deux axes tirés au hasard en
    dimension 22 donnent typiquement ~0,15).
    Colonnes ``status`` (``ok`` ou ``error``) et ``error`` : un essai qui
    provoque une erreur numérique est signalé sans arrêter les autres.
    """
    _check_search_settings(grid_size, tolerance)
    if not isinstance(n_random, (int, np.integer)) or n_random < 0:
        raise ValueError('n_random must be a non-negative integer')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a non-negative integer')
    search = dict(grid_size=grid_size, tolerance=tolerance)
    # Même colonnes pour toutes les lignes, même quand un essai échoue.
    empty = {f'{name}_{field}': (False if field == 'success' else np.nan)
             for name in _COMPARED_DIRECTIONS for field in ('success', 'distance')}
    empty.update(budget=np.nan, dominant_gradient_cosine=np.nan, random_n=n_random,
                 random_success_fraction=np.nan, random_median_distance=np.nan,
                 random_min_distance=np.nan)
    records = []
    for index, C, initial, target in _correctly_classified_trials(model, X_test, y_test):
        row = {
            'trial_index': index, 'initial_class': initial, 'target_class': target,
            **empty, 'status': 'ok', 'error': '',
        }
        try:
            row.update(_compare_directions_on_trial(
                model, C, target, np.random.default_rng([seed, index]), n_random, search,
            ))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            row['status'] = 'error'
            row['error'] = f'{type(error).__name__}: {error}'
        records.append(row)
    return records


_COMPARED_DIRECTIONS = ('reference', 'dominant', 'gradient', 'gradient_rank1', 'dominant_flipped')


def _compare_directions_on_trial(model, C, target, rng, n_random, search) -> dict:
    """Toutes les directions de `compare_rank_one_directions` pour un seul essai."""
    S = whitened_log(C, model.covmeans_[_target_index(model, target)])
    budget = float(np.linalg.norm(S, 'fro'))
    gradient = mdm_margin_gradient(model, C, target)
    _, u_dominant, S_dominant = dominant_rank_one(S)
    _, u_gradient, S_gradient = dominant_rank_one(gradient)
    directions = {
        'reference': S,
        'dominant': S_dominant,
        'gradient': gradient,
        'gradient_rank1': S_gradient,
        'dominant_flipped': -S_dominant,
    }
    row = {'budget': budget}
    for name, direction in directions.items():
        result = search_target_on_ray(model, C, direction, target, budget, **search)
        row[f'{name}_success'] = result['success']
        row[f'{name}_distance'] = result['distance'] if result['success'] else np.nan
    # Valeur absolue : u et -u donnent la même matrice u·uᵀ.
    row['dominant_gradient_cosine'] = float(abs(u_dominant @ u_gradient))

    random_distances = []
    for _ in range(n_random):
        result = search_target_on_ray(
            model, C, random_rank_one(rng, len(C)), target, budget, **search,
        )
        if result['success']:
            random_distances.append(result['distance'])
    row['random_n'] = n_random
    row['random_success_fraction'] = len(random_distances) / n_random if n_random else np.nan
    row['random_median_distance'] = float(np.median(random_distances)) if random_distances else np.nan
    row['random_min_distance'] = float(np.min(random_distances)) if random_distances else np.nan
    return row


# ---------------------------------------------------------------------------
# 6. Centres et budget d'un essai
# ---------------------------------------------------------------------------

def centres_by_label(model) -> dict:
    """Associe chaque étiquette de classe d'un MDM ajusté à son centre."""
    return dict(zip(model.classes_, model.covmeans_))


def centres_by_code(model, classes) -> dict:
    """Associe le code entier de chaque classe (sa position dans ``classes``) à son centre MDM."""
    by_label = centres_by_label(model)
    return {code: by_label[label] for code, label in enumerate(classes)}


def other_class(classes, label):
    """Renvoie l'autre classe d'un problème à deux classes."""
    others = [candidate for candidate in classes if candidate != label]
    if len(others) != 1:
        raise ValueError("other_class needs exactly two classes")
    return others[0]


def distance_to_centre(C, centre) -> float:
    """Distance AIRM entre un essai et un centre : le budget d'un contrefactuel vers ce centre."""
    return float(np.linalg.norm(whitened_log(C, centre)))
