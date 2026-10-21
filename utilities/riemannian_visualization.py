"""Visualiser des covariances en 2D en respectant leur géométrie.

Une covariance 22 × 22 ne se dessine pas directement. Deux approches :

- **MDS** (dans le notebook) : on calcule toutes les distances AIRM entre essais
  (`pairwise_airm_distances`), puis on cherche des points dans un plan dont les
  écarts imitent ces distances ;
- **t-SNE riemannienne** (`riemannian_tsne`) : on remplace chaque covariance par
  une petite covariance 2 × 2 (dessinable en 3D avec ses trois nombres a, b, c),
  en essayant de garder les mêmes **voisins proches**.

`trustworthiness_from_distances` note de 0 à 1 si les voisins sur le dessin
étaient vraiment voisins au départ. Ces cartes servent à explorer : elles
déforment toujours un peu la réalité.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pyriemann.geometry.distance import distance_riemann

from utilities.classification import validate_covariances


FloatArray = NDArray[np.float64]


def _validate_spd_matrices(matrices: FloatArray, *, min_count: int = 1) -> FloatArray:
    """`validate_covariances`, avec un nombre minimal de matrices."""
    matrices = validate_covariances(matrices)
    if len(matrices) < min_count:
        raise ValueError(f"at least {min_count} matrices are required")
    return matrices


def pairwise_airm_distances(matrices: FloatArray) -> FloatArray:
    """Tableau N × N des distances AIRM entre toutes les paires de covariances."""
    matrices = _validate_spd_matrices(matrices)
    n_matrices = len(matrices)
    distances = np.zeros((n_matrices, n_matrices), dtype=float)
    for i in range(n_matrices):
        for j in range(i + 1, n_matrices):  # symétrique : on calcule une moitié
            distances[i, j] = distances[j, i] = distance_riemann(matrices[i], matrices[j])
    return distances


def trustworthiness_from_distances(
    input_distances: FloatArray,
    embedding_distances: FloatArray,
    *,
    n_neighbors: int = 10,
) -> float:
    """Fiabilité d'une carte, de 0 à 1 (1 = parfait).

    Pour chaque point, on regarde ses ``n_neighbors`` plus proches voisins sur
    la carte. S'ils n'étaient pas parmi ses voisins dans les vraies distances,
    on pénalise, d'autant plus qu'ils étaient loin au départ. Une carte tirée
    au hasard donne environ 0,5.
    """
    input_distances = np.asarray(input_distances, dtype=float)
    embedding_distances = np.asarray(embedding_distances, dtype=float)
    if input_distances.ndim != 2 or input_distances.shape[0] != input_distances.shape[1]:
        raise ValueError("input_distances must be a square matrix")
    if embedding_distances.shape != input_distances.shape:
        raise ValueError("input and embedding distance matrices must have equal shape")
    n_samples = input_distances.shape[0]
    if not 1 <= n_neighbors < n_samples / 2:
        raise ValueError("n_neighbors must be positive and smaller than half the sample count")
    if not np.all(np.isfinite(input_distances)) or not np.all(np.isfinite(embedding_distances)):
        raise ValueError("distance matrices must contain only finite values")
    if not np.allclose(input_distances, input_distances.T) or not np.allclose(
        embedding_distances, embedding_distances.T
    ):
        raise ValueError("distance matrices must be symmetric")

    # Un point n'est pas son propre voisin.
    input_for_ordering = input_distances.copy()
    embedded_for_ordering = embedding_distances.copy()
    np.fill_diagonal(input_for_ordering, np.inf)
    np.fill_diagonal(embedded_for_ordering, np.inf)
    input_order = np.argsort(input_for_ordering, axis=1)
    input_neighbors = input_order[:, :n_neighbors]
    embedded_neighbors = np.argsort(embedded_for_ordering, axis=1)[:, :n_neighbors]

    # ranks[i, j] = rang de j parmi les voisins de i dans les vraies distances (1 = le plus proche).
    ranks = np.empty(input_distances.shape, dtype=int)
    for i, order in enumerate(input_order):
        ranks[i, order] = np.arange(1, n_samples + 1)
    np.fill_diagonal(ranks, 0)

    penalties = 0
    for i in range(n_samples):
        intruders = np.setdiff1d(embedded_neighbors[i], input_neighbors[i], assume_unique=True)
        penalties += np.sum(ranks[i, intruders] - n_neighbors)
    # Formule de Venna & Kaski (la même que sklearn.manifold.trustworthiness).
    normalization = n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1)
    return float(1 - 2 * penalties / normalization)


# ---------------------------------------------------------------------------
# Outils internes de la t-SNE riemannienne
# ---------------------------------------------------------------------------

def _spectral_function(matrices: FloatArray, function) -> FloatArray:
    """Applique une fonction (racine, log, exp…) à une matrice symétrique, via ses valeurs propres."""
    values, vectors = np.linalg.eigh((matrices + matrices.swapaxes(-1, -2)) / 2)
    transformed = function(values)
    return (vectors * transformed[..., None, :]) @ vectors.swapaxes(-1, -2)


def _airm_log_maps(bases: FloatArray, points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Pour chaque paire (base, point) : la direction qui mène de la base au point, et leur distance AIRM."""
    roots = _spectral_function(bases, np.sqrt)
    inverse_roots = _spectral_function(bases, lambda x: 1 / np.sqrt(x))
    whitened = inverse_roots[:, None] @ points[None, :] @ inverse_roots[:, None]
    whitened = (whitened + whitened.swapaxes(-1, -2)) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(whitened)
    if np.any(eigenvalues <= 0):
        raise FloatingPointError("AIRM logarithm encountered a non-SPD matrix")
    log_whitened = (eigenvectors * np.log(eigenvalues)[..., None, :]) @ eigenvectors.swapaxes(-1, -2)
    log_maps = roots[:, None] @ log_whitened @ roots[:, None]
    distances = np.linalg.norm(np.log(eigenvalues), axis=-1)
    return log_maps, distances


def _airm_exp_maps(bases: FloatArray, tangents: FloatArray) -> FloatArray:
    """Inverse de `_airm_log_maps` : part de chaque base et avance dans la direction donnée."""
    roots = _spectral_function(bases, np.sqrt)
    inverse_roots = _spectral_function(bases, lambda x: 1 / np.sqrt(x))
    whitened = inverse_roots @ tangents @ inverse_roots
    whitened = (whitened + whitened.swapaxes(-1, -2)) / 2
    return roots @ _spectral_function(whitened, np.exp) @ roots


def _conditional_probabilities(distances: FloatArray, perplexity: float) -> FloatArray:
    """Probabilités « j est voisin de i » à partir des distances d'origine (étape classique de t-SNE).

    Pour chaque point, on règle la largeur d'une cloche gaussienne par
    dichotomie, pour qu'il ait à peu près ``perplexity`` voisins effectifs.
    """
    n_samples = len(distances)
    target_entropy = np.log(perplexity)
    probabilities = np.zeros_like(distances)
    for i in range(n_samples):
        squared = np.square(distances[i])
        mask = np.arange(n_samples) != i
        beta, lower, upper = 1.0, -np.inf, np.inf  # beta = 1 / largeur de la cloche
        for _ in range(60):
            weights = np.exp(-beta * squared[mask])
            total = weights.sum()
            row = weights / total
            entropy = np.log(total) + beta * np.dot(squared[mask], row)
            difference = entropy - target_entropy
            if abs(difference) < 1e-5:
                break
            if difference > 0:  # trop de voisins : resserrer la cloche
                lower = beta
                beta = beta * 2 if np.isinf(upper) else (beta + upper) / 2
            else:  # pas assez : l'élargir
                upper = beta
                beta = beta / 2 if np.isinf(lower) else (beta + lower) / 2
        probabilities[i, mask] = row
    joint = probabilities + probabilities.T  # rendre la relation symétrique
    joint /= joint.sum()
    return joint


def riemannian_tsne(
    matrices: FloatArray,
    *,
    perplexity: float = 30.0,
    n_iter: int = 250,
    learning_rate: float = 0.05,
    random_state: int = 42,
) -> FloatArray:
    """Représente chaque covariance par une covariance 2 × 2, en gardant les voisins proches.

    D'après la t-SNE riemannienne de de Surrel et al. (TMLR, 2025) :

    1. on mesure qui est voisin de qui avec les distances AIRM d'origine ;
    2. on part de petites matrices 2 × 2 proches de l'identité ;
    3. à chaque itération, on déplace chaque matrice 2 × 2 (en restant SPD)
       pour que ses voisins sur la carte ressemblent à ses voisins d'origine.

    Comme toute t-SNE : résultat exploratoire, dépendant de la perplexité et de
    l'initialisation, sans garantie d'optimum.
    """
    matrices = _validate_spd_matrices(matrices, min_count=2)
    n_samples = len(matrices)
    if not np.isfinite(perplexity) or not 0 < perplexity <= n_samples - 1:
        raise ValueError("perplexity must be positive and no larger than sample count minus one")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    if learning_rate <= 0 or not np.isfinite(learning_rate):
        raise ValueError("learning_rate must be a finite positive number")

    # 1. Voisinages d'origine.
    input_distances = pairwise_airm_distances(matrices)
    joint_probabilities = _conditional_probabilities(input_distances, perplexity)

    # 2. Départ : petites perturbations aléatoires de l'identité 2 × 2.
    rng = np.random.default_rng(random_state)
    initial_tangents = rng.normal(scale=0.01, size=(n_samples, 2, 2))
    initial_tangents = (initial_tangents + initial_tangents.transpose(0, 2, 1)) / 2
    embedding = _airm_exp_maps(np.repeat(np.eye(2)[None], n_samples, axis=0), initial_tangents)

    # 3. Descente de gradient sur la carte.
    for _ in range(n_iter):
        log_maps, distances = _airm_log_maps(embedding, embedding)
        # Voisinages sur la carte (loi de Student : queues lourdes, comme t-SNE).
        inverse_tails = 1 / (1 + np.square(distances))
        unnormalized = inverse_tails.copy()
        np.fill_diagonal(unnormalized, 0)
        q = unnormalized / unnormalized.sum()
        # Attirer les vrais voisins, repousser les faux.
        weights = (joint_probabilities - q) * inverse_tails
        np.fill_diagonal(weights, 0)
        gradients = -4 * np.einsum("ij,ijab->iab", weights, log_maps)

        # Limiter la taille de chaque pas (mesurée en AIRM) pour rester stable.
        inverse_roots = _spectral_function(embedding, lambda x: 1 / np.sqrt(x))
        whitened_gradients = inverse_roots @ gradients @ inverse_roots
        norms = np.linalg.norm(whitened_gradients, axis=(1, 2))
        scales = np.minimum(1.0, 1.0 / np.maximum(norms, 1e-12))
        embedding = _airm_exp_maps(
            embedding, -learning_rate * scales[:, None, None] * gradients
        )
        embedding = (embedding + embedding.transpose(0, 2, 1)) / 2

    _validate_spd_matrices(embedding)
    return embedding


def spd_2x2_coordinates(matrices: FloatArray) -> FloatArray:
    """Trois nombres par matrice 2 × 2 [[a, b], [b, c]] pour la dessiner en 3D : (a, b, c)."""
    matrices = _validate_spd_matrices(matrices)
    if matrices.shape[1:] != (2, 2):
        raise ValueError("matrices must be 2x2 SPD matrices")
    return np.column_stack((matrices[:, 0, 0], matrices[:, 0, 1], matrices[:, 1, 1]))
