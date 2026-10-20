"""Geometry-aware dimensionality reduction helpers for SPD matrices."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pyriemann.geometry.distance import distance_riemann


FloatArray = NDArray[np.float64]


def _validate_spd_matrices(matrices: FloatArray, *, min_count: int = 1) -> FloatArray:
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("matrices must have shape (n_matrices, n_channels, n_channels)")
    if len(matrices) < min_count:
        raise ValueError(f"at least {min_count} matrices are required")
    if not np.all(np.isfinite(matrices)):
        raise ValueError("matrices must contain only finite values")
    if not np.allclose(matrices, matrices.transpose(0, 2, 1), atol=1e-10):
        raise ValueError("all matrices must be symmetric")
    if np.any(np.linalg.eigvalsh(matrices) <= 0):
        raise ValueError("all matrices must be positive definite")
    return matrices


def pairwise_airm_distances(matrices: FloatArray) -> FloatArray:
    """Return the symmetric matrix of pairwise affine-invariant distances."""
    matrices = _validate_spd_matrices(matrices)
    n_matrices = len(matrices)
    distances = np.zeros((n_matrices, n_matrices), dtype=float)
    for i in range(n_matrices):
        for j in range(i + 1, n_matrices):
            distance = distance_riemann(matrices[i], matrices[j])
            distances[i, j] = distances[j, i] = distance
    return distances


def trustworthiness_from_distances(
    input_distances: FloatArray,
    embedding_distances: FloatArray,
    *,
    n_neighbors: int = 10,
) -> float:
    """Score whether output neighbors were also neighbors in the input metric."""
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

    input_for_ordering = input_distances.copy()
    embedded_for_ordering = embedding_distances.copy()
    np.fill_diagonal(input_for_ordering, np.inf)
    np.fill_diagonal(embedded_for_ordering, np.inf)
    input_neighbors = np.argsort(input_for_ordering, axis=1)[:, :n_neighbors]
    embedded_neighbors = np.argsort(embedded_for_ordering, axis=1)[:, :n_neighbors]
    ranks = np.empty(input_distances.shape, dtype=int)
    for i, order in enumerate(np.argsort(input_for_ordering, axis=1)):
        ranks[i, order] = np.arange(1, n_samples + 1)
    np.fill_diagonal(ranks, 0)
    penalties = 0
    for i in range(n_samples):
        unexpected = np.setdiff1d(embedded_neighbors[i], input_neighbors[i], assume_unique=True)
        penalties += np.sum(ranks[i, unexpected] - n_neighbors)
    normalization = 2 * n_samples * n_neighbors * (2 * n_samples - 3 * n_neighbors - 1)
    return float(1 - 2 * penalties / normalization)


def _spectral_function(matrices: FloatArray, function) -> FloatArray:
    values, vectors = np.linalg.eigh((matrices + matrices.swapaxes(-1, -2)) / 2)
    transformed = function(values)
    return (vectors * transformed[..., None, :]) @ vectors.swapaxes(-1, -2)


def _airm_log_maps(bases: FloatArray, points: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute Log_base(point) and the corresponding pairwise AIRM distances."""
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
    roots = _spectral_function(bases, np.sqrt)
    inverse_roots = _spectral_function(bases, lambda x: 1 / np.sqrt(x))
    whitened = inverse_roots @ tangents @ inverse_roots
    whitened = (whitened + whitened.swapaxes(-1, -2)) / 2
    return roots @ _spectral_function(whitened, np.exp) @ roots


def _conditional_probabilities(distances: FloatArray, perplexity: float) -> FloatArray:
    n_samples = len(distances)
    target_entropy = np.log(perplexity)
    probabilities = np.zeros_like(distances)
    for i in range(n_samples):
        squared = np.square(distances[i])
        mask = np.arange(n_samples) != i
        beta, lower, upper = 1.0, -np.inf, np.inf
        for _ in range(60):
            weights = np.exp(-beta * squared[mask])
            total = weights.sum()
            row = weights / total
            entropy = np.log(total) + beta * np.dot(squared[mask], row)
            difference = entropy - target_entropy
            if abs(difference) < 1e-5:
                break
            if difference > 0:
                lower = beta
                beta = beta * 2 if np.isinf(upper) else (beta + upper) / 2
            else:
                upper = beta
                beta = beta / 2 if np.isinf(lower) else (beta + lower) / 2
        probabilities[i, mask] = row
    joint = probabilities + probabilities.T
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
    """Embed SPD matrices as 2x2 SPD matrices using an AIRM t-SNE objective.

    The implementation follows the Riemannian t-SNE construction in de Surrel
    et al. (TMLR, 2025): AIRM Gaussian affinities in the input and a heavy-tailed
    Student affinity in P2, optimized by Riemannian gradient steps. As with
    t-SNE generally, the result is exploratory and has no global-optimum
    guarantee.
    """
    matrices = _validate_spd_matrices(matrices, min_count=2)
    n_samples = len(matrices)
    if not np.isfinite(perplexity) or not 0 < perplexity <= n_samples - 1:
        raise ValueError("perplexity must be positive and no larger than sample count minus one")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    if learning_rate <= 0 or not np.isfinite(learning_rate):
        raise ValueError("learning_rate must be a finite positive number")

    input_distances = pairwise_airm_distances(matrices)
    joint_probabilities = _conditional_probabilities(input_distances, perplexity)
    rng = np.random.default_rng(random_state)
    initial_tangents = rng.normal(scale=0.01, size=(n_samples, 2, 2))
    initial_tangents = (initial_tangents + initial_tangents.transpose(0, 2, 1)) / 2
    embedding = _airm_exp_maps(np.repeat(np.eye(2)[None], n_samples, axis=0), initial_tangents)

    for _ in range(n_iter):
        log_maps, distances = _airm_log_maps(embedding, embedding)
        inverse_tails = 1 / (1 + np.square(distances))
        unnormalized = inverse_tails.copy()
        np.fill_diagonal(unnormalized, 0)
        q = unnormalized / unnormalized.sum()
        weights = (joint_probabilities - q) * inverse_tails
        np.fill_diagonal(weights, 0)
        gradients = -4 * np.einsum("ij,ijab->iab", weights, log_maps)

        # Limit steps using the AIRM norm at each current point.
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
    """Map each 2x2 SPD matrix to plot coordinates (a, b, c)."""
    matrices = _validate_spd_matrices(matrices)
    if matrices.shape[1:] != (2, 2):
        raise ValueError("matrices must be 2x2 SPD matrices")
    return np.column_stack((matrices[:, 0, 0], matrices[:, 0, 1], matrices[:, 1, 1]))
