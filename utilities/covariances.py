"""Calcul du résumé covariance des essais EEG et validation des matrices SPD."""

from __future__ import annotations

import numpy as np


SYMMETRY_TOLERANCE = 1e-10  # tolérance relative pour comparer les cases A/B et B/A


def is_symmetric(matrices) -> bool:
    """Vrai si une matrice est symétrique, aux erreurs d'arrondi près.

    L'écart est mesuré relativement à la taille des valeurs de la matrice :
    le test donne le même verdict en V² (valeurs ~10⁻¹²) qu'en µV² (valeurs ~10).

    On compare chaque case (ligne, colonne) à sa case miroir (colonne, ligne).
    On tolère un petit écart d'arrondi, proportionnel à la plus grande valeur
    absolue de la matrice.
    """
    matrix = np.asarray(matrices, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must have shape (n_channels, n_channels)")

    # Si la matrice contient des NaN ou des infinis, on ne peut pas conclure qu'elle est symétrique.
    if not np.all(np.isfinite(matrix)):
        return False
    # Si la matrice est vide, on considère qu'elle est symétrique.
    if matrix.size == 0:
        return True

    # L'écart maximal entre la matrice et sa transposée est comparé à une tolérance
    asymmetry = np.abs(matrix - matrix.T).max()
    # On prend la plus grande valeur absolue de la matrice pour normaliser l'écart maximal
    scale = np.abs(matrix).max()

    # L'écart maximal est comparé à une tolérance relative à la taille de A.
    return asymmetry <= SYMMETRY_TOLERANCE * scale


def are_symmetric(matrices) -> bool:
    """Vrai si toutes les matrices d'une pile sont symétriques."""
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError(
            "matrices must have shape (n_matrices, n_channels, n_channels)"
        )

    for matrix in matrices:
        if not is_symmetric(matrix):
            return False
    return True


def is_positive_definite(matrix) -> bool:
    """Vrai si une matrice finie, symétrique et non vide a des valeurs propres > 0."""
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must have shape (n_channels, n_channels)")

    # Une matrice vide ou contenant des NaN ou des infinis n'est pas définie positive.
    if matrix.size == 0 or not np.all(np.isfinite(matrix)):
        return False

    # On exige explicitement la symétrie : c'est la définition classique d'une
    # matrice définie positive (x^T A x > 0 pour tout vecteur non nul x).
    if not is_symmetric(matrix):
        return False

    # Calculer les valeurs propres de la matrice symétrique
    eigenvalues = np.linalg.eigvalsh(matrix)

    # Vérifier que toutes les valeurs propres sont strictement positives
    return bool(np.all(eigenvalues > 0))


def are_positive_definite(matrices) -> bool:
    """Vrai si toutes les matrices de la pile sont définies positives."""

    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError(
            "matrices must have shape (n_matrices, n_channels, n_channels)"
        )

    for matrix in matrices:
        if not is_positive_definite(matrix):
            return False

    return True


def validate_covariances(
    covariances, expected_channels: int | None = None
) -> np.ndarray:
    """Vérifie une pile de covariances et la renvoie en tableau NumPy.

    Une covariance utilisable ici est carrée, symétrique et définie positive
    (SPD). Les minuscules écarts d'arrondi à la symétrie sont gommés dans le
    résultat.
    """
    matrices = np.asarray(covariances, dtype=float)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError(
            "covariances must have shape (n_trials, n_channels, n_channels)"
        )

    if matrices.shape[0] == 0 or matrices.shape[1] == 0:
        raise ValueError("covariances must contain at least one non-empty matrix")
    if expected_channels is not None and matrices.shape[1] != expected_channels:
        raise ValueError(
            f"expected {expected_channels} channels, found {matrices.shape[1]}"
        )

    if not np.all(np.isfinite(matrices)):
        raise ValueError("covariances must contain only finite values")

    # Vérifie que toutes les matrices sont strictement définies positives.
    # Une covariance peut être seulement semi-définie positive, mais les matrices
    # utilisées ici doivent être inversibles pour satisfaire cette validation SPD.
    if not are_positive_definite(matrices):
        raise ValueError("all covariance matrices must be positive definite")

    # On symétrise exactement les matrices pour gommer les minuscules écarts d'arrondi (voir la tolérance `SYMMETRY_TOLERANCE`).
    matrices = (matrices + matrices.transpose(0, 2, 1)) / 2

    return matrices


def compute_covariances(epochs_data, estimator: str = "scm") -> np.ndarray:
    """Calcule une covariance par essai, en µV², et vérifie qu'elle est SPD.

    MNE/MOABB donnent les signaux en volts : on convertit en microvolts avant
    le calcul.


    Par défaut : ``estimator="scm"`` utilise la covariance empirique classique,
    sans régularisation.
    Même avec beaucoup plus d'échantillons que de canaux, la covariance empirique peut être
    singulière si les données sont de rang insuffisant, et elle est sensible aux
    valeurs aberrantes. Des estimateurs régularisés ou robustes pourraient être
    évalués selon le jeu de données ; leur choix et leurs paramètres sont à
    explorer séparément.
    """
    epochs = np.asarray(epochs_data, dtype=float)

    if epochs.ndim != 3:
        raise ValueError("epochs_data must have shape (n_trials, n_channels, n_times)")

    if epochs.shape[0] == 0 or epochs.shape[1] == 0 or epochs.shape[2] < 2:
        raise ValueError(
            "epochs_data must contain trials, channels, and at least 2 samples"
        )

    # Vérifie que toutes les valeurs sont finies (pas de NaN ou d'infini)
    if not np.all(np.isfinite(epochs)):
        raise ValueError("epochs_data must contain only finite values")

    from pyriemann.estimation import Covariances

    # On convertit les signaux de volts en microvolts avant le calcul : la covariance
    # obtenue est ainsi exprimée en µV².
    matrices = Covariances(estimator=estimator).fit_transform(epochs * 1e6)

    return validate_covariances(matrices, expected_channels=epochs.shape[1])
