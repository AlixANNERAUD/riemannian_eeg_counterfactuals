"""Outils communs aux notebooks de classification (MDM et SPDNet).

Le chemin des données :

    signal EEG d'un essai (22 capteurs × temps)
      → covariance 22 × 22 (`compute_covariances`)
      → séparation entraînement / test (`split_by_group`, `split_by_session`)
      → classifieur MDM (`evaluate_mdm`) ou SPDNet (`build_spdnet`, `train_spdnet`)
      → scores (`classification_metrics`)
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ---------------------------------------------------------------------------
# 1. Covariances
# ---------------------------------------------------------------------------

SYMMETRY_TOLERANCE = 1e-10  # écart relatif toléré entre la case A/B et la case B/A


def is_symmetric(matrices) -> bool:
    """Vrai si chaque matrice est symétrique, aux erreurs d'arrondi près.

    L'écart est mesuré **relativement** à la taille des valeurs de la matrice :
    le test donne le même verdict en V² (valeurs ~10⁻¹²) qu'en µV² (valeurs ~10).
    """
    matrices = np.asarray(matrices, dtype=float)
    asymmetry = np.abs(matrices - np.swapaxes(matrices, -1, -2)).max(axis=(-2, -1))
    scale = np.abs(matrices).max(axis=(-2, -1))
    return bool(np.all(asymmetry <= SYMMETRY_TOLERANCE * scale))


def validate_covariances(covariances, expected_channels: int | None = None) -> np.ndarray:
    """Vérifie une pile de covariances et la renvoie en tableau NumPy.

    Une covariance utilisable ici est :
    - **carrée** (autant de lignes que de colonnes = de capteurs) ;
    - **symétrique** (la case capteur A / capteur B vaut la case B / A) ;
    - **définie positive** (SPD) : toutes ses valeurs propres sont > 0, c'est-à-dire
      qu'aucune combinaison de capteurs n'a une variance nulle ou négative.
    Lève une erreur claire sinon, au lieu de laisser un calcul échouer plus loin.
    Les minuscules écarts d'arrondi à la symétrie sont gommés dans le résultat.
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
    if not is_symmetric(matrices):
        raise ValueError("covariances must be symmetric")
    matrices = (matrices + matrices.transpose(0, 2, 1)) / 2
    if np.any(np.linalg.eigvalsh(matrices) <= 0):
        raise ValueError("all covariance matrices must be positive definite")
    return matrices


def compute_covariances(epochs_data, estimator: str = "scm") -> np.ndarray:
    """Calcule une covariance par essai, en µV².

    MNE/MOABB donnent les signaux en volts : les valeurs (~10⁻¹²) sont si petites
    qu'elles gênent SPDNet. On convertit donc d'abord en microvolts. C'est un
    simple changement d'unité, identique pour tous les essais.

    ``estimator="scm"`` : covariance empirique classique, sans régularisation.
    """
    epochs = np.asarray(epochs_data, dtype=float)
    if epochs.ndim != 3:
        raise ValueError("epochs_data must have shape (n_trials, n_channels, n_times)")
    if epochs.shape[0] == 0 or epochs.shape[1] == 0 or epochs.shape[2] < 2:
        raise ValueError("epochs_data must contain trials, channels, and at least 2 samples")
    if not np.all(np.isfinite(epochs)):
        raise ValueError("epochs_data must contain only finite values")

    from pyriemann.estimation import Covariances

    matrices = Covariances(estimator=estimator).fit_transform(epochs * 1e6)
    return validate_covariances(matrices, expected_channels=epochs.shape[1])


# ---------------------------------------------------------------------------
# 2. Séparer entraînement et test
# ---------------------------------------------------------------------------

def _validate_partition_classes(labels, train_idx, test_idx) -> None:
    """Exige que l'entraînement et le test contiennent chacun toutes les classes."""
    all_classes = set(np.asarray(labels).tolist())
    if len(all_classes) < 2:
        raise ValueError("classification requires both classes in the full dataset")
    train_classes = set(np.asarray(labels)[train_idx].tolist())
    test_classes = set(np.asarray(labels)[test_idx].tolist())
    if train_classes != all_classes or test_classes != all_classes:
        raise ValueError("both classes must be present in train and test partitions")


def split_by_group(
    labels,
    groups,
    test_size: float = 1 / 3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sépare les essais par groupe (ex. par sujet), de façon reproductible.

    Tous les essais d'un même groupe vont du même côté : on teste ainsi sur
    des sujets que le modèle n'a jamais vus. Renvoie les indices (train, test).
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups):
        raise ValueError("labels and groups must be aligned one-dimensional arrays")
    if len(labels) == 0 or pd.isna(labels).any() or pd.isna(groups).any():
        raise ValueError("labels and groups must be non-empty and contain no missing values")
    if len(np.unique(groups)) < 2:
        raise ValueError("at least two distinct groups are required")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    if set(groups[train_idx].tolist()) & set(groups[test_idx].tolist()):
        raise RuntimeError("group split unexpectedly placed one group in both partitions")
    _validate_partition_classes(labels, train_idx, test_idx)
    return train_idx, test_idx


def split_by_session(
    metadata,
    labels,
    subject_id,
    train_session,
    test_session,
) -> tuple[np.ndarray, np.ndarray]:
    """Pour un sujet : apprendre sur une session d'enregistrement, tester sur une autre.

    ``metadata`` doit avoir les colonnes ``subject`` et ``session`` (format MOABB).
    Les noms de session sont comparés comme du texte (``0`` et ``"0"`` sont égaux).
    Renvoie les indices (train, test).
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(metadata):
        raise ValueError("labels and metadata must have the same number of rows")
    missing_columns = {"subject", "session"}.difference(metadata.columns)
    if missing_columns:
        raise ValueError(f"metadata is missing required columns: {sorted(missing_columns)}")
    train_session, test_session = str(train_session), str(test_session)
    if train_session == test_session:
        raise ValueError("train_session and test_session must be different")

    subject_mask = metadata["subject"].to_numpy() == subject_id
    if not np.any(subject_mask):
        raise ValueError(f"subject {subject_id!r} is absent from metadata")
    available_sessions = (
        metadata.loc[subject_mask, "session"].dropna().astype(str).unique().tolist()
    )
    if train_session not in available_sessions or test_session not in available_sessions:
        raise ValueError(
            f"requested sessions {train_session!r} and {test_session!r}; "
            f"available for subject {subject_id!r}: {available_sessions}"
        )

    sessions = metadata["session"].astype(str).to_numpy()
    train_idx = np.flatnonzero(subject_mask & (sessions == train_session))
    test_idx = np.flatnonzero(subject_mask & (sessions == test_session))
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("training and evaluation sessions must both contain trials")
    _validate_partition_classes(labels, train_idx, test_idx)
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# 3. MDM : la classe du centre le plus proche
# ---------------------------------------------------------------------------

def evaluate_mdm(
    X_train,
    y_train,
    X_test,
    *,
    metric: str = "riemann",
) -> tuple[np.ndarray, float]:
    """Entraîne un MDM puis prédit le test une seule fois.

    Le MDM calcule une covariance moyenne par classe (le « centre »), puis
    attribue chaque essai à la classe du centre le plus proche, avec la
    distance AIRM (``metric="riemann"``). Renvoie (prédictions, durée d'entraînement en s).
    """
    from pyriemann.classification import MDM

    train = validate_covariances(X_train)
    test = validate_covariances(X_test, expected_channels=train.shape[1])
    labels = np.asarray(y_train)
    if labels.ndim != 1 or len(labels) != len(train):
        raise ValueError("X_train and y_train must have the same number of samples")
    if len(np.unique(labels)) < 2:
        raise ValueError("training data must contain at least two classes")

    model = MDM(metric=metric)
    start = time.perf_counter()
    model.fit(train, labels)
    fit_seconds = time.perf_counter() - start
    return model.predict(test), fit_seconds


# ---------------------------------------------------------------------------
# 4. SPDNet : un petit réseau de neurones pour covariances
# ---------------------------------------------------------------------------

def _load_torch_and_spd_layers():
    """Importe PyTorch et SPDLearn seulement quand on en a besoin (extras optionnels)."""
    try:
        import torch
        from spd_learn.modules import BiMap, LogEig, ReEig
    except ImportError as error:
        raise ImportError(
            "SPDNet requires PyTorch and SPDLearn. Install one project extra with "
            "`uv sync --extra cpu`, `uv sync --extra cuda`, or (macOS only) "
            "`uv sync --extra mps`."
        ) from error
    return torch, BiMap, ReEig, LogEig


def build_spdnet(input_dim: int, n_outputs: int = 2, *, seed: int | None = None):
    """Construit un SPDNet compact : BiMap → ReEig → BiMap → ReEig → LogEig → linéaire.

    Rôle de chaque couche :
    - **BiMap** : résume la covariance en une covariance plus petite
      (22 × 22 → 16 × 16 → 8 × 8), comme si on fabriquait moins de « capteurs
      virtuels », appris pendant l'entraînement ;
    - **ReEig** : empêche les valeurs propres de devenir trop petites (garde la
      matrice bien SPD), l'équivalent d'une activation ReLU ;
    - **LogEig** : transforme la covariance finale en vecteur de nombres
      ordinaires (36 pour une 8 × 8) ;
    - **linéaire** : un score par classe à partir de ce vecteur.

    Pour de petites entrées (tests), les tailles diminuent simplement d'un cran.
    ``seed`` fixe les poids de départ (tirés au hasard) : même graine = même réseau.
    """
    torch, BiMap, ReEig, LogEig = _load_torch_and_spd_layers()
    if input_dim < 3:
        raise ValueError("input_dim must be at least 3 for two reducing BiMap layers")
    if n_outputs < 2:
        raise ValueError("n_outputs must be at least 2 for classification")

    first_dim = min(16, input_dim - 1)
    second_dim = min(8, first_dim - 1)
    if seed is not None:
        torch.manual_seed(seed)

    class SPDNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bimap1 = BiMap(in_features=input_dim, out_features=first_dim)
            self.reeig1 = ReEig()
            self.bimap2 = BiMap(in_features=first_dim, out_features=second_dim)
            self.reeig2 = ReEig()
            self.logeig = LogEig(upper=True, flatten=True)
            tangent_features = second_dim * (second_dim + 1) // 2  # triangle supérieur
            self.classifier = torch.nn.Linear(tangent_features, n_outputs)

        def forward(self, matrices):
            matrices = self.reeig1(self.bimap1(matrices))
            matrices = self.reeig2(self.bimap2(matrices))
            tangent_vectors = self.logeig(matrices)
            return self.classifier(tangent_vectors)

    return SPDNet()


def _resolve_device(torch, device=None):
    """GPU NVIDIA si disponible, sinon CPU. MPS (Mac) seulement si demandé explicitement."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def train_spdnet(
    model,
    X_train,
    y_train,
    *,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    batch_size: int = 128,
    seed: int = 42,
    device=None,
) -> tuple[object, list[float], float]:
    """Entraîne SPDNet sur les seules données d'entraînement.

    Boucle classique : à chaque époque, on passe sur tous les essais par
    paquets mélangés, on mesure l'erreur (entropie croisée) et on ajuste les
    poids (Adam). Les étiquettes doivent être des entiers (0, 1).
    Renvoie (modèle, erreur moyenne par époque, durée en s).

    ``seed`` fixe l'ordre des paquets et le hasard de l'entraînement. Les poids
    de départ, eux, sont tirés à la construction : passer aussi ``seed`` à
    `build_spdnet` pour que deux exécutions donnent le même résultat.
    """
    torch, _, _, _ = _load_torch_and_spd_layers()
    matrices = validate_covariances(X_train)
    labels = np.asarray(y_train)
    if labels.ndim != 1 or len(labels) != len(matrices):
        raise ValueError("X_train and y_train must have the same number of samples")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y_train must contain integer-encoded class labels")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if len(np.unique(labels)) < 2:
        raise ValueError("training data must contain at least two classes")

    # Hasard de l'entraînement fixé (ordre des paquets, etc.).
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = _resolve_device(torch, device)
    model = model.to(selected_device)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.as_tensor(matrices, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.long),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    losses: list[float] = []
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total_loss, n_seen = 0.0, 0
        for batch_matrices, batch_labels in loader:
            batch_matrices = batch_matrices.to(selected_device)
            batch_labels = batch_labels.to(selected_device)
            optimizer.zero_grad()
            loss = criterion(model(batch_matrices), batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_labels)
            n_seen += len(batch_labels)
        losses.append(total_loss / n_seen)
    return model, losses, time.perf_counter() - start


def predict_spdnet(model, X, *, device=None) -> np.ndarray:
    """Prédit la classe (entier) de chaque covariance, par paquets de 256."""
    torch, _, _, _ = _load_torch_and_spd_layers()
    matrices = validate_covariances(X)
    selected_device = _resolve_device(torch, device)
    model = model.to(selected_device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(matrices), 256):
            batch = torch.as_tensor(
                matrices[start : start + 256], dtype=torch.float32, device=selected_device
            )
            predictions.extend(model(batch).argmax(dim=1).cpu().numpy())
    return np.asarray(predictions, dtype=int)


# ---------------------------------------------------------------------------
# 5. Scores
# ---------------------------------------------------------------------------

def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, balanced accuracy, matrice de confusion et rapport par classe.

    - **accuracy** : part d'essais bien classés ;
    - **balanced accuracy** : moyenne des taux de réussite de chaque classe
      (utile si une classe est plus réussie que l'autre) ;
    - **matrice de confusion** : ligne = vraie classe, colonne = classe prédite,
      dans l'ordre alphabétique des classes.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
    )

    truth = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    if truth.ndim != 1 or predictions.ndim != 1 or len(truth) != len(predictions):
        raise ValueError("y_true and y_pred must have the same number of 1D labels")
    if len(truth) == 0:
        raise ValueError("classification metrics require at least one sample")
    classes = np.unique(np.concatenate((truth, predictions)))
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=classes),
        "classification_report": classification_report(
            truth,
            predictions,
            labels=classes,
            output_dict=True,
            zero_division=0,
        ),
    }
