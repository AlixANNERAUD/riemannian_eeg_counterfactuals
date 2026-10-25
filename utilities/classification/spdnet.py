"""Architecture, entraînement et prédiction avec SPDNet."""

from __future__ import annotations

import time

import numpy as np

from utilities import covariances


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
    matrices = covariances.validate_covariances(X_train)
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
    matrices = covariances.validate_covariances(X)
    selected_device = _resolve_device(torch, device)
    model = model.to(selected_device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(matrices), 256):
            batch = torch.as_tensor(
                matrices[start : start + 256],
                dtype=torch.float32,
                device=selected_device,
            )
            predictions.extend(model(batch).argmax(dim=1).cpu().numpy())
    return np.asarray(predictions, dtype=int)
