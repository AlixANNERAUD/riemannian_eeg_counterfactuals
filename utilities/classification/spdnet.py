"""Architecture, entraînement et prédiction avec SPDNet."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from utilities import covariances


def _load_torch_and_spd_layers():
    """Importe PyTorch et SPDLearn seulement quand on en a besoin (extras optionnels)."""
    try:
        import torch
        from spd_learn.modules import BiMap, LogEig, ReEig, SPDBatchNormMean
    except ImportError as error:
        raise ImportError(
            "SPDNet requires PyTorch and SPDLearn. Install one project extra with "
            "`uv sync --extra cpu`, `uv sync --extra cuda`, or (macOS only) "
            "`uv sync --extra mps`."
        ) from error
    return torch, BiMap, ReEig, LogEig, SPDBatchNormMean


def build_spdnet(input_dim: int, n_outputs: int = 2, *, seed: int | None = None):
    """Construit le SPDNet de Dimitri (intra-sujet) : BiMap → BatchNorm SPD → ReEig → LogEig → linéaire.

    Même architecture que `SPDNetModel(bimap_dims=[22, 16], channels=[1, 1])` du
    dépôt spdnet-adversarial-attacks :
    - **BiMap** : W^T C W avec W orthogonale, 22 × 22 → 16 × 16 (16 « électrodes
      virtuelles » apprises) ;
    - **BatchNorm SPD** (Brooks et al., 2019) : recentre chaque paquet sur sa
      moyenne riemannienne puis applique un biais SPD appris ; en évaluation, la
      moyenne courante apprise remplace celle du paquet ;
    - **ReEig** : seuil sur les valeurs propres (l'équivalent d'une ReLU) ;
    - **LogEig** : logarithme matriciel, aplati en 16 × 16 = 256 nombres ;
    - **linéaire** sans biais (initialisation de Xavier) : un score par classe.

    La softmax du dépôt d'origine n'est pas reprise : `CrossEntropyLoss` l'applique
    déjà. Pour de petites entrées (tests), la taille cachée devient ``input_dim - 1``.
    ``seed`` fixe les poids de départ (tirés au hasard) : même graine = même réseau.
    """
    torch, BiMap, ReEig, LogEig, SPDBatchNormMean = _load_torch_and_spd_layers()
    if input_dim < 2:
        raise ValueError("input_dim must be at least 2 for a reducing BiMap layer")
    if n_outputs < 2:
        raise ValueError("n_outputs must be at least 2 for classification")

    hidden_dim = min(16, input_dim - 1)
    if seed is not None:
        torch.manual_seed(seed)

    class SPDNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bimap = BiMap(in_features=input_dim, out_features=hidden_dim)
            self.batchnorm = SPDBatchNormMean(num_features=hidden_dim)
            self.reeig = ReEig()
            self.logeig = LogEig(upper=False, flatten=True)
            self.classifier = torch.nn.Linear(hidden_dim * hidden_dim, n_outputs, bias=False)
            torch.nn.init.xavier_uniform_(self.classifier.weight)

        def forward(self, matrices):
            matrices = self.reeig(self.batchnorm(self.bimap(matrices)))
            return self.classifier(self.logeig(matrices))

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
    epochs: int = 90,
    learning_rate: float = 1e-3,
    batch_size: int = 8,
    lr_step: int = 20,
    lr_gamma: float = 0.9,
    seed: int = 42,
    device=None,
) -> tuple[object, list[float], float]:
    """Entraîne SPDNet sur les seules données d'entraînement.

    Boucle classique : à chaque époque, on passe sur tous les essais par
    paquets mélangés, on mesure l'erreur (entropie croisée) et on ajuste les
    poids (Adam ; les BiMap restent orthogonales par construction). Le pas
    d'apprentissage est multiplié par ``lr_gamma`` toutes les ``lr_step``
    époques. Réglages par défaut = ceux de Dimitri en intra-sujet (90 époques,
    pas 1e-3, paquets de 8, StepLR(20, 0.9)), sans arrêt anticipé : il choisirait
    l'époque sur les données de test. Les étiquettes doivent être des entiers (0, 1).
    Renvoie (modèle, erreur moyenne par époque, durée en s).

    ``seed`` fixe l'ordre des paquets et le hasard de l'entraînement. Les poids
    de départ, eux, sont tirés à la construction : passer aussi ``seed`` à
    `build_spdnet` pour que deux exécutions donnent le même résultat.
    """
    torch = _load_torch_and_spd_layers()[0]
    matrices = covariances.validate_covariances(X_train)
    labels = np.asarray(y_train)
    if labels.ndim != 1 or len(labels) != len(matrices):
        raise ValueError("X_train and y_train must have the same number of samples")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y_train must contain integer-encoded class labels")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or lr_step < 1 or lr_gamma <= 0:
        raise ValueError("epochs, batch_size, learning_rate, lr_step and lr_gamma must be positive")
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
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)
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
        scheduler.step()
    return model, losses, time.perf_counter() - start


def predict_spdnet(model, X, *, device=None) -> np.ndarray:
    """Prédit la classe (entier) de chaque covariance, par paquets de 256."""
    torch = _load_torch_and_spd_layers()[0]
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


@dataclass(frozen=True)
class SPDNetSettings:
    """Training settings. The default values are the intra-subject settings of the reference work.

    - `seed`: seed of the initial weights and of the order of the batches.
    - `epochs`: number of passes over the training trials.
    - `learning_rate`: initial step of the Adam optimiser.
    - `batch_size`: number of trials in a batch.
    - `lr_step` and `lr_gamma`: the learning rate is multiplied by `lr_gamma` every `lr_step` epochs.
    """

    seed: int = 42
    epochs: int = 90
    learning_rate: float = 1e-3
    batch_size: int = 8
    lr_step: int = 20
    lr_gamma: float = 0.9


def encode_labels(labels, classes) -> np.ndarray:
    """Return the position of each label in `classes`. `classes` is sorted, as `LabelEncoder.classes_`."""
    return np.searchsorted(np.asarray(classes), np.asarray(labels))


def fit_spdnet(X_train, y_train, classes, settings: SPDNetSettings, device=None):
    """Build a new SPDNet and train it on trials that have class names as labels.

    Return the trained model, the mean loss of each epoch and the duration in
    seconds. `device=None` selects the GPU when PyTorch finds one.
    """
    codes = encode_labels(y_train, classes)
    model = build_spdnet(input_dim=X_train.shape[1], n_outputs=len(classes), seed=settings.seed)
    return train_spdnet(
        model,
        X_train,
        codes,
        epochs=settings.epochs,
        learning_rate=settings.learning_rate,
        batch_size=settings.batch_size,
        lr_step=settings.lr_step,
        lr_gamma=settings.lr_gamma,
        seed=settings.seed,
        device=device,
    )


def predict_spdnet_labels(model, X, classes, device=None) -> np.ndarray:
    """Predict the class name of each matrix. The model is put in evaluation mode."""
    codes = predict_spdnet(model, X, device=device)
    return np.asarray(classes)[codes]


def spdnet_prediction(classes, settings: SPDNetSettings, device=None):
    """Prediction function that trains a new SPDNet at each call.

    See `utilities/classification/metrics.py` for the signature.
    """

    def predict(X_train, y_train, X_test):
        model, _, _ = fit_spdnet(X_train, y_train, classes, settings, device=device)
        return predict_spdnet_labels(model, X_test, classes, device=device)

    return predict
