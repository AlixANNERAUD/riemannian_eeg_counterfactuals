"""Shared helpers for the MDM and SPDNet classification notebooks."""

from __future__ import annotations

import time

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def validate_covariances(covariances, expected_channels: int | None = None) -> np.ndarray:
    """Validate a stack of finite, symmetric, positive-definite matrices."""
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
    if not np.allclose(matrices, matrices.transpose(0, 2, 1), atol=1e-10):
        raise ValueError("covariances must be symmetric")
    if np.any(np.linalg.eigvalsh(matrices) <= 0):
        raise ValueError("all covariance matrices must be positive definite")
    return matrices


def compute_covariances(epochs_data, estimator: str = "scm") -> np.ndarray:
    """Compute per-trial covariance matrices in microvolt-squared units.

    MOABB/MNE EEG epochs are expressed in volts. Converting to microvolts
    before covariance estimation keeps the covariance scale numerically useful
    for SPDNet's eigenvalue rectification; this is a fixed unit conversion.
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


def _validate_partition_classes(labels, train_idx, test_idx) -> None:
    all_classes = set(np.asarray(labels).tolist())
    if len(all_classes) < 2:
        raise ValueError("classification requires both classes in the full dataset")
    train_classes = set(np.asarray(labels)[train_idx].tolist())
    test_classes = set(np.asarray(labels)[test_idx].tolist())
    if train_classes != all_classes or test_classes != all_classes:
        raise ValueError("both classes must be present in train and test partitions")


def _contains_missing(values: np.ndarray) -> bool:
    if values.dtype.kind in "fc":
        return bool(np.isnan(values).any())
    if values.dtype.kind in "mM":
        return bool(np.isnat(values).any())
    if values.dtype.kind == "O":
        for value in values:
            if value is None:
                return True
            if isinstance(value, (float, np.floating)) and np.isnan(value):
                return True
    return False


def split_by_group(
    labels,
    groups,
    test_size: float = 1 / 3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a reproducible train/test split with no group overlap."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups):
        raise ValueError("labels and groups must be aligned one-dimensional arrays")
    if len(labels) == 0 or _contains_missing(labels) or _contains_missing(groups):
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
    """Split a participant's trials by explicitly named acquisition sessions."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(metadata):
        raise ValueError("labels and metadata must have the same number of rows")
    required_columns = {"subject", "session"}
    missing_columns = required_columns.difference(metadata.columns)
    if missing_columns:
        raise ValueError(f"metadata is missing required columns: {sorted(missing_columns)}")
    if str(train_session) == str(test_session):
        raise ValueError("train_session and test_session must be different")

    subject_mask = metadata["subject"].to_numpy() == subject_id
    if not np.any(subject_mask):
        raise ValueError(f"subject {subject_id!r} is absent from metadata")
    available_sessions = (
        metadata.loc[subject_mask, "session"].dropna().astype(str).unique().tolist()
    )
    if (
        str(train_session) not in available_sessions
        or str(test_session) not in available_sessions
    ):
        raise ValueError(
            f"requested sessions {train_session!r} and {test_session!r}; "
            f"available for subject {subject_id!r}: {available_sessions}"
        )

    subject_sessions = metadata["session"].astype(str).to_numpy()
    train_idx = np.flatnonzero(subject_mask & (subject_sessions == str(train_session)))
    test_idx = np.flatnonzero(subject_mask & (subject_sessions == str(test_session)))
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("training and evaluation sessions must both contain trials")
    if np.intersect1d(train_idx, test_idx).size:
        raise RuntimeError("session split unexpectedly contains overlapping trial indices")
    _validate_partition_classes(labels, train_idx, test_idx)
    return train_idx, test_idx


def _load_torch_and_spd_layers():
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


def build_spdnet(input_dim: int, n_outputs: int = 2):
    """Build a compact BiMap–ReEig–BiMap–ReEig–LogEig classifier.

    For the 22-channel EEG input, the learned SPD dimensions are 22→16→8.
    Smaller dimensions are supported for synthetic tests using decreasing
    widths that fit the supplied input size.
    """
    torch, BiMap, ReEig, LogEig = _load_torch_and_spd_layers()
    if input_dim < 3:
        raise ValueError("input_dim must be at least 3 for two reducing BiMap layers")
    if n_outputs < 2:
        raise ValueError("n_outputs must be at least 2 for classification")

    first_dim = min(16, input_dim - 1)
    second_dim = min(8, first_dim - 1)

    class SPDNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bimap1 = BiMap(in_features=input_dim, out_features=first_dim)
            self.reeig1 = ReEig()
            self.bimap2 = BiMap(in_features=first_dim, out_features=second_dim)
            self.reeig2 = ReEig()
            self.logeig = LogEig(upper=True, flatten=True)
            tangent_features = second_dim * (second_dim + 1) // 2
            self.classifier = torch.nn.Linear(tangent_features, n_outputs)

        def forward(self, matrices):
            matrices = self.reeig1(self.bimap1(matrices))
            matrices = self.reeig2(self.bimap2(matrices))
            tangent_vectors = self.logeig(matrices)
            return self.classifier(tangent_vectors)

    return SPDNet()


def _resolve_device(torch, device=None):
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
    """Train SPDNet on training data only and return losses and fit duration."""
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

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = _resolve_device(torch, device)
    model = model.to(selected_device)
    X_tensor = torch.as_tensor(matrices, dtype=torch.float32)
    y_tensor = torch.as_tensor(labels, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    losses: list[float] = []
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for batch_matrices, batch_labels in loader:
            batch_matrices = batch_matrices.to(selected_device)
            batch_labels = batch_labels.to(selected_device)
            optimizer.zero_grad()
            logits = model(batch_matrices)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_labels)
            n_seen += len(batch_labels)
        losses.append(total_loss / n_seen)
    elapsed = time.perf_counter() - start
    return model, losses, elapsed


def predict_spdnet(model, X, *, device=None) -> np.ndarray:
    """Predict integer class indices for a stack of SPD matrices."""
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


def evaluate_mdm(
    X_train,
    y_train,
    X_test,
    *,
    metric: str = "riemann",
) -> tuple[np.ndarray, float]:
    """Fit pyRiemann MDM on training matrices and predict the test matrices once."""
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


def classification_metrics(y_true, y_pred) -> dict:
    """Return common classification metrics with a stable class ordering."""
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
