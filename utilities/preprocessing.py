"""Chargement partagé des epochs EEG prétraitées avec MOABB."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def load_motor_imagery_epochs(dataset, subjects, filters, events):
    """Charge les epochs de motor imagery avec les filtres et événements demandés.

    Renvoie les epochs MNE, les étiquettes en tableau NumPy et les métadonnées
    avec un index séquentiel. L'import de MOABB est différé afin que les autres
    utilitaires restent utilisables sans le charger au moment de l'import.
    """
    from moabb.paradigms import FilterBankMotorImagery

    paradigm = FilterBankMotorImagery(filters=filters, events=events)

    epochs, labels, metadata = paradigm.get_data(
        dataset=dataset, subjects=subjects, return_epochs=True
    )
    return epochs, np.asarray(labels), metadata.reset_index(drop=True)


def _validate_partition_classes(labels, train_idx, test_idx) -> None:
    """Exige que l'entraînement et le test contiennent chacun toutes les classes."""
    all_classes = set(np.asarray(labels).tolist())
    if len(all_classes) < 2:
        raise ValueError("classification requires both classes in the full dataset")
    train_classes = set(np.asarray(labels)[train_idx].tolist())
    test_classes = set(np.asarray(labels)[test_idx].tolist())
    if train_classes != all_classes or test_classes != all_classes:
        raise ValueError("both classes must be present in train and test partitions")


def split_stratified(
    labels,
    test_size: float = 0.2,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tirage aléatoire stratifié des essais d'un sujet (protocole d'Océane).

    Même partition que ``train_test_split(X, y, stratify=y, test_size=0.2,
    random_state=i)`` dans Counterfactual_SPD : les deux sessions sont mélangées
    et chaque classe garde la même proportion des deux côtés. Répéter avec
    ``random_state = 0, 1, 2, …`` pour plusieurs tirages. Renvoie les indices
    (train, test), triés.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1")

    train_idx, test_idx = train_test_split(
        np.arange(len(labels)), test_size=test_size, stratify=labels, random_state=random_state
    )
    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
    _validate_partition_classes(labels, train_idx, test_idx)
    return train_idx, test_idx


def split_stratified_folds(
    labels,
    n_splits: int = 3,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validation croisée stratifiée d'un sujet (protocole de Dimitri).

    Mêmes plis que ``StratifiedKFold(n_splits=3, shuffle=True, random_state=42)``
    dans spdnet-adversarial-attacks (``SPDNet/model.py``, fonction ``train``) :
    les deux sessions sont mélangées, chaque essai est testé exactement une
    fois et chaque classe garde la même proportion dans chaque pli. Renvoie
    une liste de couples d'indices (train, test), triés.
    """
    from sklearn.model_selection import StratifiedKFold

    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for train_idx, test_idx in splitter.split(np.zeros(len(labels)), labels):
        train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
        _validate_partition_classes(labels, train_idx, test_idx)
        folds.append((train_idx, test_idx))
    return folds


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
        raise ValueError(
            "labels and groups must be non-empty and contain no missing values"
        )

    if len(np.unique(groups)) < 2:
        raise ValueError("at least two distinct groups are required")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )

    train_idx, test_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))

    if set(groups[train_idx].tolist()) & set(groups[test_idx].tolist()):
        raise RuntimeError(
            "group split unexpectedly placed one group in both partitions"
        )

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
        raise ValueError(
            f"metadata is missing required columns: {sorted(missing_columns)}"
        )

    train_session, test_session = str(train_session), str(test_session)
    if train_session == test_session:
        raise ValueError("train_session and test_session must be different")

    subject_mask = metadata["subject"].to_numpy() == subject_id
    if not np.any(subject_mask):
        raise ValueError(f"subject {subject_id!r} is absent from metadata")

    available_sessions = (
        metadata.loc[subject_mask, "session"].dropna().astype(str).unique().tolist()
    )
    if (
        train_session not in available_sessions
        or test_session not in available_sessions
    ):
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
