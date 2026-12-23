"""Synthetic data and stand-ins that several test modules use.

The imports of pyriemann, scikit-learn, PyTorch and the code under test stay inside the functions,
so that a module loads only what it needs.
"""

import functools
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


def requires_torch(test):
    """Skip a test or a test class when the PyTorch extra is not installed. The decorator imports PyTorch."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return unittest.skip("PyTorch extra not installed")(test)
    return test


def scratch_directory():
    return tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))


def cached_copy(function):
    """Compute the table of each argument list once and give each caller a copy, which it can change."""
    cached = functools.cache(function)

    @functools.wraps(function)
    def copy_of_cached(*arguments):
        return cached(*arguments).copy()

    return copy_of_cached


# ---------------------------------------------------------------------------
# Matrices and trials
# ---------------------------------------------------------------------------

def random_spd(rng, n_channels, scale=1.0):
    A = rng.standard_normal((n_channels, 2 * n_channels))
    return scale * (A @ A.T / (2 * n_channels) + 0.1 * np.eye(n_channels))


def random_well_conditioned_spd(rng, n_channels):
    A = rng.standard_normal((n_channels, n_channels))
    return A @ A.T + 0.3 * n_channels * np.eye(n_channels)


def two_class_dataset(seed=0, n_per_class=30, n_channels=5):
    """Two classes whose covariances differ in the variance of the first channels."""
    rng = np.random.default_rng(seed)
    gain = np.ones(n_channels)
    gain[:2] = 3.0
    class_1 = [random_spd(rng, n_channels) for _ in range(n_per_class)]
    class_2 = [np.diag(gain) @ random_spd(rng, n_channels) @ np.diag(gain)
               for _ in range(n_per_class)]
    X = np.stack(class_1 + class_2)
    y = np.array(['a'] * n_per_class + ['b'] * n_per_class)
    return X, y


def shifted_subjects(seed=0, subjects=(1, 2, 3), trials_per_session=12, n_channels=4):
    """Two-class covariances; each subject has its own congruence shift A C Aᵀ."""
    rng = np.random.default_rng(seed)
    blocks = {"covariances": [], "labels": [], "subjects": [], "sessions": []}
    for subject in subjects:
        X, y = two_class_dataset(seed=seed + subject, n_per_class=trials_per_session, n_channels=n_channels)
        shift = np.eye(n_channels) + 0.5 * rng.standard_normal((n_channels, n_channels))
        blocks["covariances"].append(shift @ X @ shift.T)
        blocks["labels"].append(np.where(y == "a", "left_hand", "right_hand"))
        blocks["subjects"].append(np.full(len(y), subject))
        blocks["sessions"].append(np.tile(["0train", "1test"], len(y) // 2))
    return {name: np.concatenate(values) for name, values in blocks.items()}


def one_subject_data(n_per_class=20, n_channels=4, hand_names=False):
    """The trials of `two_class_dataset` with seed 2, as the covariance data of subject 1."""
    X, y = two_class_dataset(seed=2, n_per_class=n_per_class, n_channels=n_channels)
    if hand_names:
        y = np.where(y == "a", "left_hand", "right_hand")
    return {"covariances": X, "labels": y, "subjects": np.ones(len(y), dtype=int)}


def mdm_flip_cases():
    """`two_class_dataset`, its MDM and some correct trials.

    Each case is a trial, its target class and its distance to the centre of the target class.
    """
    from pyriemann.classification import MDM

    from utilities.counterfactuals import whitened_log

    X, y = two_class_dataset()
    model = MDM(metric="riemann").fit(X, y)
    predictions = model.predict(X)
    correct = np.flatnonzero(predictions == y)
    cases = []
    for index in correct[:: max(1, len(correct) // 6)]:
        target = "b" if predictions[index] == "a" else "a"
        C = X[index]
        target_position = list(model.classes_).index(target)
        budget = float(np.linalg.norm(whitened_log(C, model.covmeans_[target_position])))
        cases.append((C, target, budget))
    return X, y, model, cases


def diagonal_matrices(count, seed=0, size=3):
    """Random diagonal SPD matrices and the logarithms of their diagonals."""
    logs = np.random.default_rng(seed).standard_normal((count, size))
    return logs, np.stack([np.diag(np.exp(row)) for row in logs])


def changed_trials(matrices, selection):
    """A copy of the matrices in which the selected trials are different."""
    changed = matrices.copy()
    changed[selection] = 5.0 * changed[selection] + np.eye(changed.shape[1])
    return changed


def unit_tangent(rng, u):
    """Random unit vector orthogonal to ``u``."""
    from utilities.rank_one_optimization import project_on_sphere_tangent

    vector = project_on_sphere_tangent(u, rng.standard_normal(len(u)))
    return vector / np.linalg.norm(vector)


def random_stiefel(rng, n_channels):
    """Random n x 2 matrix with orthonormal columns."""
    matrix, _ = np.linalg.qr(rng.standard_normal((n_channels, 2)))
    return matrix


def unit_stiefel_tangent(rng, U):
    """Random tangent vector of St(n, 2) at ``U``, with Frobenius norm 1."""
    from utilities.rank_two_optimization import project_on_stiefel_tangent

    tangent = project_on_stiefel_tangent(U, rng.standard_normal(U.shape))
    return tangent / np.linalg.norm(tangent)


# ---------------------------------------------------------------------------
# Sweep jobs
# ---------------------------------------------------------------------------

TEST_SUBJECT = 3
# 48 trials per session, so that the largest block of batch 7 (40 trials) leaves trials to evaluate.
TRIALS_PER_SESSION = 48


def fake_train_and_predict(calls=None):
    """Replacement of `train_and_predict` that fits an MDM instead of a network."""
    from utilities.classification.mdm import evaluate_mdm

    def train_and_predict(X_train, y_train, X_test, network_seed):
        if calls is not None:
            calls.append({"X_train": X_train, "X_test": X_test})
        _, predictions, _ = evaluate_mdm(X_train, y_train, X_test)
        return predictions, [1.0, 0.5], 0.1

    return train_and_predict


def run_with_fake_network(module, data, calls=None, test_subject=TEST_SUBJECT, network_seed=42,
                          network_module=None, **parameters) -> pd.DataFrame:
    """Rows of one job, with an MDM in place of the network.

    ``network_module`` is the module that holds ``train_and_predict``, when it is not the job module.
    """
    with patch.object(network_module or module, "train_and_predict", fake_train_and_predict(calls)):
        rows = module.compute(data, test_subject=test_subject, network_seed=network_seed, **parameters)
    return pd.DataFrame(rows)


def run_causal_job(module, data, calls=None, test_subject=TEST_SUBJECT, network_seed=42,
                   **parameters) -> pd.DataFrame:
    """`run_with_fake_network` for the causal alignment jobs, which all train through `causal_alignment`."""
    from scripts.sweeps import causal_alignment

    return run_with_fake_network(module, data, calls, test_subject, network_seed,
                                 network_module=causal_alignment, **parameters)


def shuffle_second_session_labels(data, test_subject: int, seed: int = 7) -> np.ndarray:
    """Labels with a random permutation of the second-session labels of one subject (others unchanged)."""
    labels = data["labels"].copy()
    second = np.flatnonzero((data["subjects"] == test_subject) & (data["sessions"] == "1test"))
    labels[second] = np.random.default_rng(seed).permutation(labels[second])
    return labels


def subjects_with_runs(trials_per_session=TRIALS_PER_SESSION):
    """Three subjects; each session has 4 runs of equal size, in increasing run order."""
    data = shifted_subjects(trials_per_session=trials_per_session)
    runs = np.empty(len(data["labels"]), dtype=object)
    for subject in np.unique(data["subjects"]):
        for session in np.unique(data["sessions"]):
            positions = np.flatnonzero((data["subjects"] == subject) & (data["sessions"] == session))
            runs[positions] = [str(number * 4 // len(positions)) for number in range(len(positions))]
    return dict(data, runs=runs.astype(str))


def second_session_positions(data, subject=TEST_SUBJECT):
    return np.flatnonzero((data["subjects"] == subject) & (data["sessions"] == "1test"))


def first_session_statistics(data, subject=TEST_SUBJECT):
    """The first-session trials of one subject, their Riemannian mean and their stretch power."""
    from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
    from scripts.sweeps.procrustes_alignment import stretch_power

    selection = (data["subjects"] == subject) & (data["sessions"] == "0train")
    first_trials = data["covariances"][selection]
    first_mean = riemannian_mean(first_trials)
    first_power = stretch_power(whiten(first_trials, first_mean))
    return first_trials, first_mean, first_power


def with_task_columns(rows, job, test_subject=TEST_SUBJECT, network_seed=42):
    """The rows of one task with the columns that the merge reads from its file."""
    return rows.assign(test_subject=test_subject, network_seed=network_seed, job=job, commit="test")


@cached_copy
def unchanged_causal_rows(module, subject: int, trials_per_session: int = TRIALS_PER_SESSION) -> pd.DataFrame:
    """Rows of one causal alignment job on the unchanged synthetic data."""
    return run_causal_job(module, subjects_with_runs(trials_per_session), test_subject=subject)


def lee_style_data():
    """The synthetic data of batch 7 with the session, run and dataset names of Lee2019_MI.

    Each session has an offline run (``1train``) and then an online run
    (``4test``), and each trial has an event sample that increases inside a run.
    """
    data = subjects_with_runs()
    sessions = np.where(data["sessions"] == "0train", "1", "2")
    runs = np.empty(len(sessions), dtype=object)
    samples = np.zeros(len(sessions), dtype=np.int64)
    for subject in np.unique(data["subjects"]):
        for session in ("1", "2"):
            positions = np.flatnonzero((data["subjects"] == subject) & (sessions == session))
            half = len(positions) // 2
            runs[positions[:half]] = "1train"
            runs[positions[half:]] = "4test"
            samples[positions[:half]] = 1000 + 500 * np.arange(half)
            samples[positions[half:]] = 1000 + 500 * np.arange(len(positions) - half)
    return dict(data, sessions=sessions, runs=runs.astype(str), event_samples=samples,
                dataset=np.asarray("Lee2019_MI"))


@cached_copy
def causal_rows() -> pd.DataFrame:
    """Causal alignment rows of three subjects and two network seeds."""
    from scripts.sweeps import causal_alignment

    data = lee_style_data()
    frames = []
    for seed in (42, 0):
        for subject in (1, 2, 3):
            rows = run_causal_job(causal_alignment, data, test_subject=subject, network_seed=seed)
            frames.append(with_task_columns(rows, "lee2019-mi-causal-alignment", subject, seed))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Electrode maps and SPDNet tasks
# ---------------------------------------------------------------------------

SUBJECTS = (1, 2, 3)
SPLITS = (0, 1)
# 12 channels: the 10 motor electrodes of section 18 and two others.
CHANNELS = ("Fz", "FC3", "C3", "C1", "C5", "CP3", "FC4", "C4", "C2", "C6", "CP4", "Pz")


@cached_copy
def synthetic_trials(dataset: str, channels: tuple = CHANNELS) -> pd.DataFrame:
    """Rows of the MDM electrode-map job on synthetic subjects with named channels."""
    from scripts.sweeps import mdm_electrode_maps

    data = shifted_subjects(subjects=SUBJECTS, trials_per_session=20, n_channels=len(channels))
    data["channel_names"] = np.asarray(channels)
    data["dataset"] = np.asarray(dataset)
    rows = []
    for subject in SUBJECTS:
        for split_seed in SPLITS:
            for row in mdm_electrode_maps.compute(data, subject=subject, split_seed=split_seed):
                rows.append({"subject": subject, "split_seed": split_seed, **row})
    return pd.DataFrame(rows)


def cross_validation_folds(accuracies: dict) -> pd.DataFrame:
    """Fold rows: one fold and two network seeds per subject.

    ``accuracies`` maps a subject to its (MDM, SPDNet) accuracies.
    """
    rows = []
    for subject, (mdm, spdnet) in accuracies.items():
        for seed in (42, 0):
            rows.append({"subject": subject, "fold": 0, "network_seed": seed, "spdnet_accuracy": spdnet,
                         "mdm_accuracy": mdm})
    return pd.DataFrame(rows)


def synthetic_spdnet_task():
    """Task dictionary of `prepare_spdnet_task` with an untrained network and synthetic trials."""
    from pyriemann.classification import MDM
    from sklearn.preprocessing import LabelEncoder

    from utilities.classification.spdnet import build_spdnet
    from utilities.spdnet_counterfactuals import freeze_spdnet_float64, spdnet_logits

    X, y = two_class_dataset(seed=1, n_per_class=8, n_channels=5)
    encoder = LabelEncoder().fit(y)
    y_int = encoder.transform(y)
    model = freeze_spdnet_float64(build_spdnet(5, seed=3).eval())
    mdm = MDM(metric="riemann").fit(X, y)
    centres = {code: mdm.covmeans_[list(mdm.classes_).index(encoder.classes_[code])] for code in (0, 1)}
    predictions = spdnet_logits(model, X).argmax(axis=1)
    # Every trial is "correct" for the network, so that the job processes all of them.
    return {"model": model, "mdm": mdm, "encoder": encoder, "X_test": X,
            "y_test": encoder.classes_[predictions], "y_test_int": predictions,
            "test_index": np.arange(len(y)), "mdm_predictions": mdm.predict(X),
            "float64_predictions": predictions, "centres": centres, "task_columns": {"spdnet_accuracy": 1.0}}


# ---------------------------------------------------------------------------
# Assertions on merged tables and figures
# ---------------------------------------------------------------------------

def assert_holm_inside_each_family(test, comparisons):
    """In each dataset and family, the smallest corrected p-value is the smallest p-value times the count."""
    for _, group in comparisons.groupby(["dataset", "holm_family"]):
        tested = group.dropna(subset=["p_value"])
        if tested.empty:
            continue
        smallest = tested["p_value"].min()
        count = len(tested)
        expected = min(1.0, smallest * count)
        test.assertAlmostEqual(tested["p_value_holm"].min(), expected)


def dots_per_panel(test, figure) -> list[int]:
    """The number of dots of each panel with a title. Each dot must be finite."""
    counts = []
    for axis in figure.axes:
        if not axis.get_title(loc="left"):
            continue
        dots = [line for line in axis.lines if line.get_marker() == "o"]
        counts.append(sum(len(line.get_xdata()) for line in dots))
        for line in dots:
            test.assertTrue(np.isfinite(np.asarray(line.get_xdata(), dtype=float)).all())
    return counts
