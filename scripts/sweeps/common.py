"""Shared settings and helpers of the sweep entry points."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.sweeps import datasets, tasks

# Settings of the notebooks (05, 06 and 07).
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
GRID_SIZE = 65
DISTANCE_TOLERANCE = 1e-6
RANDOM_DIRECTIONS = 20
RANDOM_DIRECTION_SEED = 0
FOLDS = 3
FOLD_SEED = 42
EPOCHS = 90
LEARNING_RATE = 1e-3
BATCH_SIZE = 8
LR_STEP, LR_GAMMA = 20, 0.9

DEFAULT_RESULTS = "sweep-results"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
COMMIT_FILE = "sweep-commit"


def code_commit() -> str:
    """Git commit of the code that computes a task.

    Order: the ``SWEEP_COMMIT`` environment variable, then ``git rev-parse
    HEAD`` (a ``-modified`` suffix marks uncommitted changes), then the file
    ``sweep-commit`` at the repository root (written when the code is copied
    to a machine without the git history), else ``unknown``.
    """
    value = os.environ.get("SWEEP_COMMIT")
    if value:
        return value
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPOSITORY_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        return f"{commit}-modified" if status else commit
    except (OSError, subprocess.CalledProcessError):
        pass
    path = REPOSITORY_ROOT / COMMIT_FILE
    if path.is_file():
        return path.read_text().strip() or "unknown"
    return "unknown"


def parse_task_arguments(job: str, description: str, arguments=None) -> tuple[argparse.Namespace, dict]:
    """Parse the common command line of an entry point and resolve the task parameters.

    ``--job`` selects another job of `tasks.JOBS` that uses the same module,
    for example a job of another dataset. The default covariance file is the
    file of the dataset of the job (`datasets.default_covariance_path`).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--job", default=job, help=f"job of the task (default: {job})")
    parser.add_argument("--task-index", type=int, default=None,
                        help="task to compute (default: SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--covariances", default=None,
                        help="file written by scripts.sweeps.prepare_covariances "
                             "(default: the file of the dataset of the job)")
    parser.add_argument("--results-directory", default=os.environ.get("SWEEP_RESULTS", DEFAULT_RESULTS))
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads (default: SLURM_CPUS_PER_TASK, then OMP_NUM_THREADS, then 1)")
    parser.add_argument("--force", action="store_true", help="recompute a task that already has a result")
    options = parser.parse_args(arguments)
    module = tasks.JOBS[job]["module"]
    requested_job = tasks.JOBS.get(options.job, {})
    if options.job != job and requested_job.get("module") != module:
        raise ValueError(f"job {options.job!r} does not use the module {module}")
    options.dataset = tasks.job_dataset(options.job)
    if options.covariances is None:
        options.covariances = datasets.default_covariance_path(options.dataset)
    options.task_index = tasks.resolve_task_index(options.task_index)
    if options.threads is None:
        options.threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("OMP_NUM_THREADS") or 1)
    options.output = tasks.result_path(options.results_directory, options.job, options.task_index)
    return options, tasks.task_parameters(options.job, options.task_index)


def limit_threads(threads: int) -> None:
    """Use at most ``threads`` CPU threads in PyTorch (BLAS reads OMP_NUM_THREADS at start-up)."""
    if threads < 1:
        raise ValueError("threads must be at least 1")
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def load_covariances(path) -> dict:
    """Read the covariances of all subjects written by `prepare_covariances`."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def subject_mask(data: dict, subject: int) -> np.ndarray:
    """Mask of the trials of one subject."""
    mask = data["subjects"] == subject
    if not mask.any():
        raise ValueError(f"subject {subject} is absent from the covariance file")
    return mask


def subject_trials(data: dict, subject: int) -> tuple[np.ndarray, np.ndarray]:
    """Covariances and labels of one subject, in the order of MOABB."""
    mask = subject_mask(data, subject)
    return data["covariances"][mask], data["labels"][mask]


def split_subject(data: dict, subject: int, split_seed: int) -> tuple:
    """Covariances and labels of one subject, and the indices of one 80/20 split (train, test)."""
    from utilities.preprocessing import split_stratified

    covariances, labels = subject_trials(data, subject)
    train_index, test_index = split_stratified(labels, test_size=TEST_SIZE, random_state=split_seed)
    return covariances, labels, train_index, test_index


def fit_subject_mdm(data: dict, subject: int, split_seed: int) -> tuple:
    """MDM of one subject and one 80/20 split.

    Returns the model, the test covariances, the test labels, the indices of
    the test trials among the trials of the subject and the test accuracy.
    """
    from pyriemann.classification import MDM

    covariances, labels, train_index, test_index = split_subject(data, subject, split_seed)
    X_test, y_test = covariances[test_index], labels[test_index]
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    accuracy = float(np.mean(model.predict(X_test) == y_test))
    return model, X_test, y_test, test_index, accuracy


def correct_mdm_trials(model, X_test, y_test, test_index):
    """For each test trial that the MDM classifies correctly: covariance, target class, first columns of a row."""
    from utilities.counterfactuals import _correctly_classified_trials

    for index, C, initial, target in _correctly_classified_trials(model, X_test, y_test):
        trial = {"trial_index": index, "subject_trial_index": int(test_index[index]),
                 "initial_class": initial, "target_class": target}
        yield C, target, trial


def first_session_mask(sessions, subject: int) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the first of the two sessions of one subject, and the two session names."""
    session_names = np.unique(sessions)
    if len(session_names) != 2:
        raise ValueError(f"subject {subject}: expected 2 sessions, found {list(session_names)}")
    return sessions == session_names[0], session_names


def format_vector(vector) -> str:
    """Vector as space-separated numbers with 10 significant digits."""
    return " ".join(f"{value:.10g}" for value in np.asarray(vector, dtype=float))


def write_rows(rows: list[dict], path: Path) -> None:
    """Write the rows of one task as CSV. The file appears only when it is complete."""
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.replace(path)


def run_task(job: str, description: str, compute, arguments=None) -> None:
    """Common main function: parse, skip a finished task, compute, add the parameters, write.

    Each row also gets the job name (``job``) and the code commit (``commit``, see `code_commit`).
    The covariance file must hold the dataset of the job (`datasets.check_dataset`).
    """
    options, parameters = parse_task_arguments(job, description, arguments)
    if options.output.exists() and not options.force:
        print(f"{options.output} already exists, nothing to do")
        return
    limit_threads(options.threads)
    provenance = {"job": options.job, "commit": code_commit()}
    start = time.perf_counter()
    data = load_covariances(options.covariances)
    datasets.check_dataset(data, options.dataset)
    rows = compute(data, **parameters)
    seconds = time.perf_counter() - start
    for row in rows:
        row["task_seconds"] = seconds
        row["threads"] = options.threads
    write_rows([{**parameters, **row, **provenance} for row in rows], options.output)
    row_count = len(rows)
    print(f"{options.job} task {options.task_index} {parameters}: {row_count} rows in {seconds:.0f} s "
          f"-> {options.output}")
