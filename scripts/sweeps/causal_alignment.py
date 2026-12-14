"""Batch 7: leave one subject out with a causal alignment of the test session.

Jobs 5 and 10 align the second session of the left-out subject with
statistics of the complete second session (``recentred_unsupervised``,
``rotated_unsupervised``). An online system cannot do this: when it
classifies a trial, the later trials do not exist yet. This job aligns
each trial of the second session with causal statistics only.

Causal rule. The statistics that align trial n of the second session use
only:

- the trials of the second session recorded before trial n, without their
  labels;
- the first session of the same subject (a calibration session recorded on
  an earlier day), with its labels.

No label of the second session is used. The trial order is the order of
the covariance file: MOABB gives the runs of a session in increasing order
("0" to "5") and the trials of a run in increasing time of their event. The
task checks that the session names are exactly the sessions of the dataset
(``0train`` and ``1test`` for BNCI2014_001, ``1`` and ``2`` for
Lee2019_MI, see `scripts.sweeps.datasets`), that the file has a ``runs``
array and that the run numbers of the second session do not decrease. The
BNCI2014_001 file has no event time, so the order of the events inside a
run cannot be checked there: it is the file order, checked by hand on
subject 1 only. A file with the array ``event_samples`` (Lee2019_MI) is also
checked for increasing event times inside each run.

Same sources, models, seeds and settings as job 10. One task trains five
pairs of models (SPDNet and MDM) for one left-out subject and one network
seed. The Lee2019_MI job (batch 11) has the model as a task parameter
(``model_training``): one task trains one pair of models. The "8 training
subjects" below are then the 47 other subjects of the task grid, and the
first session has 200 trials:

- ``raw``: the 8 training subjects without alignment (job 4);
- ``recentred``: each training subject whitened by its own Riemannian mean
  (job 5);
- ``rotated``: each training subject recentred, stretched and rotated to the
  class means of the aligned first session of the left-out subject (job 10,
  ``rotated``);
- ``within``: the 144 raw trials of the first session of the left-out
  subject (job 10, ``within_subject``);
- ``within_recentred``: the first session whitened by its own mean (job 14,
  ``within_subject_recentred``).

Alignments of the second session (column ``alignment``). The ``rotated``
model also stretches each trial with the power of the same statistics
(dispersion of the same trials around the same mean). The other models
only recentre.

- ``none``: no alignment (models ``raw`` and ``within`` only);
- ``session_one_mean``: mean (and power) of the first session;
- ``offline_session_two``: mean (and power) of the complete second session.
  This is the earlier variant. It is not causal and is a reference only;
- ``block_<N>``: mean (and power) of the first N trials of the second
  session, N in `BLOCK_SIZES`. The first N trials are calibration trials:
  they are not evaluated (``evaluated`` is false);
- ``incremental_identity``: before trial n, recentre with M_(n-1), then
  M_n = M_(n-1) #_(1/n) C_n, the point at the fraction 1/n of the AIRM
  geodesic from M_(n-1) to C_n. M_0 is the identity, so trial 1 is not
  aligned and M_1 = C_1;
- ``incremental_session_one_weight_<k>``: M_0 is the mean of the first
  session, and the step is 1/(n + k): the first session counts as k trials.
  With k = 0 (the step 1/n), M_1 = C_1 and the start is forgotten after one
  trial, so this job uses k in `PRIOR_WEIGHTS`;
- ``forgetting_<w>_identity``: M_0 is the identity, and the step is
  max(1/n, w): the incremental mean until 1/n < w, then a constant step
  (exponential forgetting), w in `FORGETTING_STEPS`;
- ``forgetting_<w>_session_one``: M_0 is the mean of the first session, and
  the step is w from the first trial;
- ``block_<N>_from_<S>`` (batch 10, `late_block_alignments`): mean (and power) of
  the N trials S + 1 to S + N of the second session. The trials 1 to S + N
  are calibration trials: they are not evaluated. The block is fixed, like
  ``block_<N>``, but it starts later in the session, so a start-of-session
  effect shorter than S trials does not apply to it;
- ``window_<W>`` (batch 9, `window_alignments`): the mean before trial n is the
  Riemannian mean of the W previous trials (the trials n - W to n - 1,
  counted from 1; fewer at the start). Trial n and the later trials are never
  used. Trial 1 is not aligned (identity), and the mean before trial 2 is
  C_1. The stretching power is the one of the window trials around the window
  mean, and 1 with fewer than `MINIMUM_PAST_TRIALS` trials in the window.

Stretching power of a causal alignment. The geodesic recursion gives each
earlier trial i a weight s_i (1 - s_(i+1)) ... (1 - s_(n-1)), and the start
the weight (1 - s_1) ... (1 - s_(n-1)). The dispersion before trial n is
the weighted mean of the squared AIRM distances of the earlier trials to
M_(n-1). When the start is the first session, its weight multiplies the
mean squared distance of the first-session trials to M_(n-1). When the start
is the identity and fewer than `MINIMUM_PAST_TRIALS` earlier trials exist,
the dispersion is not defined and the power is 1 (no stretching).

Limit of the stretching power on the first trials. The mean of a few trials
is close to those trials, so the dispersion around it is small, and the power
is larger than its settled value. In the results, the median power of the
``rotated`` model with an identity start is 0.71, 0.59, 0.57 and 0.53 on the
trials 3 to 6 (counted from 1), and about 0.4 from trial 20. The computation is not changed,
because that would change the published results.

One row per model, alignment and trial of the second session. The merge
(`scripts.sweeps.causal_alignment_summary`) computes the scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.sweeps import common, datasets
from scripts.sweeps.leave_one_subject_out_recentred import riemannian_mean, whiten
from scripts.sweeps.procrustes_alignment import align_domain, align_sources, rotate_sources, stretch_power
from scripts.sweeps.spdnet_cross_validation import train_and_predict

JOB = "causal-alignment"
BLOCK_SIZES = (5, 10, 20, 40)
# Batch 9: sizes of the sliding windows. 40 is the size of the largest block.
WINDOW_SIZES = (20, 40, 80)
# Batch 10: fixed block of the same size as the largest block, taken later in the session.
LATE_BLOCK_SIZE = 40
LATE_BLOCK_START = 40
PRIOR_WEIGHTS = (10, 144)
FORGETTING_STEPS = (0.05, 0.1)
# With fewer earlier trials the power is 1. With exactly this number the power
# is still too large (see "Limit of the stretching power on the first trials").
MINIMUM_PAST_TRIALS = 2
MODEL_TRAININGS = ("raw", "recentred", "rotated", "within", "within_recentred")
# Models that get the causal alignments, and whether they also stretch.
ALIGNED_MODELS = {"recentred": False, "rotated": True, "within_recentred": False}


@dataclass(frozen=True)
class Alignment:
    """One way to align the second session."""

    name: str
    kind: str  # none, session_one, offline, block, incremental, window
    block_size: int = 0
    start: str = ""  # identity or session_one (incremental kinds only)
    prior_weight: float = 0.0
    forgetting_step: float = 0.0
    window_size: int = 0
    block_start: int = 0  # index of the first trial of a block (batch 10); 0 for the other kinds

    def is_causal(self) -> bool:
        return self.kind != "offline"


def alignments() -> list[Alignment]:
    """Alignments of the models in `ALIGNED_MODELS`.

    The first two are in the order of the test sets of job 10 (calibration,
    then unsupervised), so that the first prediction batch of the SPDNet is
    the same as in job 10.
    """
    result = [Alignment("session_one_mean", "session_one"), Alignment("offline_session_two", "offline")]
    result += [Alignment(f"block_{size}", "block", block_size=size) for size in BLOCK_SIZES]
    result.append(Alignment("incremental_identity", "incremental", start="identity"))
    result += [Alignment(f"incremental_session_one_weight_{weight}", "incremental", start="session_one",
                         prior_weight=float(weight)) for weight in PRIOR_WEIGHTS]
    for step in FORGETTING_STEPS:
        result.append(Alignment(f"forgetting_{step:g}_identity", "incremental", start="identity",
                                forgetting_step=step))
        result.append(Alignment(f"forgetting_{step:g}_session_one", "incremental", start="session_one",
                                forgetting_step=step))
    return result


def window_alignments() -> list[Alignment]:
    """Sliding window alignments of batch 9. They come after `alignments()` in the batch 9 job."""
    return [Alignment(f"window_{size}", "window", window_size=size) for size in WINDOW_SIZES]


def late_block_alignments() -> list[Alignment]:
    """Fixed block of batch 10. It comes after `window_alignments()` in the batch 10 job."""
    name = f"block_{LATE_BLOCK_SIZE}_from_{LATE_BLOCK_START}"
    return [Alignment(name, "block", block_size=LATE_BLOCK_SIZE, block_start=LATE_BLOCK_START)]


def step_sizes(alignment: Alignment, count: int) -> np.ndarray:
    """Geodesic step of each update M_n = M_(n-1) #_(step n) C_n, for n = 1 to ``count``."""
    if alignment.kind != "incremental":
        raise ValueError(f"alignment {alignment.name} has no step")
    position = np.arange(1, count + 1, dtype=float)
    if alignment.start == "identity":
        if alignment.prior_weight != 0:
            raise ValueError("the identity start has no prior weight")
        steps = 1.0 / position
        if alignment.forgetting_step:
            steps = np.maximum(steps, alignment.forgetting_step)
        return steps
    if alignment.start != "session_one":
        raise ValueError(f"unknown start {alignment.start!r}")
    if alignment.forgetting_step:
        return np.full(count, alignment.forgetting_step)
    if alignment.prior_weight <= 0:
        raise ValueError("a start on the first session needs a positive prior weight")
    return 1.0 / (position + alignment.prior_weight)


def squared_distances(mean, matrices) -> np.ndarray:
    """Squared AIRM distance of each matrix to ``mean``: ||log(M^-1/2 C M^-1/2)||_F^2."""
    eigenvalues = np.linalg.eigvalsh(whiten(matrices, mean))
    return np.sum(np.log(eigenvalues) ** 2, axis=-1)


def causal_power(mean, past, past_weights, prior_trials, prior_weight) -> float:
    """Stretching power before a trial, from the earlier trials and the start (see the module docstring)."""
    if prior_trials is None and len(past) < MINIMUM_PAST_TRIALS:
        return 1.0
    weighted_sum = 0.0
    total_weight = 0.0
    if len(past):
        weighted_sum += float(np.sum(past_weights * squared_distances(mean, past)))
        total_weight += float(np.sum(past_weights))
    if prior_trials is not None and prior_weight > 0:
        weighted_sum += prior_weight * float(np.mean(squared_distances(mean, prior_trials)))
        total_weight += prior_weight
    value = weighted_sum / total_weight
    if not value > 0:
        raise ValueError("the causal dispersion must be positive")
    return float(np.sqrt(1.0 / value))


def causal_statistics(matrices, steps, start_mean, prior_trials=None,
                      with_power: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Mean and stretching power used for each trial, computed from the earlier trials only.

    ``matrices`` are in chronological order. Before trial n (0-based
    ``index``), the mean is the result of the updates with the trials 0 to
    n - 1. ``prior_trials`` are the trials of the start (first session), or
    None for the identity start. Returns (means, powers); the powers are 1
    when ``with_power`` is false.
    """
    from pyriemann.geometry.geodesic import geodesic_riemann

    matrices = np.asarray(matrices, dtype=float)
    count = len(matrices)
    if len(steps) != count:
        raise ValueError("one step per trial is required")
    means = np.empty_like(matrices)
    powers = np.ones(count)
    mean = np.asarray(start_mean, dtype=float)
    past_weights = np.zeros(count)
    prior_weight = 1.0
    for index in range(count):
        means[index] = mean
        if with_power:
            powers[index] = causal_power(mean, matrices[:index], past_weights[:index], prior_trials, prior_weight)
        step = float(steps[index])
        moved = geodesic_riemann(mean, matrices[index], step)
        mean = (moved + moved.T) / 2
        past_weights[:index] *= 1.0 - step
        past_weights[index] = step
        prior_weight *= 1.0 - step
    return means, powers


def window_statistics(matrices, window_size: int, with_power: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Mean and stretching power of each trial: statistics of the ``window_size`` previous trials.

    ``matrices`` are in chronological order. Before trial n (0-based
    ``index``), the window holds the trials max(0, n - W) to n - 1. The
    mean is the Riemannian mean of the window, and the identity when the
    window is empty. The power is the one that gives a dispersion of 1 to
    the window trials recentred by their mean, and 1 with fewer than
    `MINIMUM_PAST_TRIALS` trials or when ``with_power`` is false.
    """
    if window_size < 1:
        raise ValueError("the window must hold at least one trial")
    matrices = np.asarray(matrices, dtype=float)
    count = len(matrices)
    means = np.empty_like(matrices)
    powers = np.ones(count)
    identity = np.eye(matrices.shape[1])
    for index in range(count):
        window = matrices[max(0, index - window_size):index]
        if len(window) == 0:
            means[index] = identity
            continue
        mean = riemannian_mean(window)
        means[index] = mean
        if with_power and len(window) >= MINIMUM_PAST_TRIALS:
            powers[index] = stretch_power(whiten(window, mean))
    return means, powers


def align_each(matrices, means, powers) -> np.ndarray:
    """Whiten each trial by its own mean, then raise it to its own power (power 1: whitening only)."""
    from pyriemann.geometry.base import invsqrtm

    roots = invsqrtm(np.asarray(means, dtype=float))
    whitened = roots @ np.asarray(matrices, dtype=float) @ roots
    whitened = (whitened + np.swapaxes(whitened, -1, -2)) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(whitened)
    raised = (eigenvectors * eigenvalues[:, None, :] ** np.asarray(powers, dtype=float)[:, None, None]) \
        @ np.swapaxes(eigenvectors, -1, -2)
    return (raised + np.swapaxes(raised, -1, -2)) / 2


def aligned_second_session(alignment: Alignment, X_first, X_second, first_mean, first_power,
                           stretching: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Second session aligned with ``alignment``.

    Returns the aligned trials, the mean used for each trial and the power
    used for each trial (NaN without stretching). The non-incremental kinds
    use the functions of jobs 5 and 10 (`whiten`, `align_domain`), so their
    test sets are the same arrays as in those jobs.
    """
    count = len(X_second)
    if alignment.kind == "incremental":
        start_mean = first_mean if alignment.start == "session_one" else np.eye(X_second.shape[1])
        prior_trials = X_first if alignment.start == "session_one" else None
        means, powers = causal_statistics(X_second, step_sizes(alignment, count), start_mean,
                                          prior_trials, with_power=stretching)
        aligned = align_each(X_second, means, powers)
        return aligned, means, powers if stretching else np.full(count, np.nan)
    if alignment.kind == "window":
        means, powers = window_statistics(X_second, alignment.window_size, with_power=stretching)
        aligned = align_each(X_second, means, powers)
        return aligned, means, powers if stretching else np.full(count, np.nan)
    if alignment.kind == "session_one":
        mean, power = first_mean, first_power
    elif alignment.kind == "offline":
        mean = riemannian_mean(X_second)
        power = stretch_power(whiten(X_second, mean))
    elif alignment.kind == "block":
        block_end = alignment.block_start + alignment.block_size
        valid = alignment.block_start >= 0 and alignment.block_size > 0 and block_end < count
        if not valid:
            raise ValueError(f"block of {alignment.block_size} trials from trial {alignment.block_start} "
                             f"for a session of {count} trials")
        block = X_second[alignment.block_start:block_end]
        mean = riemannian_mean(block)
        power = stretch_power(whiten(block, mean))
    else:
        raise ValueError(f"alignment {alignment.name} has no statistics")
    aligned = align_domain(X_second, mean, power) if stretching else whiten(X_second, mean)
    means = np.repeat(mean[None], count, axis=0)
    return aligned, means, np.full(count, power if stretching else np.nan)


EXPECTED_SESSIONS = datasets.settings(datasets.DEFAULT_DATASET).sessions


def first_session_mask_and_names(test_sessions, test_runs, expected_sessions=EXPECTED_SESSIONS,
                                 test_event_samples=None) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the first session and the session names; checks the sessions and the trial order.

    The session names must be exactly ``expected_sessions`` (the sessions of
    the dataset, `datasets.DatasetSettings.sessions`), and the runs of the
    second session must not decrease. The run order is the integer at the
    start of the run name (MOABB: ``0`` to ``5`` for BNCI2014_001, ``1train``
    and ``4test`` for Lee2019_MI). A missing ``test_runs`` is an error. When
    the file gives the event samples (``test_event_samples``), the events of
    each run of the second session must also be in increasing time; without
    them, the order inside a run cannot be checked.
    """
    if test_runs is None:
        raise ValueError("the covariance file has no 'runs' array, so the trial order cannot be checked")
    session_names = np.unique(test_sessions)
    if tuple(str(name) for name in session_names) != tuple(expected_sessions):
        expected_names = list(expected_sessions)
        found_names = list(session_names)
        raise ValueError(f"expected the sessions {expected_names}, found {found_names}")
    first = test_sessions == session_names[0]
    second_runs = np.asarray(test_runs[~first])
    run_numbers = np.array([datasets.leading_number(run) for run in second_runs])
    if np.any(np.diff(run_numbers) < 0):
        raise ValueError("the trials of the second session are not in run order")
    if test_event_samples is not None:
        second_samples = np.asarray(test_event_samples)[~first]
        for run in np.unique(second_runs):
            samples = second_samples[second_runs == run]
            if np.any(np.diff(samples) <= 0):
                raise ValueError(f"the trials of run {run} of the second session are not in time order")
    return first, session_names


def diagnostic_mean_distances(means, X_second) -> np.ndarray:
    """Diagnostic only: AIRM distance of each mean used to the mean of the complete second session.

    The mean of the complete second session contains the later trials. It is
    never used to align a trial. It only fills the column
    ``mean_distance_to_session_mean``.
    """
    from pyriemann.geometry.distance import distance_riemann

    complete_session_mean = riemannian_mean(X_second)
    return np.array([distance_riemann(mean, complete_session_mean) for mean in means])


def compute(data, test_subject: int, network_seed: int, model_training: str | None = None) -> list[dict]:
    """Rows of one task. The task of a job with the parameter ``model_training`` trains this model only."""
    model_trainings = MODEL_TRAININGS if model_training is None else (model_training,)
    return compute_alignments(data, test_subject, network_seed, alignments(), model_trainings)


def compute_alignments(data, test_subject: int, network_seed: int, aligned_alignments,
                       model_trainings=MODEL_TRAININGS) -> list[dict]:
    """Rows of one task, with the alignments ``aligned_alignments`` for the models of `ALIGNED_MODELS`.

    The alignments are stacked in the given order to form the test set of
    each pair of models. A job that adds alignments to the batch 7 list
    must put them after it, so that the batch 7 rows keep their position.
    ``model_trainings`` selects the models to train, in the order of
    `MODEL_TRAININGS`. Each model has its own seeded training, so a model
    gives the same rows alone or with the other models.
    """
    from utilities.classification.mdm import evaluate_mdm

    covariances, labels, subjects = data["covariances"], data["labels"], data["subjects"]
    if not np.any(subjects == test_subject):
        raise ValueError(f"subject {test_subject} is absent from the covariance file")
    train_mask = subjects != test_subject
    X_train, y_train, groups = covariances[train_mask], labels[train_mask], subjects[train_mask]
    X_test, y_test = covariances[~train_mask], labels[~train_mask]
    for model in model_trainings:
        if model not in MODEL_TRAININGS:
            known = list(MODEL_TRAININGS)
            raise ValueError(f"unknown model training {model!r}; expected one of {known}")
    test_runs = data["runs"][~train_mask] if "runs" in data else None
    test_samples = data["event_samples"][~train_mask] if "event_samples" in data else None
    dataset_name = datasets.dataset_of(data)
    if test_samples is None and dataset_name != datasets.DEFAULT_DATASET:
        raise ValueError(f"the {dataset_name} covariance file has no 'event_samples' array, "
                         "so the trial order inside a run cannot be checked")
    expected_sessions = datasets.settings(dataset_name).sessions
    if len(expected_sessions) != 2:
        session_count = len(expected_sessions)
        raise ValueError(f"the causal alignment needs two sessions, {dataset_name} has {session_count}")
    first, session_names = first_session_mask_and_names(data["sessions"][~train_mask], test_runs,
                                                        expected_sessions, test_samples)
    X_first, y_first = X_test[first], y_test[first]
    X_second, y_second = X_test[~first], y_test[~first]
    second_runs = test_runs[~first]
    count = len(X_second)

    # Statistics of the first session (labels allowed) and the models of job 10 and job 14.
    first_mean = riemannian_mean(X_first)
    first_power = stretch_power(whiten(X_first, first_mean))
    trainings = {
        "raw": (X_train, y_train),
        "within": (X_first, y_first),
        "within_recentred": (whiten(X_first, first_mean), y_first),
    }
    # The aligned sources are computed only when a selected model needs them (memory).
    if "recentred" in model_trainings or "rotated" in model_trainings:
        recentred_sources, stretched_sources, _ = align_sources(X_train, groups)
        trainings["recentred"] = (recentred_sources, y_train)
        if "rotated" in model_trainings:
            aligned_first = align_domain(X_first, first_mean, first_power)
            rotated_sources, _ = rotate_sources(stretched_sources, y_train, groups, aligned_first, y_first)
            trainings["rotated"] = (rotated_sources, y_train)
        del stretched_sources

    common_columns = {
        "train_subjects": " ".join(str(subject) for subject in np.unique(groups)),
        "first_session": str(session_names[0]),
        "second_session": str(session_names[1]),
        "target_first_dispersion": float(1.0 / first_power**2),
    }
    rows = []
    for model in MODEL_TRAININGS:
        if model not in model_trainings:
            continue
        X_model, y_model = trainings[model]
        if model in ALIGNED_MODELS:
            stretching = ALIGNED_MODELS[model]
            model_alignments = list(aligned_alignments)
            sets = [aligned_second_session(alignment, X_first, X_second, first_mean, first_power, stretching)
                    for alignment in model_alignments]
        else:
            model_alignments = [Alignment("none", "none")]
            sets = [(X_second, np.repeat(np.eye(X_second.shape[1])[None], count, axis=0), np.full(count, np.nan))]
        stacked = np.concatenate([aligned for aligned, _, _ in sets])
        spdnet, losses, seconds = train_and_predict(X_model, y_model, stacked, network_seed)
        _, mdm, _ = evaluate_mdm(X_model, y_model, stacked)
        for position, (alignment, (_, means, powers)) in enumerate(zip(model_alignments, sets)):
            part = slice(position * count, (position + 1) * count)
            if alignment.kind == "none":
                mean_distances = np.full(count, np.nan)
            else:
                mean_distances = diagnostic_mean_distances(means, X_second)
            for index in range(count):
                rows.append({
                    "model_training": model,
                    "alignment": alignment.name,
                    "alignment_kind": alignment.kind,
                    "causal": alignment.is_causal(),
                    "block_size": alignment.block_size,
                    "start": alignment.start,
                    "prior_weight": alignment.prior_weight,
                    "forgetting_step": alignment.forgetting_step,
                    "window_size": alignment.window_size,
                    "block_start": alignment.block_start,
                    "trial_index": index,
                    "run": str(second_runs[index]),
                    "label": str(y_second[index]),
                    "evaluated": index >= alignment.block_start + alignment.block_size,
                    "spdnet_prediction": str(spdnet[part][index]),
                    "mdm_prediction": str(mdm[part][index]),
                    "mean_distance_to_session_mean": float(mean_distances[index]),
                    "stretch_power": float(powers[index]),
                    **common_columns,
                    "train_trials": len(X_model),
                    "test_trials": count,
                    "first_loss": losses[0], "final_loss": losses[-1], "training_seconds": seconds,
                })
    return rows


def main(arguments=None) -> None:
    common.run_task(JOB, __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
