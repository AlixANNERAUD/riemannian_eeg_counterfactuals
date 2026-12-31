"""Real trials with a simulated source: the class difference is known (batch 18).

Notation: x is the signal of a trial of BNCI2014_001 (22 electrodes, µV),
s is a simulated oscillation (8-13 Hz) with an expected variance of 1, and p
is the pattern of one source: the potential of a dipole at each electrode. The
simulated trial i is ``x_i + g_i p s_i``, where g_i is the gain of the trial.

Every trial has the source, and the class changes only its power. The power
of the source in trial i is, in dB::

    20 log10(g_i / g) = SPREAD_DB z_i + D / 2 for the class strong_source
                        SPREAD_DB z_i - D / 2 for the class weak_source

z_i is a standard normal number, D is the contrast in dB, and g is the median
gain (`BASE_LEVEL_DB`, see `source_gain`). The exact counterfactual of a trial
is the same trial (same x, s and z) with the source power of the other class.

``J`` is the covariance of the 23 signals ``[x; s]`` of one trial. The
covariance of the simulated trial is then exactly ``L J L^T`` with
``L = [I, g_i p]``. So one file holds the trials for every source and
contrast, and no signal is necessary after the preparation::

    python -m scripts.sweeps.simulated_sources

The classes do not depend on the imagined hand. `source_labels` draws them at
random in each session and class of the original trials, so the difference
between the two hands is not a difference between the two simulated classes.

Source patterns. `source_patterns` uses the spherical head model of MNE
(four layers). Each dipole is radial, at 80 % of the head radius, under one
electrode of `SITES`. The potentials are relative to the left mastoid, as in
the recordings.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np

from scripts.sweeps import datasets

DATASET = "BNCI2014_001-simulated-sources"
SITES = ("C3", "C4", "Cz", "Fz", "Pz")
CLASSES = ("strong_source", "weak_source")
REFERENCE_ELECTRODE = "M1"
DIPOLE_DEPTH = 0.8
OSCILLATION_BAND = (8, 13)
FILTER_ORDER = 4
# Samples removed at each end of the simulated oscillation, where the filter starts and stops.
FILTER_MARGIN = 500
SIGNAL_SEED = 18
LABEL_SEED = 1800
AMPLITUDE_SEED = 18000
# Median power of the source, and standard deviation of its power over the trials of a class.
BASE_LEVEL_DB = 3.0
SPREAD_DB = 2.0


def oscillations(count: int, samples: int, sampling_rate: float, seed) -> np.ndarray:
    """``count`` independent band-pass noises (`OSCILLATION_BAND`) with an expected variance of 1."""
    from scipy.signal import butter, sosfiltfilt, sosfreqz

    noise = np.random.default_rng(seed).standard_normal((count, samples + 2 * FILTER_MARGIN))
    sections = butter(FILTER_ORDER, OSCILLATION_BAND, btype="bandpass", fs=sampling_rate, output="sos")
    filtered = sosfiltfilt(sections, noise, axis=-1)
    _, response = sosfreqz(sections, worN=2 ** 14, fs=sampling_rate)
    # The filter runs forward and backward, so the power gain is |H|^4.
    expected_variance = np.mean(np.abs(response) ** 4)
    kept = filtered[:, FILTER_MARGIN:FILTER_MARGIN + samples]
    return kept / np.sqrt(expected_variance)


def source_patterns(names, sites=SITES) -> np.ndarray:
    """Pattern p of each site (rows) at the electrodes ``names``, scaled to a maximum of 1."""
    import mne

    electrodes = [*names, REFERENCE_ELECTRODE]
    info = mne.create_info(electrodes, sfreq=250.0, ch_types="eeg")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Montage name 'standard_1005'")
        info.set_montage("standard_1005")
    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info, verbose="error")
    positions = np.array([channel["loc"][:3] for channel in info["chs"]])
    offsets = positions[[electrodes.index(site) for site in sites]] - sphere["r0"]
    normals = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    head_radius = sphere["layers"][-1]["rad"]
    count = len(sites)
    centres = sphere["r0"] + DIPOLE_DEPTH * head_radius * normals
    dipoles = mne.Dipole(times=np.arange(count) / 1000, pos=centres, amplitude=np.full(count, 1e-8),
                         ori=normals, gof=np.full(count, 100.0))
    forward, _ = mne.make_forward_dipole(dipoles, sphere, info, verbose="error")
    potentials = forward["sol"]["data"].T
    referenced = potentials[:, :-1] - potentials[:, -1:]
    return referenced / np.abs(referenced).max(axis=1, keepdims=True)


def joint_covariances(signals, sampling_rate: float, subject: int) -> np.ndarray:
    """J: covariance of ``[x; s]`` for each trial, in µV². ``signals`` are in volts."""
    from utilities.covariances import compute_covariances

    count, _, samples = signals.shape
    sources = oscillations(count, samples, sampling_rate, [SIGNAL_SEED, subject])
    return compute_covariances(np.concatenate([signals, 1e-6 * sources[:, None, :]], axis=1))


def source_gain(covariances, pattern, level_db: float = BASE_LEVEL_DB) -> float:
    """Median gain g of the source, from its level in dB.

    The level is the increase of the mean power of the trials at the electrode
    where the source changes this power most: ``10 log10(1 + g^2 p_e^2 / P_e)``,
    where P_e is the mean power of electrode e over the original trials.
    """
    power = np.diagonal(covariances, axis1=1, axis2=2).mean(axis=0)
    strongest = np.max(pattern ** 2 / power)
    return float(np.sqrt((10 ** (level_db / 10) - 1) / strongest))


def add_source(joint, pattern, gains) -> np.ndarray:
    """``L J L^T``: the covariances of the trials ``x_i + g_i p s_i``."""
    weights = np.asarray(gains)[:, None] * pattern
    cross = weights[:, :, None] * joint[:, None, -1, :-1]
    source = weights[:, :, None] * weights[:, None, :] * joint[:, -1:, -1:]
    return joint[:, :-1, :-1] + cross + np.swapaxes(cross, 1, 2) + source


def source_labels(labels, sessions, seed) -> np.ndarray:
    """Random simulated classes: one half of the trials of each session and original class is strong."""
    rng = np.random.default_rng(seed)
    simulated = np.full(len(labels), CLASSES[1], dtype=object)
    for session in np.unique(sessions):
        for label in np.unique(labels):
            members = np.flatnonzero((sessions == session) & (labels == label))
            chosen = rng.permutation(members)[:len(members) // 2]
            simulated[chosen] = CLASSES[0]
    return simulated.astype(str)


def simulated_subject(data: dict, subject: int, site: str, contrast_db: float, draw: int) -> dict:
    """The simulated trials of one subject, in the format of a covariance file.

    ``draw`` selects the random classes and the random power of the source.
    ``counterparts`` has the exact counterfactual of each trial.
    """
    selected = data["subjects"] == subject
    joint = data["joint_covariances"][selected]
    pattern = data["patterns"][list(data["sites"]).index(site)]
    sessions = data["sessions"][selected]
    labels = source_labels(data["labels"][selected], sessions, [LABEL_SEED, subject, draw])
    spread = SPREAD_DB * np.random.default_rng([AMPLITUDE_SEED, subject, draw]).standard_normal(len(labels))
    shift = np.where(labels == CLASSES[0], contrast_db / 2, -contrast_db / 2)
    gain = source_gain(joint[:, :-1, :-1], pattern)
    return {"covariances": add_source(joint, pattern, gain * 10 ** ((spread + shift) / 20)),
            "counterparts": add_source(joint, pattern, gain * 10 ** ((spread - shift) / 20)),
            "labels": labels, "subjects": data["subjects"][selected], "sessions": sessions,
            "channel_names": data["channel_names"], "gain": gain}


def main(arguments=None) -> None:
    from scripts.sweeps.common import FILTER_BAND
    from scripts.sweeps.prepare_covariances import write_arrays
    from utilities.preprocessing import load_motor_imagery_epochs

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=datasets.default_covariance_path(DATASET))
    options = parser.parse_args(arguments)
    settings = datasets.settings(DATASET)
    dataset = datasets.moabb_dataset(DATASET)
    blocks = {"joint_covariances": [], "labels": [], "subjects": [], "sessions": []}
    for subject in settings.subjects:
        epochs, labels, metadata = load_motor_imagery_epochs(
            dataset, subjects=[subject], filters=[FILTER_BAND], events=list(settings.events))
        names = [str(name) for name in epochs.ch_names]
        joint = joint_covariances(epochs.get_data(), epochs.info["sfreq"], subject)
        blocks["joint_covariances"].append(joint)
        blocks["labels"].append(np.asarray(labels, dtype=str))
        blocks["subjects"].append(np.full(len(labels), subject))
        blocks["sessions"].append(np.asarray(metadata["session"].astype(str), dtype=str))
        print(f"subject {subject}: {len(labels)} trials")
    arrays = {name: np.concatenate(values) for name, values in blocks.items()}
    arrays.update(channel_names=np.asarray(names), sites=np.asarray(SITES), patterns=source_patterns(names),
                  dataset=np.asarray(DATASET))
    write_arrays(options.output, arrays)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
