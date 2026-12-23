"""Strongest rank-one components of one reference trial, for the MDM and the SPDNet.

Usage, from the repository root::

    PYTHONPATH=. python memo/compute_reference_trial.py [--output-directory memo/tables]

The reference trial is the trial of the notebooks 05, 07 and 09: subject 1 of
BNCI2014_001, split 0, network seed 42, first test trial that both models
classify correctly. The script downloads the subject (or reads the MNE cache)
and trains the SPDNet on CPU. It compares the eigenvalues and the flip
distances with the committed tables of the sweeps, and stops if they differ.

It writes two tables:

- ``reference_trial_components.csv``: one row per model, component and
  electrode, with the eigenvalue, the power factor of the source when the
  three strongest components flip the decision together, and the energies of
  the normalised pattern and of the normalised filter;
- ``reference_trial_full_gradient.csv``: normalised change of the covariance
  at the flip of the full gradient of the MDM, one row per pair of electrodes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.classification import MDM

from utilities.classification.spdnet import SPDNetSettings, encode_labels, fit_spdnet, predict_spdnet
from utilities.counterfactuals import (
    centres_by_label, distance_to_centre, mdm_margin_gradient, other_class, pattern_and_filter,
    search_target_on_ray, tangent_ray,
)
from utilities.minimal_rank import magnitude_order, symmetric_components, truncated_direction
from utilities.spdnet_counterfactuals import (
    freeze_spdnet_float64, search_target_on_ray_spdnet, spdnet_margin_gradient,
)
from utilities.subject_data import load_subject_data, split_reference

# Parameters -------------------------------------------------------------------------------------------
SUBJECT = 1
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
SPLIT_SEED = 0
NETWORK_SEED = 42
EPOCHS = 90
LEARNING_RATE = 1e-3
BATCH_SIZE = 8
LEARNING_RATE_STEP = 20
LEARNING_RATE_FACTOR = 0.9
DEVICE = "cpu"
COMPONENT_COUNT = 3
DISTANCE_TOLERANCE = 1e-6
# Largest relative difference with the committed tables. Another processor changes the training slightly.
TABLE_TOLERANCE = {"mdm": 1e-4, "spdnet": 5e-2}


def normalised_energies(covariance, axis) -> tuple[np.ndarray, np.ndarray]:
    """Energies of the normalised pattern and filter, each with sum 1 (memo, section "Electrode maps")."""
    pattern, filter_weights = pattern_and_filter(covariance, axis)
    precision = np.linalg.inv(covariance)
    pattern_energy = pattern**2 / np.diag(covariance)
    filter_energy = filter_weights**2 / np.diag(precision)
    return pattern_energy / pattern_energy.sum(), filter_energy / filter_energy.sum()


def committed_trial(directory: Path, model: str, trial: int) -> pd.Series:
    table = pd.read_csv(directory / f"{model}_minimal_rank_trials.csv.gz", low_memory=False)
    selected = (table["subject"] == SUBJECT) & (table["split_seed"] == SPLIT_SEED)
    selected = selected & (table["trial_index"] == trial) & (table["minimum_margin"] == 0)
    if "network_seed" in table:
        selected = selected & (table["network_seed"] == NETWORK_SEED)
    rows = table[selected]
    assert len(rows) == 1, len(rows)
    return rows.iloc[0]


def check_value(name: str, value: float, expected: float, tolerance: float) -> None:
    relative_difference = abs(value - expected) / abs(expected)
    print(f"{name}: {value:.6f}, committed {expected:.6f}, relative difference {relative_difference:.1e}")
    assert relative_difference <= tolerance, name


def component_rows(model: str, covariance, gradient, search, expected: pd.Series,
                   channel_names) -> list[dict]:
    """Rows of the strongest components, with the power factors at the flip of their combination."""
    eigenvalues, vectors = symmetric_components(gradient)
    order = magnitude_order(eigenvalues)
    direction = truncated_direction(eigenvalues, vectors, order, COMPONENT_COUNT)
    result = search(direction)
    assert result["success"], model
    distance = result["distance"]
    kept = order[:COMPONENT_COUNT]
    kept_norm = np.linalg.norm(eigenvalues[kept])
    tolerance = TABLE_TOLERANCE[model]
    first_eigenvalue = eigenvalues[kept[0]]
    expected_eigenvalue = expected["gradient_first_eigenvalue"]
    check_value(f"{model} first eigenvalue", first_eigenvalue, expected_eigenvalue, tolerance)
    expected_distance = expected[f"gradient_k{COMPONENT_COUNT:02d}_distance"]
    check_value(f"{model} flip distance", distance, expected_distance, tolerance)
    rows = []
    for number, index in enumerate(kept, start=1):
        eigenvalue = eigenvalues[index]
        coefficient = eigenvalue / kept_norm
        power_factor = np.exp(distance * coefficient)
        pattern_energy, filter_energy = normalised_energies(covariance, vectors[:, index])
        for channel, name in enumerate(channel_names):
            rows.append({
                "model": model, "component": number, "eigenvalue": eigenvalue,
                "flip_distance": distance, "power_factor": power_factor, "electrode": name,
                "pattern_energy": pattern_energy[channel], "filter_energy": filter_energy[channel],
            })
    return rows


def main(arguments=None) -> None:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=repository / "results" / "sweeps")
    parser.add_argument("--output-directory", type=Path, default=repository / "memo" / "tables")
    options = parser.parse_args(arguments)
    options.output_directory.mkdir(parents=True, exist_ok=True)

    subject = load_subject_data(SUBJECT, FILTER_BAND, EVENTS)
    split = split_reference(subject.covariances, subject.labels, test_size=TEST_SIZE,
                            random_state=SPLIT_SEED)
    classes = np.unique(split.y_train)
    encoded_labels = encode_labels(split.y_test, classes)
    mdm = MDM(metric="riemann").fit(split.X_train, split.y_train)
    mdm_predictions = mdm.predict(split.X_test)
    settings = SPDNetSettings(seed=NETWORK_SEED, epochs=EPOCHS, learning_rate=LEARNING_RATE,
                              batch_size=BATCH_SIZE, lr_step=LEARNING_RATE_STEP,
                              lr_gamma=LEARNING_RATE_FACTOR)
    network, _, _ = fit_spdnet(split.X_train, split.y_train, classes, settings, device=DEVICE)
    network_predictions = predict_spdnet(network, split.X_test, device=DEVICE)
    frozen_network = freeze_spdnet_float64(network)

    both_correct = (mdm_predictions == split.y_test) & (network_predictions == encoded_labels)
    trial = int(np.flatnonzero(both_correct)[0])
    covariance = split.X_test[trial]
    start_label = split.y_test[trial]
    target_label = other_class(classes, start_label)
    target_code = 1 - int(encoded_labels[trial])
    budget = distance_to_centre(covariance, centres_by_label(mdm)[target_label])
    print(f"trial {trial}: {start_label} to {target_label}, budget {budget:.4f}")

    def search_mdm(direction):
        return search_target_on_ray(mdm, covariance, direction, target_label, budget,
                                    tolerance=DISTANCE_TOLERANCE)

    def search_spdnet(direction):
        return search_target_on_ray_spdnet(frozen_network, covariance, direction, target_code, budget,
                                           tolerance=DISTANCE_TOLERANCE)

    mdm_gradient = mdm_margin_gradient(mdm, covariance, target_label)
    spdnet_gradient = spdnet_margin_gradient(frozen_network, covariance, target_code)
    mdm_expected = committed_trial(options.results_directory, "mdm", trial)
    spdnet_expected = committed_trial(options.results_directory, "spdnet", trial)
    channel_names = subject.channel_names
    rows = component_rows("mdm", covariance, mdm_gradient, search_mdm, mdm_expected, channel_names)
    rows += component_rows("spdnet", covariance, spdnet_gradient, search_spdnet, spdnet_expected,
                           channel_names)
    components = pd.DataFrame(rows)
    components.insert(0, "trial_index", trial)
    components.insert(1, "initial_class", start_label)
    components.insert(2, "target_class", target_label)
    components.to_csv(options.output_directory / "reference_trial_components.csv", index=False,
                      float_format="%.8g")

    full_direction = mdm_gradient / np.linalg.norm(mdm_gradient)
    full_result = search_mdm(full_direction)
    full_distance = full_result["distance"]
    expected_distance = mdm_expected["gradient_k22_distance"]
    check_value("mdm full gradient", full_distance, expected_distance, TABLE_TOLERANCE["mdm"])
    change = tangent_ray(covariance, full_direction, full_distance) - covariance
    deviations = np.sqrt(np.diag(covariance))
    normalised_change = change / np.outer(deviations, deviations)
    matrix = pd.DataFrame(normalised_change, index=channel_names, columns=channel_names)
    matrix.to_csv(options.output_directory / "reference_trial_full_gradient.csv", index_label="electrode",
                  float_format="%.8g")


if __name__ == "__main__":
    main()
