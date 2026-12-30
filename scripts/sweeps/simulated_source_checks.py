"""Batch 18: do the counterfactuals find a source that is known? One model, source site, subject and draw.

The trials are those of `scripts.sweeps.simulated_sources`: one of the two
classes has a stronger simulated source of pattern p. So three facts are
known: the place of the source, the rank of the change of the mean covariance
(one) and the exact counterfactual of each trial, X* (the same trial with the
source power of the other class).

One task runs every contrast of `CONTRASTS_DB`. ``split_seed`` selects the random
classes and the 80/20 split. The models, the directions, the stops and the
control are those of `scripts.sweeps.explanation_check_rows` (batch 15), for
every correctly classified test trial. The SPDNet uses one network seed.

The values are means over the trials. The column ``row_kind`` separates three
kinds of rows:

- ``counterfactual``: one row per contrast, target class, direction and stop.
  ``truth_cosine`` is <S, L*> / (||S|| ||L*||), where S is the direction and
  L* is the direction of the geodesic from C to X*. ``true_rank_one_share`` is
  the largest squared eigenvalue of L* divided by ||L*||^2: the source has a
  random correlation with the trial, so L* does not have exactly the rank one,
  and a rank-one S has a cosine of at most the square root of this share. For
  the successful
  searches, ``remaining_distance`` is delta(X, X*) / delta(C, X*) and
  ``power_correlation`` is the correlation over the electrodes between the
  power changes in dB from C to X and from C to X*;
- ``map``: one row per contrast, component (1 to 3 of the gradient G and the
  random axis) and map (pattern or filter). ``similarity`` is the absolute
  cosine between the normalised map and the normalised pattern of the source,
  p_e / sqrt(C_ee). ``identified`` is the share of the trials where the map is
  more similar to this source than to the sources of the four other sites.
  ``sign_agrees`` is the share of the trials where the eigenvalue is positive
  when the target class has the stronger source and negative in the other case.
  ``component_share`` is lambda_j^2 / ||G||^2;
- ``split``: one row per contrast, with the accuracy, the gain and
  ``trials_identify``: 1 if the power difference between the classes of the
  training trials, without a model, identifies the site.

With the contrast 0, the source has the same power in the two classes. Then X*
is C, and the columns that use X* are empty.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.simulated_sources import CLASSES, simulated_subject

CONTRASTS_DB = (0.0, 3.0, 6.0)
NETWORK_SEED = 42
# AIRM distances below this value come from rounding errors.
ROUNDING_DISTANCE = 1e-6
RANDOM = "random"


def fitted_mdm(data, subject: int, split_seed: int) -> dict:
    """MDM of one split, its test trials and its margin functions by target class."""
    from pyriemann.classification import MDM

    from scripts.sweeps.mdm_minimal_rank import margin_functions
    from utilities.counterfactuals import centres_by_label

    covariances, labels, train_index, test_index = common.split_subject(data, subject, split_seed)
    model = MDM(metric="riemann").fit(covariances[train_index], labels[train_index])
    X_test = covariances[test_index]
    functions = {target: margin_functions(model, target)[:2] for target in CLASSES}
    return {"X_test": X_test, "predictions": model.predict(X_test), "train_index": train_index,
            "test_index": test_index, "centres": centres_by_label(model), "functions": functions}


def fitted_spdnet(data, subject: int, split_seed: int) -> dict:
    """The same contents for the SPDNet, frozen in float64. The centres are those of the MDM."""
    from scripts.sweeps.spdnet_directions import prepare_spdnet_task
    from scripts.sweeps.spdnet_minimal_rank import margin_functions
    from utilities.covariances import validate_covariances

    task = prepare_spdnet_task(data, subject, split_seed, NETWORK_SEED)
    names = [str(name) for name in task["encoder"].classes_]
    centres = {name: task["centres"][code] for code, name in enumerate(names)}
    functions = {name: margin_functions(task["model"], task["network"], code)[:2]
                 for code, name in enumerate(names)}
    return {"X_test": validate_covariances(task["X_test"]), "train_index": task["train_index"],
            "test_index": task["test_index"], "predictions": np.array(names)[task["float64_predictions"]],
            "centres": centres, "functions": functions}


MODELS = {"mdm": fitted_mdm, "spdnet": fitted_spdnet}


def cosine(first, second) -> float:
    """Cosine between two arrays of the same shape."""
    return float(np.sum(first * second) / (np.linalg.norm(first) * np.linalg.norm(second)))


def identifies(similarities, site_index: int) -> float:
    """1 if the largest similarity is the one of the true site."""
    return float(np.argmax(similarities) == site_index)


def map_values(C, gradient, axis, patterns, site_index: int, target: str) -> dict:
    """(component, map) -> values of one trial for the columns of the ``map`` rows."""
    from scripts.sweeps.electrode_map_rows import normalised_filter, normalised_pattern
    from scripts.sweeps.explanation_check_rows import COMPONENTS
    from utilities.minimal_rank import magnitude_order, symmetric_components

    sources = patterns / np.sqrt(np.diag(C))
    values, vectors = symmetric_components(gradient)
    order = magnitude_order(values)[:COMPONENTS]
    total = np.sum(values ** 2)
    expected_sign = 1.0 if target == CLASSES[0] else -1.0
    axes = {str(rank): (vectors[:, index], values[index]) for rank, index in enumerate(order, start=1)}
    axes[RANDOM] = (axis, np.nan)
    rows = {}
    for component, (vector, value) in axes.items():
        for name, transform in (("pattern", normalised_pattern), ("filter", normalised_filter)):
            electrode_map = transform(C, vector)
            similarities = np.array([abs(cosine(electrode_map, source)) for source in sources])
            agrees = float(value * expected_sign > 0) if np.isfinite(value) else np.nan
            rows[component, name] = {
                "similarity": similarities[site_index],
                "identified": identifies(similarities, site_index),
                "sign_agrees": agrees,
                "component_share": value ** 2 / total,
                "energy": electrode_map ** 2,
            }
    return rows


def counterfactual_values(C, truth, directions, margins, budget: float, level: float) -> dict:
    """(direction, stop) -> values of one trial for the columns of the ``counterfactual`` rows."""
    from scripts.sweeps.electrode_map_rows import power_change_db
    from scripts.sweeps.explanation_check_rows import airm_distances, search_directions
    from utilities.counterfactuals import whitened_log

    true_direction = whitened_log(C, truth)
    true_distance = np.linalg.norm(true_direction)
    true_values = np.linalg.eigvalsh(true_direction)
    known = true_distance > ROUNDING_DISTANCE  # Contrast 0: X* is C.
    rows = {}
    for name, stop, _, found in search_directions(C, directions, margins, budget, level):
        row = {"success_rate": float(found["success"]), "distance": found["distance"],
               "truth_cosine": np.nan, "remaining_distance": np.nan, "power_correlation": np.nan}
        if known:
            row["true_distance"] = true_distance
            row["true_rank_one_share"] = np.max(true_values ** 2) / true_distance ** 2
            row["truth_cosine"] = cosine(directions[name], true_direction)
        if known and found["success"]:
            X = found["covariance"]
            row["remaining_distance"] = airm_distances(X, truth[None])[0] / true_distance
            changes = np.corrcoef(power_change_db(C, X), power_change_db(C, truth))
            row["power_correlation"] = changes[0, 1]
        rows[name, stop] = row
    return rows


def trials_identify(covariances, labels, patterns, site_index: int) -> float:
    """1 if the power difference of the training trials is most similar to the power of the true source.

    A weak source of pattern p changes the power of electrode e in dB in proportion to p_e^2 / P_e.
    """
    from scripts.sweeps.explanation_check_rows import class_power_difference

    difference = class_power_difference(covariances, labels, CLASSES)
    power = np.diagonal(covariances, axis1=1, axis2=2).mean(axis=0)
    similarities = [cosine(difference, pattern ** 2 / power) for pattern in patterns]
    return identifies(similarities, site_index)


def mean_columns(rows: list[dict]) -> dict:
    """Mean of each column over the trials, without the empty values."""
    columns = {}
    for name in dict.fromkeys(name for row in rows for name in row):
        values = np.array([row[name] for row in rows if name in row], dtype=float)
        kept = values[np.isfinite(values)]
        columns[name] = float(kept.mean()) if len(kept) else np.nan
    return columns


def contrast_rows(data, model: str, site: str, subject: int, split_seed: int,
                  contrast_db: float) -> list[dict]:
    """Rows of one contrast of the source."""
    from scripts.sweeps.explanation_check_rows import control_axis, trial_directions, typical_margin
    from utilities.counterfactuals import distance_to_centre, other_class

    simulated = simulated_subject(data, subject, site, contrast_db, split_seed)
    fitted = MODELS[model](simulated, subject, split_seed)
    X_test, predictions, test_index = fitted["X_test"], fitted["predictions"], fitted["test_index"]
    y_test = simulated["labels"][test_index]
    truths = simulated["counterparts"][test_index]
    names = [str(name) for name in simulated["channel_names"]]
    patterns = data["patterns"]
    site_index = [str(name) for name in data["sites"]].index(site)
    levels = {target: typical_margin(fitted["functions"][target][0], X_test, y_test, predictions, target)
              for target in CLASSES}
    maps, searches = {}, {}
    correct = np.flatnonzero(predictions == y_test)
    for index in correct:
        C, target = X_test[index], other_class(CLASSES, predictions[index])
        margins, gradient_function = fitted["functions"][target]
        centre = fitted["centres"][target]
        gradient = gradient_function(C)
        axis = control_axis(subject, int(test_index[index]), len(C))
        for key, values in map_values(C, gradient, axis, patterns, site_index, target).items():
            maps.setdefault(key, []).append(values)
        directions = trial_directions(C, gradient, centre, axis)
        budget = distance_to_centre(C, centre)
        found = counterfactual_values(C, truths[index], directions, margins, budget, levels[target])
        for (direction, stop), values in found.items():
            searches.setdefault((target, direction, stop), []).append(values)

    rows = []
    for (target, direction, stop), values in searches.items():
        rows.append({"row_kind": "counterfactual", "contrast_db": contrast_db, "target_class": target,
                     "direction": direction, "stop": stop, "trials": len(values), **mean_columns(values)})
    for (component, map_name), values in maps.items():
        energy = np.mean([row.pop("energy") for row in values], axis=0)
        energies = {f"energy_{name}": float(value) for name, value in zip(names, energy)}
        rows.append({"row_kind": "map", "contrast_db": contrast_db, "component": component, "map": map_name,
                     "trials": len(values), **mean_columns(values), **energies})
    train_index = fitted["train_index"]
    identified = trials_identify(simulated["covariances"][train_index], simulated["labels"][train_index],
                                 patterns, site_index)
    rows.append({"row_kind": "split", "contrast_db": contrast_db, "trials": len(correct),
                 "test_accuracy": float(np.mean(predictions == y_test)), "gain": simulated["gain"],
                 "trials_identify": identified})
    return rows


def compute(data, model: str, site: str, subject: int, split_seed: int) -> list[dict]:
    rows = []
    for contrast_db in CONTRASTS_DB:
        rows.extend(contrast_rows(data, model, site, subject, split_seed, contrast_db))
    return rows


def main(arguments=None) -> None:
    common.run_task("simulated-sources", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
