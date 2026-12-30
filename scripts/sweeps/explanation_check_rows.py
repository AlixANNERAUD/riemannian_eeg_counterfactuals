"""Rows of one task of the explanation checks of batches 15 and 16 (MDM and SPDNet).

Notation: C is the covariance of a correctly classified test trial of class c,
t is the other class, G is the margin gradient at C in the whitened
coordinates of C, M_t is the MDM mean of class t, delta is the AIRM distance.

Directions: ``gradient_rank1`` and ``gradient_rank3`` keep the 1 or 3
components of G with the largest ``|lambda_j|``, ``gradient`` is G,
``reference`` is the geodesic to M_t, and the control ``random_rank1`` is the
random unit axis u of `control_axis` with the sign s of ``s u^T G u > 0``. The
control does no search: it moves by the distance of ``gradient_rank1`` of the
same trial and stop.

Stops: ``boundary`` is the first margin above 0 within 1 delta(C, M_t),
``typical`` the first margin above kappa_typical within 3 delta(C, M_t).
kappa_typical is the median margin toward t of the test trials of class t that
the model classifies correctly.

A long ray leaves the range of double precision. The search stops at the last
grid point where the condition number of X is at most `MAXIMUM_CONDITION`.
Without a crossing before this numerical limit, the search fails, and the
column ``error`` says "numerical limit". The control has the same limit.

Batch 16 (``mixed=True``) replaces ``gradient`` and ``reference`` by their
sum D = G / ||G|| + L / ||L||, where L is the direction of the geodesic to M_t.
``mixed`` is D, ``mixed_rank1`` and ``mixed_rank3`` keep the 1 or 3 components
of D with the largest absolute eigenvalue. The maps are those of D. Its rows
have two more columns: ``held_out_d5_percentile`` uses the distances to the
test trials of class t (without the trial itself), which no direction uses,
and ``gradient_cosine`` is <S, G> / (||S|| ||G||).

The column ``row_kind`` separates four kinds of rows:

- ``counterfactual``: one row per trial, direction and stop;
- ``real``: one row per test trial, with the plausibility of the real trial of
  its own class (the reference values);
- ``map``: the energy of each electrode (squared entries of the normalised
  pattern and filter), mean over the correctly classified trials, for the
  components 1 to 3 of G, their mean weighted by ``lambda_j^2`` and the random
  axis;
- ``split``: one row with the accuracy, kappa_typical and the real contrast of
  the training trials between the first two electrodes of `PAIR_CONTRASTS`.

Batch 17 pairs one hand with the feet. `PAIR_CONTRASTS` gives the electrodes
and the expected sign of the contrast for each pair of classes.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common

DIRECTIONS = ("gradient_rank1", "gradient_rank3", "gradient", "reference", "random_rank1")
MIXED_DIRECTIONS = ("gradient_rank1", "gradient_rank3", "mixed_rank1", "mixed_rank3", "mixed", "random_rank1")
MATCHED_DIRECTION = "gradient_rank1"
CONTROL = "random_rank1"
STOP_BUDGETS = {"boundary": 1, "typical": 3}
NEAREST_OF_TARGET = 5
NEAREST_OF_BOTH = 10
COMPONENTS = 3
LEFT_GROUP = ("C3", "FC3", "C5", "C1", "CP3")
RIGHT_GROUP = ("C4", "FC4", "C2", "C6", "CP4")
MIDLINE_GROUP = ("FCz", "Cz", "CPz")
# (first class, second class) -> column prefix -> two sets of electrodes. Imagery of a hand decreases
# the power on the other side of the motor cortex, and imagery of the feet decreases it on the midline.
# So a change toward the first class increases the power of the first set relative to the second one,
# and a change toward the second class decreases it.
PAIR_CONTRASTS = {
    ("left_hand", "right_hand"): {"": (("C3",), ("C4",)), "group_": (LEFT_GROUP, RIGHT_GROUP)},
    ("feet", "right_hand"): {"": (("C3",), ("Cz",)), "group_": (LEFT_GROUP, MIDLINE_GROUP)},
    ("feet", "left_hand"): {"": (("C4",), ("Cz",)), "group_": (RIGHT_GROUP, MIDLINE_GROUP)},
}
# Largest condition number of X (largest eigenvalue divided by the smallest one). At 1e13, the comparison
# with 40-digit arithmetic gives an error of at most 5e-5 for the margin and 2e-3 for an AIRM distance.
MAXIMUM_CONDITION = 1e13
NUMERICAL_LIMIT = "numerical limit"
FAILURE = {"success": False, "distance": np.nan, "margin": np.nan, "covariance": None}


def airm_distances(Z, references) -> np.ndarray:
    """AIRM distance from ``Z`` to each matrix of the stack ``references``."""
    from pyriemann.geometry.distance import pairwise_distance

    return pairwise_distance(np.asarray(Z)[None], np.asarray(references), metric="riemann")[0]


def neighbourhood(Z, X_train, y_train, target) -> tuple[float, float]:
    """d5 of ``Z`` and the share of the target class among its 10 nearest training trials."""
    distances = airm_distances(Z, X_train)
    of_target = y_train == target
    d5 = np.mean(np.sort(distances[of_target])[:NEAREST_OF_TARGET])
    nearest = np.argsort(distances, kind="stable")[:NEAREST_OF_BOTH]
    return float(d5), float(np.mean(of_target[nearest]))


def held_out_d5(Z, X_test, y_test, target, own_index: int | None = None) -> float:
    """d5 of ``Z`` among the test trials of the target class, without the test trial ``own_index``."""
    kept = y_test == target
    if own_index is not None:
        kept[own_index] = False
    distances = np.sort(airm_distances(Z, X_test[kept]))
    return float(np.mean(distances[:NEAREST_OF_TARGET]))


def percentile(value: float, reference) -> float:
    """Share of the reference values that are at most ``value``."""
    return float(np.mean(np.asarray(reference) <= value))


def typical_margin(margins, X_test, y_test, predictions, target) -> float:
    """Median margin toward ``target`` of its correctly classified test trials (NaN if there is none)."""
    correct = (y_test == target) & (predictions == target)
    if not correct.any():
        return np.nan
    return float(np.median(margins(X_test[correct])))


def electrode_mean(values, names, electrodes) -> float:
    """Mean of ``values`` over ``electrodes`` (NaN when one of them is absent)."""
    if not set(electrodes) <= set(names):
        return np.nan
    return float(np.mean([values[names.index(electrode)] for electrode in electrodes]))


def contrast_pair(classes) -> tuple[str, str]:
    """Key of `PAIR_CONTRASTS` for the two classes, in any order."""
    for pair in PAIR_CONTRASTS:
        if set(pair) == set(classes):
            return pair
    raise ValueError(f"no contrast for the classes {sorted(classes)}")


def class_power_difference(covariances, labels, pair) -> np.ndarray:
    """D: mean power in dB of each electrode over the trials of the first class minus the second class."""
    power = 10 * np.log10(np.diagonal(covariances, axis1=1, axis2=2))
    first, second = (power[labels == name].mean(axis=0) for name in pair)
    return first - second


def contrast_columns(C, X, target, difference, names, pair=("left_hand", "right_hand")) -> dict:
    """Contrasts of the change from C to X for the pair of classes, and its correlation with D."""
    from scripts.sweeps.electrode_map_rows import power_change_db

    change = power_change_db(C, X)
    sign = 1.0 if target == pair[0] else -1.0
    columns = {}
    for prefix, (first, second) in PAIR_CONTRASTS[pair].items():
        contrast = electrode_mean(change, names, first) - electrode_mean(change, names, second)
        expected = sign * contrast
        agrees = float(expected > 0) if np.isfinite(expected) else np.nan
        columns[f"{prefix}contrast"] = contrast
        columns[f"{prefix}expected_contrast"] = expected
        columns[f"{prefix}contrast_agrees"] = agrees
    correlation = np.corrcoef(difference, change)[0, 1]
    columns["map_correlation"] = float(sign * correlation)
    return columns


def control_axis(subject: int, subject_trial_index: int, n_channels: int) -> np.ndarray:
    """Random unit axis of the control, with one draw per subject and trial.

    `electrode_map_rows.random_axis` depends on the trial number only, so all
    the subjects share its axes. The errors of the control are then correlated
    between the subjects, and the intervals over the subjects are too narrow.
    """
    rng = np.random.default_rng([common.RANDOM_DIRECTION_SEED, subject, subject_trial_index])
    axis = rng.standard_normal(n_channels)
    return axis / np.linalg.norm(axis)


def trial_directions(C, gradient, centre, axis) -> dict:
    """Direction matrix S of each name of `DIRECTIONS`; ``axis`` is the random axis of the control."""
    from utilities.counterfactuals import whitened_log
    from utilities.minimal_rank import magnitude_order, symmetric_components, truncated_direction

    values, vectors = symmetric_components(gradient)
    order = magnitude_order(values)
    slope = axis @ gradient @ axis
    sign = 1.0 if slope >= 0 else -1.0
    return {
        "gradient_rank1": truncated_direction(values, vectors, order, 1),
        "gradient_rank3": truncated_direction(values, vectors, order, COMPONENTS),
        "gradient": gradient,
        "reference": whitened_log(C, centre),
        CONTROL: sign * np.outer(axis, axis),
    }


def mixed_directions(C, gradient, centre, axis) -> dict:
    """Direction matrix S of each name of `MIXED_DIRECTIONS`: the gradient and its sum with the geodesic."""
    from utilities.minimal_rank import magnitude_order, symmetric_components, truncated_direction

    directions = trial_directions(C, gradient, centre, axis)
    reference = directions["reference"]
    mixed = gradient / np.linalg.norm(gradient) + reference / np.linalg.norm(reference)
    values, vectors = symmetric_components(mixed)
    order = magnitude_order(values)
    directions["mixed"] = mixed
    directions["mixed_rank1"] = truncated_direction(values, vectors, order, 1)
    directions["mixed_rank3"] = truncated_direction(values, vectors, order, COMPONENTS)
    return {name: directions[name] for name in MIXED_DIRECTIONS}


def before_numerical_limit(C, S, distance: float) -> bool:
    """True if the condition number of X at this distance is at most `MAXIMUM_CONDITION`."""
    from utilities.counterfactuals import tangent_ray

    try:
        eigenvalues = np.linalg.eigvalsh(tangent_ray(C, S, distance))
    except ValueError:  # X is not positive definite in double precision
        return False
    return bool(eigenvalues[-1] <= MAXIMUM_CONDITION * eigenvalues[0])


def reachable_count(C, S, grid) -> int:
    """Number of points of the grid before the numerical limit.

    The logarithm of the condition number is convex along the ray, and C is
    below the limit. So the points before the limit are the first ones, and a
    bisection finds their number.
    """
    if before_numerical_limit(C, S, grid[-1]):
        return len(grid)
    lower, upper = 0, len(grid) - 1
    while lower < upper:
        middle = (lower + upper) // 2
        if before_numerical_limit(C, S, grid[middle]):
            lower = middle + 1
        else:
            upper = middle
    return lower


def search_ray(C, S, margins, grid, minimum: float) -> dict:
    """First crossing of the ray of S before the numerical limit."""
    from utilities.minimal_rank import first_crossing

    count = reachable_count(C, S, grid)
    found = dict(FAILURE)
    if count:
        found = first_crossing(margins, C, S, grid[:count], minimum_margin=minimum,
                               tolerance=common.DISTANCE_TOLERANCE)
    if count < len(grid) and not found["success"]:
        found["error"] = NUMERICAL_LIMIT
    return found


def control_step(C, S, margins, distance: float) -> dict:
    """The control moves by the distance of another direction, without a search."""
    from utilities.counterfactuals import tangent_ray

    if not before_numerical_limit(C, S, distance):
        return {**FAILURE, "error": NUMERICAL_LIMIT}
    X = tangent_ray(C, S, distance)
    margin = float(margins(X[None])[0])
    return {"success": True, "distance": distance, "margin": margin, "covariance": X}


def search_directions(C, directions: dict, margins, budget: float, level: float):
    """Yield (direction, stop, minimum margin, search result) for every direction and stop."""
    from utilities.minimal_rank import ray_grid

    for stop, multiplier in STOP_BUDGETS.items():
        minimum = 0.0 if stop == "boundary" else level
        grid = ray_grid(budget, common.GRID_SIZE, multiplier)
        results = {}
        for name, S in directions.items():
            if name == CONTROL and results[MATCHED_DIRECTION]["success"]:
                found = control_step(C, S, margins, results[MATCHED_DIRECTION]["distance"])
            elif name == CONTROL or not np.isfinite(minimum):
                found = FAILURE
            else:
                found = search_ray(C, S, margins, grid, minimum)
            results[name] = found
            yield name, stop, minimum, found


def component_maps(C, gradient, axis) -> dict:
    """(component, map) -> energy of each electrode (sum 1), for the components of G and the random axis."""
    from scripts.sweeps.electrode_map_rows import normalised_filter, normalised_pattern
    from utilities.minimal_rank import magnitude_order, symmetric_components

    values, vectors = symmetric_components(gradient)
    order = magnitude_order(values)[:COMPONENTS]
    weights = values[order] ** 2
    maps = {}
    for map_name, transform in (("pattern", normalised_pattern), ("filter", normalised_filter)):
        energies = [transform(C, vectors[:, index]) ** 2 for index in order]
        for rank, energy in enumerate(energies, start=1):
            maps[str(rank), map_name] = energy
        maps["weighted", map_name] = np.average(energies, axis=0, weights=weights)
        maps["random", map_name] = transform(C, axis) ** 2
    return maps


def task_rows(subject: int, X_train, y_train, X_test, y_test, predictions, test_index, centres: dict,
              functions, names: list[str], mixed: bool = False) -> list[dict]:
    """All the rows of one task. The labels are the class names.

    ``centres`` maps a class to its MDM mean. ``functions(target)`` returns the
    margin of a stack of matrices toward ``target`` and the margin gradient.
    ``mixed`` selects the directions and the columns of batch 16.
    """
    from utilities.counterfactuals import distance_to_centre, other_class

    classes = list(centres)
    functions = {target: functions(target) for target in classes}
    rows, references, levels, held_out_references = [], {}, {}, {}
    build_directions = mixed_directions if mixed else trial_directions
    for target in classes:
        members = np.flatnonzero(y_test == target)
        found = [neighbourhood(X_test[index], X_train, y_train, target) for index in members]
        references[target] = np.array([d5 for d5, _ in found])
        levels[target] = typical_margin(functions[target][0], X_test, y_test, predictions, target)
        for index, (d5, share) in zip(members, found):
            rows.append({"row_kind": "real", "trial_index": int(index),
                         "subject_trial_index": int(test_index[index]), "target_class": target, "d5": d5,
                         "d5_percentile": percentile(d5, references[target]),
                         "target_neighbour_share": share})
        if mixed:
            held_out = np.array([held_out_d5(X_test[index], X_test, y_test, target, index)
                                 for index in members])
            held_out_references[target] = held_out
            for row, value in zip(rows[len(rows) - len(members):], held_out):
                row["held_out_d5_percentile"] = percentile(value, held_out)

    pair = contrast_pair(classes)
    difference = class_power_difference(X_train, y_train, pair)
    correct = np.flatnonzero(predictions == y_test)
    map_sums, map_count = {}, 0
    for index in correct:
        C, target = X_test[index], other_class(classes, predictions[index])
        margins, gradient_function = functions[target]
        trial = {"row_kind": "counterfactual", "trial_index": int(index),
                 "subject_trial_index": int(test_index[index]), "target_class": target}
        try:
            budget = distance_to_centre(C, centres[target])
            gradient = gradient_function(C)
            axis = control_axis(subject, int(test_index[index]), len(C))
            directions = build_directions(C, gradient, centres[target], axis)
            original_d5, original_share = neighbourhood(C, X_train, y_train, target)
            original = {"original_d5": original_d5,
                        "original_d5_percentile": percentile(original_d5, references[target]),
                        "original_target_neighbour_share": original_share}
            if mixed:
                original_held_out = held_out_d5(C, X_test, y_test, target)
                original["original_held_out_d5_percentile"] = percentile(original_held_out,
                                                                         held_out_references[target])
            trial_rows = []
            searches = search_directions(C, directions, margins, budget, levels[target])
            for name, stop, minimum, found in searches:
                row = {**trial, "direction": name, "stop": stop, "success": found["success"],
                       "budget": budget, "minimum_margin": minimum, "distance": found["distance"],
                       "margin": found["margin"], **original, "status": "ok",
                       "error": found.get("error", "")}
                if found["success"]:
                    X = found["covariance"]
                    d5, share = neighbourhood(X, X_train, y_train, target)
                    row.update(d5=d5, d5_percentile=percentile(d5, references[target]),
                               target_neighbour_share=share,
                               **contrast_columns(C, X, target, difference, names, pair))
                if mixed:
                    S = directions[name]
                    scale = np.linalg.norm(S) * np.linalg.norm(gradient)
                    row["gradient_cosine"] = float(np.sum(S * gradient) / scale)
                    if found["success"]:
                        held_out = held_out_d5(X, X_test, y_test, target)
                        row["held_out_d5_percentile"] = percentile(held_out, held_out_references[target])
                trial_rows.append(row)
            for key, energy in component_maps(C, directions.get("mixed", gradient), axis).items():
                map_sums[key] = map_sums.get(key, 0) + energy
            map_count += 1
            rows.extend(trial_rows)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            rows.append({**trial, "status": "error", "error": f"{type(error).__name__}: {error}"})

    for (component, map_name), total in map_sums.items():
        energies = {f"energy_{name}": float(value) for name, value in zip(names, total / map_count)}
        rows.append({"row_kind": "map", "component": component, "map": map_name, "trials": map_count,
                     **energies})
    first, second = PAIR_CONTRASTS[pair][""]
    contrast = electrode_mean(difference, names, first) - electrode_mean(difference, names, second)
    contrast_name = "_".join(("lateral_difference", *first, *second)).lower()
    split = {"row_kind": "split", "test_accuracy": float(np.mean(predictions == y_test)),
             "correct_trials": len(correct), contrast_name: contrast}
    split.update({f"typical_margin_{target}": levels[target] for target in classes})
    rows.append(split)
    return rows
