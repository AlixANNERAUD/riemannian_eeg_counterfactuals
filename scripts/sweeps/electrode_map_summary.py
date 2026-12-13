"""Merged tables of the electrode-map jobs (20: `mdm-electrode-maps`, 21: `spdnet-electrode-maps`).

`merge_results.merge_all` calls `merge_electrode_maps` for each model. Tables,
with ``<model>`` = ``mdm`` or ``spdnet``:

- ``<model>_electrode_maps_trials.csv.gz``: the rows of the tasks (one row
  per trial and direction);
- ``<model>_electrode_maps_summary.csv``: one row per scope (``all`` or one
  subject), target class (``all`` or one class) and direction: flips,
  diagonal share, Spearman correlation between the Riemannian map and the
  power map, checks;
- ``<model>_electrode_maps_electrodes.csv``: the same groups, one row per
  electrode: Riemannian share, power change, energy of the normalised
  pattern and of the normalised filter, loading of the leading pattern;
- ``<model>_pattern_maps.csv``: sign-free summaries of the rank-one patterns
  (analysis B) for the method 1 patterns and for the random baseline, with
  the normalised pattern ``v~`` (sources ``method_1``, ``random``) and the
  raw pattern ``v`` (sources ``method_1_raw``, ``random_raw``);
- ``<model>_pattern_agreement.csv``: ``|cos|`` between the leading patterns
  of two splits, two network seeds or two subjects, between the patterns or
  whitened axes of the same trial with two network seeds, and the baselines:
  method 1 against the random axis of the same trial
  (``random_axis_same_trial``) or against the leading pattern of the random
  axes of the same task and class (``random_axes_same_task``). A pattern
  ``C^1/2 u`` keeps the common mode of ``C``, so two unrelated patterns of a
  trial already have a large ``|cos|``. The whitened axes ``u`` (source
  ``method_1_axis``) do not have this bias;
- ``<model>_electrode_maps_agreement.csv``: flip distances compared with the
  same trials of job 1 (MDM) or job 3 (SPDNet).

Conventions. The maps of a counterfactual exist only when the search finds a
flip in the budget, so every statistic of this module uses the successful
searches only, and each table gives their count (``trials``). The
normalised pattern ``v~`` of a trial has unit norm, so its energy map is
``v~_i^2``. The leading pattern of a group is the leading eigenvector of the
mean of ``v~ v~^T``, and its ``explained_share`` is the leading eigenvalue
(the trace is 1). Ranks count from 1 (the largest value).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

# Motor areas of the hands and their neighbours on the 22 electrodes of BNCI2014_001.
LEFT_CENTRAL = ("C3", "FC3", "C1", "C5", "CP3")
RIGHT_CENTRAL = ("C4", "FC4", "C2", "C6", "CP4")
CENTRAL = LEFT_CENTRAL + RIGHT_CENTRAL
DIRECTIONS = {"mdm": ("reference", "gradient", "gradient_rank1"), "spdnet": ("gradient", "gradient_rank1")}
EARLIER_JOBS = {"mdm": "mdm-directions", "spdnet": "spdnet-directions"}
TASK_KEYS = {"mdm": ["subject", "split_seed"], "spdnet": ["subject", "split_seed", "network_seed"]}
# Pattern sources of analysis B: method 1 and the random axes, normalised (v~) or raw (v).
SOURCES = {"method_1": "pattern", "random": "random_pattern",
           "method_1_raw": "raw_pattern", "random_raw": "random_raw_pattern"}


def electrode_names(trials: pd.DataFrame) -> list[str]:
    """Electrode names, in the order of the ``riemannian_share_<electrode>`` columns."""
    prefix = "riemannian_share_"
    return [column[len(prefix):] for column in trials.columns if column.startswith(prefix)]


def electrode_matrix(trials: pd.DataFrame, prefix: str, names) -> np.ndarray:
    return trials[[f"{prefix}_{name}" for name in names]].to_numpy(dtype=float)


def ranks(values) -> np.ndarray:
    """Rank of each value, 1 for the largest."""
    order = np.argsort(-np.asarray(values, dtype=float), kind="stable")
    result = np.empty(len(order), dtype=int)
    result[order] = np.arange(1, len(order) + 1)
    return result


def leading_pattern(patterns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leading eigenvector (sign fixed) and eigenvalues of the mean of ``v v^T`` over unit rows ``v``."""
    mean = patterns.T @ patterns / len(patterns)
    values, vectors = np.linalg.eigh(mean)
    vector = vectors[:, -1]
    vector = vector * np.sign(vector[np.argmax(np.abs(vector))])
    return vector, values[::-1]


def groups(trials: pd.DataFrame):
    """``(scope, target_name, rows)`` for every scope (all, each subject) and target class (all, each class)."""
    scopes = [("all", trials), *((str(subject), rows) for subject, rows in trials.groupby("subject"))]
    for scope, rows in scopes:
        yield scope, "all", rows
        for target, target_rows in rows.groupby("target_name"):
            yield scope, str(target), target_rows


def region_share(energy: np.ndarray, names, region) -> float:
    """Share of an energy map on the electrodes of ``region``."""
    mask = np.isin(names, region)
    return float(energy[mask].sum() / energy.sum())


def summarise_directions(trials: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per scope, target class and direction: flips, diagonal share, Spearman correlations, checks."""
    from scripts.sweeps.electrode_map_rows import spearman
    from scripts.sweeps.merge_results import quantile, quantiles

    names = electrode_names(trials)
    rows = []
    for scope, target, group in groups(trials):
        for direction in DIRECTIONS[model]:
            rows_of_direction = group[group["direction"] == direction]
            found = rows_of_direction[rows_of_direction["success"].astype(bool)]
            row = {"scope": scope, "target_name": target, "direction": direction,
                   "searches": len(rows_of_direction), "trials": len(found),
                   "flip_share": len(found) / len(rows_of_direction) if len(rows_of_direction) else np.nan,
                   **quantiles(found["distance_ratio"], "distance_ratio"),
                   **quantiles(found["diagonal_share"], "diagonal_share"),
                   **quantiles(found["spearman_riemannian_power"], "spearman_riemannian_power"),
                   "spearman_riemannian_power_positive_share": float((found["spearman_riemannian_power"] > 0).mean()),
                   "counterfactual_distance_error_max": float(
                       np.max(np.abs(found["counterfactual_distance"] - found["distance"]))) if len(found) else np.nan}
            shares = electrode_matrix(found, "riemannian_share", names)
            power = np.abs(electrode_matrix(found, "power_change_db", names))
            row["mean_map_spearman_riemannian_power"] = spearman(shares.mean(axis=0), power.mean(axis=0))
            if direction == "gradient_rank1":
                row.update({
                    "spearman_riemannian_filter_median": quantile(found["spearman_riemannian_filter"], 0.5),
                    "spearman_riemannian_filter_min": float(found["spearman_riemannian_filter"].min()),
                    "spearman_power_pattern_min": float(found["spearman_power_pattern"].min()),
                    "closed_form_error_max": float(found["closed_form_error"].max()),
                    "power_increase_share": float((found["eigenvalue_sign"] > 0).mean()),
                    **quantiles(found["power_factor"], "power_factor"),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_electrodes(trials: pd.DataFrame, model: str) -> pd.DataFrame:
    """One row per scope, target class, direction and electrode."""
    names = electrode_names(trials)
    rows = []
    for scope, target, group in groups(trials):
        for direction in DIRECTIONS[model]:
            found = group[(group["direction"] == direction) & group["success"].astype(bool)]
            if found.empty:
                continue
            shares = electrode_matrix(found, "riemannian_share", names)
            power = electrode_matrix(found, "power_change_db", names)
            columns = {
                "riemannian_share_median": np.median(shares, axis=0),
                "riemannian_share_q1": np.quantile(shares, 0.25, axis=0),
                "riemannian_share_q3": np.quantile(shares, 0.75, axis=0),
                "riemannian_share_mean": shares.mean(axis=0),
                "riemannian_share_rank": ranks(shares.mean(axis=0)),
                "power_change_db_median": np.median(power, axis=0),
                "absolute_power_change_db_mean": np.abs(power).mean(axis=0),
                "absolute_power_change_rank": ranks(np.abs(power).mean(axis=0)),
            }
            if direction == "gradient_rank1":
                pattern = electrode_matrix(found, "pattern", names)
                energy = (pattern ** 2).mean(axis=0)
                loading, _ = leading_pattern(pattern)
                random_energy = (electrode_matrix(found, "random_pattern", names) ** 2).mean(axis=0)
                filter_energy = (electrode_matrix(found, "filter", names) ** 2).mean(axis=0)
                raw_energy = (electrode_matrix(found, "raw_pattern", names) ** 2).mean(axis=0)
                columns.update({
                    "pattern_energy_mean": energy, "pattern_energy_rank": ranks(energy),
                    "leading_pattern": loading, "leading_pattern_rank": ranks(loading ** 2),
                    "raw_pattern_energy_mean": raw_energy, "raw_pattern_energy_rank": ranks(raw_energy),
                    "filter_energy_mean": filter_energy, "filter_energy_rank": ranks(filter_energy),
                    "random_pattern_energy_mean": random_energy, "random_pattern_energy_rank": ranks(random_energy),
                })
            for position, name in enumerate(names):
                rows.append({"scope": scope, "target_name": target, "direction": direction, "electrode": name,
                             "trials": len(found),
                             **{key: values[position] for key, values in columns.items()}})
    return pd.DataFrame(rows)


def pattern_summary(patterns: np.ndarray, names) -> dict:
    """Sign-free summaries of unit patterns: mean energy map and leading pattern, with the motor areas."""
    names = np.asarray(names)
    energy = (patterns ** 2).mean(axis=0)
    loading, eigenvalues = leading_pattern(patterns)
    energy_ranks = ranks(energy)
    loading_ranks = ranks(loading ** 2)
    row = {"trials": len(patterns), "explained_share": float(eigenvalues[0]),
           "second_eigenvalue": float(eigenvalues[1]),
           "central_energy_share": region_share(energy, names, CENTRAL),
           "c3_c4_energy_share": region_share(energy, names, ("C3", "C4")),
           "left_central_energy_share": region_share(energy, names, LEFT_CENTRAL),
           "right_central_energy_share": region_share(energy, names, RIGHT_CENTRAL),
           "leading_central_energy_share": region_share(loading ** 2, names, CENTRAL),
           "leading_c3_c4_energy_share": region_share(loading ** 2, names, ("C3", "C4")),
           "top_electrode": str(names[np.argmax(energy)]),
           "leading_top_electrode": str(names[np.argmax(loading ** 2)])}
    for electrode in ("C3", "C4"):
        position = int(np.flatnonzero(names == electrode)[0])
        row[f"{electrode.lower()}_energy_rank"] = int(energy_ranks[position])
        row[f"{electrode.lower()}_leading_rank"] = int(loading_ranks[position])
    return row


def summarise_patterns(trials: pd.DataFrame) -> pd.DataFrame:
    """Analysis B: one row per scope, target class and source (method 1 or random axes)."""
    names = electrode_names(trials)
    rank_one = trials[(trials["direction"] == "gradient_rank1") & trials["success"].astype(bool)]
    rows = []
    for scope, target, group in groups(rank_one):
        for source, prefix in SOURCES.items():
            summary = pattern_summary(electrode_matrix(group, prefix, names), names)
            rows.append({"scope": scope, "target_name": target, "source": source,
                         "uniform_central_share": len(CENTRAL) / len(names), **summary})
    return pd.DataFrame(rows)


def task_leading_patterns(rank_one: pd.DataFrame, keys, prefix: str, names) -> pd.DataFrame:
    """Leading pattern of each task and target class (groups with at least 2 trials)."""
    rows = []
    for values, group in rank_one.groupby([*keys, "target_name"]):
        if len(group) < 2:
            continue
        loading, _ = leading_pattern(electrode_matrix(group, prefix, names))
        rows.append({**dict(zip([*keys, "target_name"], values)), "loading": loading})
    return pd.DataFrame(rows)


def pair_cosines(leading: pd.DataFrame, fixed) -> pd.DataFrame:
    """``|cos|`` between the leading patterns of every pair of rows with the same values of ``fixed``."""
    rows = []
    for values, group in leading.groupby(fixed):
        context = dict(zip(fixed, values))
        for (_, first), (_, second) in itertools.combinations(group.iterrows(), 2):
            rows.append({**context, "abs_cosine": float(abs(first["loading"] @ second["loading"]))})
    return pd.DataFrame(rows)


def axis_names(trials: pd.DataFrame) -> list[str]:
    """Labels of the whitened axis coordinates, in the order of the ``whitened_axis_<k>`` columns."""
    prefix = "whitened_axis_"
    return [column[len(prefix):] for column in trials.columns if column.startswith(prefix)]


def same_trial_cosines(rank_one: pd.DataFrame, first: str, second: str, names) -> pd.DataFrame:
    """``|cos|`` between two unit vectors of the same row (for example method 1 and the random axis)."""
    cosines = np.abs(np.sum(electrode_matrix(rank_one, first, names) * electrode_matrix(rank_one, second, names),
                            axis=1))
    return pd.DataFrame({"subject": rank_one["subject"].to_numpy(), "target_name": rank_one["target_name"].to_numpy(),
                         "abs_cosine": cosines})


def leading_versus_random(rank_one: pd.DataFrame, keys, first: str, second: str, names) -> pd.DataFrame:
    """``|cos|`` between the leading patterns of method 1 and of the random axes of the same task and class."""
    method = task_leading_patterns(rank_one, keys, first, names)
    random = task_leading_patterns(rank_one, keys, second, names)
    joined = method.merge(random, on=[*keys, "target_name"], suffixes=("", "_random"))
    cosines = [float(abs(a @ b)) for a, b in zip(joined["loading"], joined["loading_random"])]
    return pd.DataFrame({"subject": joined["subject"], "target_name": joined["target_name"], "abs_cosine": cosines})


def trial_seed_cosines(rank_one: pd.DataFrame, prefix: str, names) -> pd.DataFrame:
    """``|cos|`` between the patterns of the same trial with two network seeds (same split)."""
    rows = []
    keys = ["subject", "split_seed", "subject_trial_index", "target_name"]
    for values, group in rank_one.groupby(keys):
        patterns = electrode_matrix(group, prefix, names)
        for first, second in itertools.combinations(range(len(group)), 2):
            rows.append({**dict(zip(keys, values)), "abs_cosine": float(abs(patterns[first] @ patterns[second]))})
    return pd.DataFrame(rows)


def summarise_agreement(trials: pd.DataFrame, model: str) -> pd.DataFrame:
    """Agreement of the leading patterns between splits, network seeds and subjects."""
    from scripts.sweeps.merge_results import quantiles

    names = electrode_names(trials)
    rank_one = trials[(trials["direction"] == "gradient_rank1") & trials["success"].astype(bool)]
    keys = TASK_KEYS[model]
    seed = ["network_seed"] if model == "spdnet" else []
    comparisons = []
    for source, prefix in SOURCES.items():
        leading = task_leading_patterns(rank_one, keys, prefix, names)
        comparisons.append((source, "splits", pair_cosines(leading, ["subject", *seed, "target_name"])))
        comparisons.append((source, "subjects", pair_cosines(leading, ["split_seed", *seed, "target_name"])))
        if model == "spdnet" and source.startswith("method_1"):
            # The random axis of a trial does not depend on the network seed: no random baseline here.
            comparisons.append((source, "network_seeds",
                                pair_cosines(leading, ["subject", "split_seed", "target_name"])))
            comparisons.append((source, "network_seeds_same_trial", trial_seed_cosines(rank_one, prefix, names)))
    # Baselines: method 1 against the random axis of the same trial, or of the same task and class.
    for source, random_source in (("method_1", "random"), ("method_1_raw", "random_raw")):
        prefix, random_prefix = SOURCES[source], SOURCES[random_source]
        comparisons.append((source, "random_axis_same_trial", same_trial_cosines(rank_one, prefix, random_prefix, names)))
        comparisons.append((source, "random_axes_same_task",
                            leading_versus_random(rank_one, keys, prefix, random_prefix, names)))
    # The whitened axis u: no common mode of C, so two random axes give a small |cos|.
    coordinates = axis_names(trials)
    comparisons.append(("method_1_axis", "random_axis_same_trial",
                        same_trial_cosines(rank_one, "whitened_axis", "random_whitened_axis", coordinates)))
    if model == "spdnet":
        comparisons.append(("method_1_axis", "network_seeds_same_trial",
                            trial_seed_cosines(rank_one, "whitened_axis", coordinates)))
    rows = []
    for source, comparison, pairs in comparisons:
        if pairs.empty:
            continue
        scopes = [("all", pairs)]
        if comparison != "subjects":
            scopes += [(str(subject), group) for subject, group in pairs.groupby("subject")]
        for scope, group in scopes:
            for target, target_group in [("all", group), *group.groupby("target_name")]:
                rows.append({"scope": scope, "target_name": str(target), "source": source, "comparison": comparison,
                             "pairs": len(target_group), **quantiles(target_group["abs_cosine"], "abs_cosine"),
                             "abs_cosine_above_half_share": float((target_group["abs_cosine"] > 0.5).mean())})
    return pd.DataFrame(rows)


def compare_with_earlier(trials: pd.DataFrame, earlier: pd.DataFrame | None, model: str) -> pd.DataFrame:
    """Flip distances of jobs 20 and 21 against the same trials of job 1 or 3 (all tasks and the first task)."""
    if earlier is None:
        return pd.DataFrame()
    keys = [*TASK_KEYS[model], "trial_index"]
    first_task = {"subject": 1, "split_seed": 0, "network_seed": 42}
    rows = []
    for direction in DIRECTIONS[model]:
        new = trials[trials["direction"] == direction].set_index(keys)
        old = earlier.set_index(keys)
        joined = new.join(old[[f"{direction}_success", f"{direction}_distance"]], how="outer")
        for scope in ("all", "first_task"):
            part = joined
            if scope == "first_task":
                mask = np.ones(len(part), dtype=bool)
                for key in TASK_KEYS[model]:
                    mask &= part.index.get_level_values(key) == first_task[key]
                part = part[mask]
            new_success = part["success"].astype("boolean")
            old_success = part[f"{direction}_success"].astype("boolean")
            both = (new_success & old_success).fillna(False).to_numpy(dtype=bool)
            difference = np.abs(part["distance"] - part[f"{direction}_distance"])[both]
            rows.append({
                "direction": direction, "scope": scope, "trials": len(part),
                "missing_in_new": int(new_success.isna().sum()), "missing_in_earlier": int(old_success.isna().sum()),
                "success_mismatches": int((new_success != old_success).fillna(True).sum()),
                "flips": int(both.sum()),
                "distance_difference_max": float(difference.max()) if both.any() else np.nan,
                "distance_ratio_median": float(part["distance_ratio"][both].median()) if both.any() else np.nan,
            })
    return pd.DataFrame(rows)


def merge_electrode_maps(model: str, trials: pd.DataFrame, earlier: dict) -> dict[str, pd.DataFrame]:
    """All merged tables of one electrode-map job."""
    from scripts.sweeps.merge_results import require_ok_status

    require_ok_status(trials, f"{model}-electrode-maps")
    agreement = compare_with_earlier(trials, earlier.get(EARLIER_JOBS[model]), model)
    if not agreement.empty:
        print(f"{model}-electrode-maps: comparison with {EARLIER_JOBS[model]}:")
        print(agreement.to_string(index=False))
    return {
        f"{model}_electrode_maps_trials.csv.gz": trials,
        f"{model}_electrode_maps_summary.csv": summarise_directions(trials, model),
        f"{model}_electrode_maps_electrodes.csv": summarise_electrodes(trials, model),
        f"{model}_pattern_maps.csv": summarise_patterns(trials),
        f"{model}_pattern_agreement.csv": summarise_agreement(trials, model),
        f"{model}_electrode_maps_agreement.csv": agreement,
    }
