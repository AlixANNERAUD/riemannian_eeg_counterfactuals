"""Merged tables of the minimal-rank jobs (18: `mdm-minimal-rank`, 19: `spdnet-minimal-rank`).

`merge_results.merge_all` calls `merge_minimal_rank` for each model. Tables,
with ``<model>`` = ``mdm`` or ``spdnet``:

- ``<model>_minimal_rank_trials.csv.gz``: the rows of the tasks;
- ``<model>_minimal_rank_summary.csv``: one row per scope (``all`` or one
  subject), minimum margin and method (``gradient``, ``magnitude``,
  ``contribution``, ``ascent``);
- ``<model>_minimal_rank_checks.csv``: the independent checks of the
  reported counterfactuals, per minimum margin and counterfactual;
- ``<model>_minimal_rank_agreement.csv``: the paired comparison of k = 1, 2
  and n with the jobs of batches 1, 2 and 3;
- ``<model>_minimal_rank_comparisons.csv``: subject-level comparisons with a
  bootstrap interval (the network seeds and splits of a subject share test
  trials, so the subject is the unit).

Conventions: a smallest rank that does not exist (no truncation reaches the
minimum margin) is NaN in the trials and counts as infinite in the medians.
A failed search is NaN in the trials and infinite in the medians. Ratios
between two distances use the trials where both are finite
(`both_success_ratio`), and the table gives their count.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ("gradient", "magnitude", "contribution")
LIMITS = ("1x", "3x")
CHECKED = tuple(f"{method}_kmin_{limit}" for method in METHODS for limit in LIMITS) + ("ascent",)
RANK_CLASSES = (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4_or_more", 4, np.finfo(float).max))
DISTANCE_TOLERANCE = 1e-6
TASK_KEYS = {"mdm": ["minimum_margin", "subject", "split_seed"],
             "spdnet": ["minimum_margin", "subject", "split_seed", "network_seed"]}


def component_count(trials: pd.DataFrame, method: str = "gradient") -> int:
    """Number of components n (the largest k of the distance columns)."""
    return sum(1 for column in trials.columns
               if column.startswith(f"{method}_k") and column.endswith("_distance")
               and column[len(method) + 2:-len("_distance")].isdigit())


def rank_distances(trials: pd.DataFrame, method: str) -> pd.DataFrame:
    """Flip distances of the truncations to k = 1, ..., n components, ``inf`` on failure."""
    count = component_count(trials, method)
    columns = [f"{method}_k{rank:02d}_distance" for rank in range(1, count + 1)]
    return trials[columns].astype(float).fillna(np.inf)


def rank_distribution(ranks: pd.Series, prefix: str) -> dict:
    """Median, quartiles and shares of a smallest-rank column (NaN = no rank, counted as infinite)."""
    from scripts.sweeps.merge_results import quantiles

    values = ranks.astype(float).fillna(np.inf)
    row = {f"{prefix}_trials": len(values), **quantiles(values, prefix)}
    for label, low, high in RANK_CLASSES:
        row[f"{prefix}_share_{label}"] = float(((values >= low) & (values <= high)).mean()) if len(values) else np.nan
    row[f"{prefix}_share_none"] = float(np.isinf(values).mean()) if len(values) else np.nan
    return row


def summarise_method(group: pd.DataFrame, method: str) -> dict:
    """Smallest ranks and distance ratios of one method."""
    from scripts.sweeps.merge_results import both_success_ratio, quantile

    distances = rank_distances(group, method)
    full = distances.iloc[:, -1]
    budget = group["budget"].astype(float)
    row = {"method": method, "trials": len(group),
           "full_rank_flip_rate_1x": float((full <= budget).mean()),
           "full_rank_flip_rate_3x": float(np.isfinite(full).mean()),
           "rank_one_flip_rate_1x": float((distances.iloc[:, 0] <= budget).mean()),
           "rank_one_flip_rate_3x": float(np.isfinite(distances.iloc[:, 0]).mean())}
    for limit in LIMITS:
        row.update(rank_distribution(group[f"{method}_kmin_{limit}"], f"kmin_{limit}"))
    for label in ("10_percent", "25_percent"):
        row.update(rank_distribution(group[f"{method}_k_within_{label}"], f"k_within_{label}"))
    for rank in range(1, distances.shape[1] + 1):
        ratio = both_success_ratio(distances.iloc[:, rank - 1], full)
        row[f"ratio_to_full_k{rank:02d}_median"] = quantile(ratio, 0.5)
        row[f"ratio_to_full_k{rank:02d}_trials"] = len(ratio)
    return row


def summarise_ascent(group: pd.DataFrame) -> dict:
    """The iterative counterfactual: distance, cost of the rank-one constraint, step-size check."""
    from scripts.sweeps.merge_results import both_success_ratio, quantile, quantiles

    budget = group["budget"].astype(float)
    ascent = group["ascent_distance"].astype(float).where(group["ascent_success"].astype(bool)).fillna(np.inf)
    fine = group["ascent_fine_distance"].astype(float).where(group["ascent_fine_success"].astype(bool)).fillna(np.inf)
    gradient = rank_distances(group, "gradient")
    full, first = gradient.iloc[:, -1], gradient.iloc[:, 0]
    to_full = both_success_ratio(ascent, full)
    cost = both_success_ratio(first, ascent)
    fine_ratio = both_success_ratio(fine, ascent)
    succeeded = np.isfinite(ascent)
    return {
        "method": "ascent", "trials": len(group),
        "ascent_flip_rate_1x": float((ascent <= budget).mean()),
        "ascent_flip_rate_3x": float((ascent <= 3 * budget).mean()),
        "ascent_success_rate": float(succeeded.mean()),
        **quantiles(ascent / budget, "ascent_budget_fraction"),
        "ascent_to_full_gradient_trials": len(to_full),
        **quantiles(to_full, "ascent_to_full_gradient"),
        "ascent_closer_than_full_gradient_share": float((to_full < 1).mean()) if len(to_full) else np.nan,
        "rank_one_cost_trials": len(cost),
        **quantiles(cost, "rank_one_cost"),
        "rank_one_cost_p05": quantile(cost, 0.05), "rank_one_cost_p95": quantile(cost, 0.95),
        **quantiles(group.loc[succeeded, "ascent_path_length"].astype(float) / ascent[succeeded],
                    "path_length_to_distance"),
        **quantiles(group.loc[succeeded, "ascent_steps"].astype(float), "ascent_steps"),
        **quantiles(group.loc[succeeded, "counterfactual_effective_rank_entropy"].astype(float),
                    "effective_rank_entropy"),
        **quantiles(group.loc[succeeded, "counterfactual_effective_rank_threshold"].astype(float),
                    "effective_rank_threshold"),
        **quantiles(group.loc[succeeded, "counterfactual_first_share"].astype(float), "counterfactual_first_share"),
        **quantiles(group["gradient_first_share"].astype(float), "gradient_first_share"),
        **quantiles(group.loc[succeeded, "counterfactual_first_axis_gradient_cosine"].astype(float),
                    "first_axis_gradient_cosine"),
        **quantiles(group.loc[succeeded, "counterfactual_gradient_cosine"].astype(float), "gradient_cosine"),
        "orderings_same_first_axis_share": float(group.loc[succeeded, "orderings_same_first_axis"]
                                                 .astype(bool).mean()) if succeeded.any() else np.nan,
        "negative_contributions_median": quantile(group.loc[succeeded, "counterfactual_negative_contributions"], 0.5),
        "fine_step_trials": len(fine_ratio),
        "fine_step_same_success": int((np.isfinite(fine) == succeeded).sum()),
        **quantiles((fine_ratio - 1).abs(), "fine_step_relative_difference"),
        "fine_step_relative_difference_max": float((fine_ratio - 1).abs().max()) if len(fine_ratio) else np.nan,
        **quantiles(group.loc[succeeded, "ascent_fine_first_axis_cosine"].astype(float), "fine_step_first_axis_cosine"),
    }


def summarise_minimal_rank(trials: pd.DataFrame) -> list[dict]:
    """One row per minimum margin and method (the three truncations and the ascent)."""
    rows = []
    for kappa, group in trials.groupby("minimum_margin"):
        for method in METHODS:
            rows.append({"minimum_margin": kappa, **summarise_method(group, method)})
        rows.append({"minimum_margin": kappa, **summarise_ascent(group)})
    return rows


def check_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Independent checks per minimum margin and reported counterfactual."""
    rows = []
    for kappa, group in trials.groupby("minimum_margin"):
        for name in CHECKED:
            exists = group[f"{name}_check_spd"].notna()
            checked = group[exists]
            row = {"minimum_margin": kappa, "counterfactual": name, "trials": len(group),
                   "counterfactuals": int(exists.sum())}
            if exists.any():
                distance_error = checked[f"{name}_check_distance_error"].astype(float)
                margin = checked[f"{name}_check_independent_margin"].astype(float)
                row.update(
                    passed=int(checked[f"{name}_check_passed"].astype(bool).sum()),
                    spd=int(checked[f"{name}_check_spd"].astype(bool).sum()),
                    rank_ok=int(checked[f"{name}_check_rank_ok"].astype(bool).sum()),
                    distance_ok=int((distance_error <= DISTANCE_TOLERANCE).sum()),
                    distance_error_max=float(distance_error.max()),
                    within_budget=int(checked[f"{name}_check_within_budget"].astype(bool).sum()),
                    predicted_target=int(checked[f"{name}_check_predicted_target"].astype(bool).sum()),
                    margin_above_minimum=int((margin > kappa).sum()),
                    independent_margin_median=float(margin.median()),
                    search_margin_median=float(checked[f"{name}_check_search_margin"].astype(float).median()),
                    rebuild_difference_max=float(checked[f"{name}_check_rebuild_difference"].astype(float).max()),
                    change_rank_median=float(checked[f"{name}_check_change_rank"].astype(float).median()),
                )
                if f"{name}_check_float32_margin" in checked.columns:
                    float32_margin = checked[f"{name}_check_float32_margin"].astype(float)
                    row.update(
                        float32_predicted_target=int(checked[f"{name}_check_float32_predicted_target"]
                                                     .astype(bool).sum()),
                        float32_margin_above_minimum=int((float32_margin > kappa).sum()),
                        float32_margin_median=float(float32_margin.median()),
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def paired_agreement(trials: pd.DataFrame, earlier: pd.DataFrame, keys: list, ours: str, theirs: str, *,
                     limit: float, label: str, their_success: str | None = None) -> dict:
    """Compare a distance column of this job (flips within ``limit`` budgets) with a column of an earlier job.

    A distance of this job counts as a success when it is at most ``limit``
    times the budget, so that the comparison uses the budget of the earlier
    search.
    """
    columns = keys + [theirs] + ([their_success] if their_success else [])
    joined = trials.merge(earlier[columns], on=keys, how="left", suffixes=("", "_earlier"),
                          validate="one_to_one", indicator=True)
    paired = joined[joined["_merge"] == "both"]
    mine = paired[ours].astype(float)
    mine = mine.where(mine <= limit * paired["budget"].astype(float))
    other = paired[theirs if theirs != ours else f"{theirs}_earlier"].astype(float)
    if their_success:
        other = other.where(paired[their_success].astype(bool))
    same_success = np.isfinite(mine) == np.isfinite(other)
    both = np.isfinite(mine) & np.isfinite(other)
    difference = (mine[both] - other[both]).abs()
    return {"comparison": label, "trials": len(trials), "paired_trials": len(paired),
            "successes": int(np.isfinite(mine).sum()), "earlier_successes": int(np.isfinite(other).sum()),
            "same_success": int(same_success.sum()), "both_success": int(both.sum()),
            "largest_difference": float(difference.max()) if len(difference) else np.nan,
            "within_tolerance": int((difference <= DISTANCE_TOLERANCE).sum())}


def agreement_table(model: str, trials: pd.DataFrame, earlier: dict) -> pd.DataFrame:
    """Paired comparison of the truncated gradient with the earlier jobs (``earlier`` maps a job to its rows)."""
    count = component_count(trials)
    full = f"gradient_k{count:02d}_distance"
    rows = []
    zero = trials[trials["minimum_margin"] == 0]
    if model == "mdm":
        keys = ["subject", "split_seed", "trial_index"]
        directions = earlier.get("mdm-directions")
        if directions is not None and len(zero):
            for ours, theirs, label in (("gradient_k01_distance", "gradient_rank1_distance", "k=1, job 1 gradient_rank1"),
                                        (full, "gradient_distance", f"k={count}, job 1 gradient")):
                rows.append({"minimum_margin": 0.0, **paired_agreement(
                    zero, directions, keys, ours, theirs, limit=1, label=label,
                    their_success=theirs.replace("_distance", "_success"))})
            rows.append({"minimum_margin": 0.0, **budget_agreement(zero, directions, keys, "job 1 budget")})
        margin_keys = ["subject", "split_seed", "subject_trial_index"]
        for job, multiplier in (("mdm-minimum-margin", 1), ("mdm-minimum-margin-budget", 3)):
            table = earlier.get(job)
            if table is None:
                continue
            for kappa, group in trials.groupby("minimum_margin"):
                selected = table[np.isclose(table["minimum_margin"], kappa)]
                if "budget_multiplier" in selected.columns:
                    selected = selected[selected["budget_multiplier"] == multiplier]
                if selected.empty:
                    continue
                rows.append({"minimum_margin": kappa, **paired_agreement(
                    group, selected, margin_keys, "gradient_k01_distance", "gradient_distance", limit=multiplier,
                    label=f"k=1, {job} gradient axis ({multiplier}x)")})
    else:
        keys = ["subject", "split_seed", "network_seed", "subject_trial_index"]
        rank_two = earlier.get("spdnet-rank-two")
        if rank_two is not None and len(zero):
            for ours, theirs, label in (("gradient_k01_distance", "first_axis_distance", "k=1, job 6 first_axis"),
                                        ("gradient_k02_distance", "rank_two_distance", "k=2, job 6 rank_two"),
                                        (full, "gradient_distance", f"k={count}, job 6 gradient")):
                rows.append({"minimum_margin": 0.0, **paired_agreement(
                    zero, rank_two, keys, ours, theirs, limit=1, label=label,
                    their_success=theirs.replace("_distance", "_success"))})
            rows.append({"minimum_margin": 0.0, **budget_agreement(zero, rank_two, keys, "job 6 budget")})
        directions = earlier.get("spdnet-directions")
        if directions is not None and len(zero):
            for ours, theirs, label in (("gradient_k01_distance", "gradient_rank1_distance", "k=1, job 3 gradient_rank1"),
                                        (full, "gradient_distance", f"k={count}, job 3 gradient")):
                rows.append({"minimum_margin": 0.0, **paired_agreement(
                    zero, directions, keys, ours, theirs, limit=1, label=label,
                    their_success=theirs.replace("_distance", "_success"))})
    return pd.DataFrame(rows)


def budget_agreement(trials: pd.DataFrame, earlier: pd.DataFrame, keys: list, label: str) -> dict:
    """Largest difference between the budget of this job and the budget of an earlier job, same trials."""
    joined = trials[keys + ["budget"]].merge(earlier[keys + ["budget"]], on=keys, suffixes=("", "_earlier"))
    difference = (joined["budget"] - joined["budget_earlier"]).abs()
    return {"comparison": label, "trials": len(trials), "paired_trials": len(joined),
            "largest_difference": float(difference.max()) if len(difference) else np.nan,
            "within_tolerance": int((difference <= DISTANCE_TOLERANCE).sum())}


# Subject-level comparisons: (label, statistic of a subject for method a, the same for method b).
def _share_rank_one(group, method):
    return float((group[f"{method}_kmin_1x"] == 1).mean())


def _mean_rank_within_ten(group, method):
    return float(group[f"{method}_k_within_10_percent"].astype(float).mean())


def _median_log_cost(group, _method):
    from scripts.sweeps.merge_results import both_success_ratio

    gradient = rank_distances(group, "gradient")
    ascent = group["ascent_distance"].astype(float).where(group["ascent_success"].astype(bool)).fillna(np.inf)
    return float(np.median(np.log(both_success_ratio(gradient.iloc[:, 0], ascent))))


COMPARISONS = (
    ("share of k_min (1x) = 1", _share_rank_one, "gradient", "magnitude"),
    ("share of k_min (1x) = 1", _share_rank_one, "magnitude", "contribution"),
    ("mean smallest k within 10 % of k = n", _mean_rank_within_ten, "gradient", "magnitude"),
    ("mean smallest k within 10 % of k = n", _mean_rank_within_ten, "magnitude", "contribution"),
)


def subject_comparisons(trials: pd.DataFrame) -> pd.DataFrame:
    """Per minimum margin: the 9 subject differences of each comparison, with a bootstrap interval of their mean.

    The statistic of a subject uses all its trials (all splits and network
    seeds pooled). The trials of the network seeds of one split are the same
    test trials, so the subject is the unit of the interval.
    """
    from scripts.sweeps.subject_comparison import bootstrap_interval

    rows = []
    for kappa, group in trials.groupby("minimum_margin"):
        for label, statistic, method_a, method_b in COMPARISONS:
            values_a = group.groupby("subject").apply(lambda part: statistic(part, method_a))
            values_b = group.groupby("subject").apply(lambda part: statistic(part, method_b))
            difference = (values_a - values_b).dropna()
            low, high = bootstrap_interval(difference) if len(difference) > 1 else (np.nan, np.nan)
            rows.append({
                "minimum_margin": kappa, "statistic": label, "a": method_a, "b": method_b,
                "mean_a": float(values_a.mean()), "mean_b": float(values_b.mean()),
                "mean_difference": float(difference.mean()), "interval_low": low, "interval_high": high,
                "subjects_a_larger": int((difference > 0).sum()), "subjects_a_smaller": int((difference < 0).sum()),
                "subjects": len(difference),
                "differences": " ".join(f"{subject}:{value:.4f}" for subject, value in difference.items()),
            })
        cost = group.groupby("subject").apply(lambda part: _median_log_cost(part, None))
        low, high = bootstrap_interval(cost) if len(cost) > 1 else (np.nan, np.nan)
        rows.append({
            "minimum_margin": kappa, "statistic": "median log(rank-one gradient distance / ascent distance)",
            "a": "gradient_k01", "b": "ascent", "mean_a": np.nan, "mean_b": np.nan,
            "mean_difference": float(cost.mean()), "interval_low": low, "interval_high": high,
            "subjects_a_larger": int((cost > 0).sum()), "subjects_a_smaller": int((cost < 0).sum()),
            "subjects": len(cost), "differences": " ".join(f"{subject}:{value:.4f}" for subject, value in cost.items()),
        })
    return pd.DataFrame(rows)


def merge_minimal_rank(model: str, trials: pd.DataFrame, earlier: dict) -> dict[str, pd.DataFrame]:
    """All the tables of one model. ``earlier`` maps the earlier jobs to their rows (or None)."""
    from scripts.sweeps.merge_results import require_ok_status, with_scopes

    job = f"{model}-minimal-rank"
    require_ok_status(trials, job)
    trials = trials.sort_values(TASK_KEYS[model] + ["trial_index"], kind="stable").reset_index(drop=True)
    agreement = agreement_table(model, trials, {name: table for name, table in earlier.items() if table is not None})
    if len(agreement):
        print(f"{job}: agreement with the earlier jobs:")
        print(agreement[["minimum_margin", "comparison", "paired_trials", "same_success",
                         "largest_difference"]].to_string(index=False))
    prefix = f"{model}_minimal_rank"
    return {
        f"{prefix}_trials.csv.gz": trials,
        f"{prefix}_summary.csv": with_scopes(trials, summarise_minimal_rank),
        f"{prefix}_checks.csv": check_table(trials),
        f"{prefix}_agreement.csv": agreement,
        f"{prefix}_comparisons.csv": subject_comparisons(trials),
    }
