"""Statistics and table helpers of the summaries of the sweeps.

This module imports no other module of `scripts.sweeps`, so that every
summary module can import it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from utilities.reporting import quantile

# Format of the numbers in the written tables.
FLOAT_FORMAT = "%.8g"
AT_LEAST_TOLERANCE = 1e-9
# Level of the confidence intervals.
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0


def failure_aware_ratio(distance: pd.Series, denominator: pd.Series) -> pd.Series:
    """``distance / denominator``, with ``inf`` wherever the distance is ``inf`` (a failure)."""
    ratio = distance / denominator
    ratio[np.isinf(distance)] = np.inf
    return ratio


def require_ok_status(trials: pd.DataFrame, job: str) -> None:
    """Stop the merge if a task wrote rows with a numerical error (``status`` other than ``ok``)."""
    errors = int((~trials["status"].eq("ok")).sum())
    if errors:
        raise ValueError(f"{job}: {errors} trials with numerical errors; inspect them before merging")


def both_success_ratio(distance: pd.Series, reference: pd.Series) -> pd.Series:
    """``distance / reference`` on the trials where both distances are finite (failures removed)."""
    distance = distance.astype(float)
    reference = reference.astype(float)
    both = np.isfinite(distance) & np.isfinite(reference)
    return distance[both] / reference[both]


def quantiles(values: pd.Series, prefix: str) -> dict:
    """Median and quartiles of a series that may contain ``inf``."""
    return {
        f"{prefix}_median": quantile(values, 0.5),
        f"{prefix}_q1": quantile(values, 0.25),
        f"{prefix}_q3": quantile(values, 0.75),
    }


def with_scopes(table: pd.DataFrame, summarise, by: str = "subject") -> pd.DataFrame:
    """Apply ``summarise`` to all rows (scope ``all``) and to each subject."""
    rows = []
    for scope, group in [("all", table), *table.groupby(by)]:
        for row in summarise(group):
            rows.append({"scope": str(scope), **row})
    return pd.DataFrame(rows)


def summarise_cross_validation(folds: pd.DataFrame) -> pd.DataFrame:
    """One row per subject: MDM and SPDNet accuracy (mean of the 3 folds), over the network seeds."""
    by_seed = folds.groupby(["subject", "network_seed"])[["spdnet_accuracy", "mdm_accuracy"]].mean()
    rows = []
    for subject, group in by_seed.groupby(level="subject"):
        spdnet = group["spdnet_accuracy"]
        mdm_values = group["mdm_accuracy"].unique()
        if len(mdm_values) != 1:
            raise ValueError(f"subject {subject}: the MDM accuracy differs between network seeds")
        mdm = float(mdm_values[0])
        row = {
            "subject": subject,
            "seeds": len(spdnet),
            "mdm_accuracy": mdm,
            "spdnet_accuracy_mean": spdnet.mean(),
            "spdnet_accuracy_std": spdnet.std(),
            "spdnet_accuracy_min": spdnet.min(),
            "spdnet_accuracy_max": spdnet.max(),
            "difference_mean": spdnet.mean() - mdm,
            "seeds_spdnet_at_least_mdm": int((spdnet >= mdm - AT_LEAST_TOLERANCE).sum()),
        }
        for (_, seed), value in spdnet.items():
            row[f"spdnet_accuracy_seed_{seed}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(first: pd.Series, second: pd.Series) -> dict:
    """Paired difference of two series indexed by subject: mean, standard error, t statistic, interval."""
    difference = (first - second.reindex(first.index)).dropna()
    count = len(difference)
    mean = float(difference.mean())
    standard_error = float(difference.std() / np.sqrt(count))
    quantile = float(stats.t.ppf(0.5 + CONFIDENCE / 2, count - 1))
    return {
        "subjects": count,
        "difference": mean,
        "standard_error": standard_error,
        "t_statistic": mean / standard_error if standard_error > 0 else np.nan,
        "lower_95": mean - quantile * standard_error,
        "upper_95": mean + quantile * standard_error,
        "subjects_above": int((difference > 0).sum()),
        "subjects_below": int((difference < 0).sum()),
    }


def holm_adjust(p_values) -> np.ndarray:
    """P-values with the Holm step-down correction. A NaN stays NaN and does not count."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    finite = np.flatnonzero(~np.isnan(values))
    order = finite[np.argsort(values[finite], kind="stable")]
    running = 0.0
    for rank, position in enumerate(order):
        running = max(running, (len(order) - rank) * values[position])
        adjusted[position] = min(1.0, running)
    return adjusted


def paired_test(first: pd.Series, second: pd.Series) -> dict:
    """Paired difference of two series indexed by subject, with the two-sided p-value of the t test."""
    result = paired_difference(first, second)
    statistic = result["t_statistic"]
    if np.isnan(statistic):
        result["p_value"] = np.nan
    else:
        result["p_value"] = float(2 * stats.t.sf(abs(statistic), result["subjects"] - 1))
    return result


def add_holm(table: pd.DataFrame, group_columns, column: str = "p_value") -> pd.DataFrame:
    """Add ``<column>_holm``, the Holm correction of ``column`` inside each group of ``group_columns``."""
    table = table.copy()
    corrected = f"{column}_holm"
    table[corrected] = np.nan
    for _, group in table.groupby(group_columns, sort=False):
        table.loc[group.index, corrected] = holm_adjust(group[column].to_numpy())
    return table


def mean_interval(values: pd.Series) -> dict:
    """Mean over the subjects, standard error and 95 % Student interval."""
    count = len(values)
    mean = float(values.mean())
    standard_error = float(values.std() / np.sqrt(count))
    factor = float(stats.t.ppf(0.5 + CONFIDENCE / 2, count - 1))
    margin = factor * standard_error
    return {"subjects": count, "subject_mean": mean, "standard_error": standard_error,
            "lower_95": mean - margin, "upper_95": mean + margin}


def bootstrap_interval(differences, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean of ``differences``, resampled with replacement."""
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def spearman(first, second) -> float:
    """Spearman rank correlation of two electrode maps."""
    return float(stats.spearmanr(first, second).statistic)
