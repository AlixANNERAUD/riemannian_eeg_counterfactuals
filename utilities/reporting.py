"""Summary tables of the counterfactual notebooks, built with pandas."""

import numpy as np
import pandas as pd

from utilities.classification.metrics import classification_metrics
from utilities.rank_two import normalised_profiles, top_electrodes


def quantile_table(columns: dict, decimals: int | None = None) -> pd.DataFrame:
    """Median, quartiles, minimum and maximum of several series.

    `columns` maps a name to a `pandas.Series`. The result has one row per
    name. Missing values are ignored. An infinite value (a failed search)
    counts as the largest value. With `decimals=None`, the values keep their
    full precision: format them with `DataFrame.style.format`.
    """
    rows = {}
    for name, series in columns.items():
        rows[name] = {
            "médiane": series.median(),
            "Q1": series.quantile(0.25),
            "Q3": series.quantile(0.75),
            "min": series.min(),
            "max": series.max(),
        }
    table = pd.DataFrame(rows).T
    if decimals is None:
        return table
    return table.round(decimals)


def direction_summary(
    table: pd.DataFrame,
    names,
    *,
    denominator: str,
    ratio_label: str,
    class_column: str | None = None,
) -> pd.DataFrame:
    """Success rate and median relative distance of each direction.

    `table` has one row per trial and the columns `<name>_success` and
    `<name>_distance`. The direction `random` uses `random_success_fraction`
    and `random_median_distance`. The relative distance is the distance divided
    by the column `denominator`. A failed search has an infinite distance: no
    trial is removed. With `class_column`, the success rate is also given for
    each value of this column.
    """
    rows = []
    for name in names:
        if name == "random":
            success = table["random_success_fraction"]
            distance = table["random_median_distance"]
        else:
            success = table[f"{name}_success"].astype(float)
            distance = table[f"{name}_distance"]
        ratio = (distance / table[denominator]).fillna(np.inf)
        row = {"direction": name}
        if class_column is not None:
            for label, group in table.groupby(class_column):
                rate = 100 * success[group.index].mean()
                row[f"bascule depuis {label} (%)"] = round(rate, 1)
        row["bascule (%)"] = round(100 * success.mean(), 1)
        row[ratio_label] = round(ratio.median(), 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("direction")


def axis_profiles(C, axes: dict) -> dict:
    """Pattern profile and filter profile of each axis.

    `axes` maps a name to `(eigenvalue, axis)`. The result maps the same name
    to `(eigenvalue, pattern_profile, filter_profile)`. A profile has one
    non-negative weight per electrode and its sum is 1.
    """
    profiles = {}
    for name, (eigenvalue, axis) in axes.items():
        pattern_profile, filter_profile = normalised_profiles(C, axis)
        profiles[name] = (eigenvalue, pattern_profile, filter_profile)
    return profiles


def reading_table(profiles: dict, channel_names, count: int = 4) -> pd.DataFrame:
    """Heaviest electrodes of the pattern and of the filter of each axis.

    `profiles` is the result of `axis_profiles`. The column `puissance` tells
    whether the power of the virtual signal rises or falls (sign of the
    eigenvalue of the axis).
    """
    rows = []
    for name, (eigenvalue, pattern_profile, filter_profile) in profiles.items():
        power = "augmente" if eigenvalue > 0 else "diminue"
        for kind, profile in (("motif", pattern_profile), ("filtre", filter_profile)):
            names, share = top_electrodes(profile, channel_names, count)
            rows.append({
                "axe": name,
                "puissance": power,
                "vecteur": kind,
                "électrodes principales": ", ".join(names),
                "poids (%)": round(100 * share),
            })
    return pd.DataFrame(rows).set_index(["axe", "vecteur"])


def accuracy_summary(y_true, y_pred) -> str:
    """Return the accuracy and the balanced accuracy of a prediction as a short text, for example `accuracy 89.7%, balanced accuracy 89.7%`."""
    scores = classification_metrics(y_true, y_pred)
    accuracy = scores["accuracy"]
    balanced_accuracy = scores["balanced_accuracy"]
    return f"accuracy {accuracy:.1%}, balanced accuracy {balanced_accuracy:.1%}"


def percent_text(scores) -> str:
    """Format accuracy scores (fractions) as percentages.

    One score gives `89.7 %`. Several scores give `mean ± standard deviation %`.
    The standard deviation divides by the number of scores, as `numpy.std`.
    """
    values = np.asarray(scores, dtype=float)
    mean = 100 * values.mean()
    if len(values) == 1:
        return f"{mean:.1f} %"
    deviation = 100 * values.std()
    return f"{mean:.1f} ± {deviation:.1f} %"


def scores_by_group(y_true, predictions: dict, groups, positive_label: str) -> pd.DataFrame:
    """Balanced accuracy and share of `positive_label` answers of each model, for each group of trials.

    `predictions` maps a model name to its predicted labels. A group is for
    example a subject. The result has one row per group and model, with the
    columns `balanced accuracy (%)` and `réponses « droite » (%)`.
    """
    rows = []
    for group in np.unique(groups):
        mask = groups == group
        for model_name, predicted in predictions.items():
            group_scores = classification_metrics(y_true[mask], predicted[mask])
            balanced = 100 * group_scores["balanced_accuracy"]
            share = 100 * np.mean(predicted[mask] == positive_label)
            rows.append(
                {
                    "sujet": group,
                    "modèle": model_name,
                    "balanced accuracy (%)": balanced,
                    "réponses « droite » (%)": share,
                }
            )
    return pd.DataFrame(rows).set_index(["sujet", "modèle"])


def class_counts_text(labels) -> str:
    """Count the trials of each class, for example `25 depuis left_hand, 27 depuis right_hand`."""
    parts = []
    for label in sorted(set(labels)):
        count = int(np.sum(np.asarray(labels) == label))
        parts.append(f"{count} depuis {label}")
    return ", ".join(parts)


def electrode_share_text(profile, channel_names, count: int = 4) -> str:
    """Name the `count` heaviest electrodes of a profile with their share, for example `C1 51%, FC2 9%`."""
    order = np.argsort(profile)[::-1][:count]
    parts = []
    for position in order:
        name = channel_names[position]
        share = profile[position]
        parts.append(f"{name} {share:.0%}")
    return ", ".join(parts)
