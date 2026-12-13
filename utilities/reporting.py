"""Summary tables of the counterfactual notebooks, built with pandas."""

import numpy as np
import pandas as pd


def quantile(values, fraction: float) -> float:
    """Linear-interpolation quantile that accepts ``inf`` values.

    `np.quantile` and `pandas.Series.quantile` return NaN when they interpolate
    next to an infinite value (they multiply ``inf`` by a zero weight). Here an
    exact position returns its value, and an interpolation toward ``inf``
    returns ``inf``. The function returns NaN when `values` is empty or holds a NaN.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    if ordered.size == 0 or np.isnan(ordered).any():
        return np.nan
    position = fraction * (ordered.size - 1)
    lower, upper = int(np.floor(position)), int(np.ceil(position))
    if lower == upper or ordered[lower] == ordered[upper]:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] + weight * (ordered[upper] - ordered[lower]))


def quantile_table(columns: dict, decimals: int | None = None) -> pd.DataFrame:
    """Median, quartiles, minimum and maximum of several series.

    `columns` maps a name to a `pandas.Series`. The result has one row per
    name. Missing values are ignored. An infinite value (a failed search)
    counts as the largest value. With `decimals=None`, the values keep their
    full precision: format them with `DataFrame.style.format`.
    """
    rows = {}
    for name, series in columns.items():
        kept = series.dropna()
        rows[name] = {
            "médiane": quantile(kept, 0.5),
            "Q1": quantile(kept, 0.25),
            "Q3": quantile(kept, 0.75),
            "min": kept.min(),
            "max": kept.max(),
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
