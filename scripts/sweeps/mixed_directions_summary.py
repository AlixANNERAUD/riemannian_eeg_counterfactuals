"""Subject tables, comparisons and verdicts of batch 16 (results/sweeps/README.md, section 26).

The merge writes the tables ``*_mixed_directions_{trials,real,maps,splits}``.
Then this module reads them and writes three tables::

    python -m scripts.sweeps.mixed_directions_summary --results-directory results/sweeps

- ``mixed_directions_subjects.csv``: one value per subject and measure;
- ``mixed_directions_comparisons.csv``: mean over the subjects, 95 % Student
  interval, p-values and verdict (``descriptive`` without criterion);
- ``mixed_directions_verdicts.csv``: the rows with a criterion only.

The column ``check`` separates the values of one direction (``value``), the
paired difference mixed minus gradient at the same rank and stop
(``mixed_minus_gradient``) and the paired difference 20 sensorimotor
electrodes minus all the electrodes (``montage``). The unit is the subject.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.explanation_check_rows import CONTROL
from scripts.sweeps.explanation_checks_summary import (INSIDE_PERCENTILE, MODELS, ROW_KIND_FILES, Results,
                                                       labels_of, table_name)

DATASETS = ("BNCI2014_001", "Lee2019_MI", "Cho2017", "Lee2019_MI-sensorimotor20", "Cho2017-sensorimotor20")
MONTAGE = "-sensorimotor20"
DEVELOPMENT = "BNCI2014_001"
RANKS = ("rank1", "rank3")
STOPS = ("boundary", "typical")
CRITERION_DIRECTIONS = tuple(f"{start}_{rank}" for start in ("gradient", "mixed") for rank in RANKS)
# Measures with a mean over the trials of a subject, and the interval rule of `Results` for each one.
MEAN_MEASURES = {"inside_share": "inside", "held_out_inside_share": "inside",
                 "target_neighbour_difference": "like_target", "contrast_agrees": "", "map_correlation": "",
                 "gradient_cosine": ""}
MEDIAN_MEASURES = ("held_out_d5_percentile", "distance")
# Measures of the paired comparison mixed minus gradient that have a criterion.
CRITERION_DIFFERENCES = ("inside_share", "held_out_inside_share", "contrast_agrees")


def trial_measures(trials: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Add the measures of each trial, and one row per original trial (direction ``original``)."""
    task = [key for key in ("subject", "split_seed", "network_seed") if key in trials]
    real_share = real.groupby([*task, "target_class"])["target_neighbour_share"].mean().rename("real_share")
    first = trials[(trials["direction"] == CONTROL) & (trials["stop"] == "boundary")]
    columns = ("d5_percentile", "held_out_d5_percentile", "target_neighbour_share")
    values = {column: first[f"original_{column}"] for column in columns}
    absent = {name: np.nan for name in ("contrast_agrees", "map_correlation", "gradient_cosine", "distance")}
    original = first.assign(direction="original", stop="", success=True, **values, **absent)
    table = pd.concat([trials, original], ignore_index=True)
    table = table.join(real_share, on=[*task, "target_class"])
    table["success"] = table["success"].astype(bool)
    for column, percentile in (("inside_share", "d5_percentile"),
                               ("held_out_inside_share", "held_out_d5_percentile")):
        inside = (table[percentile] <= INSIDE_PERCENTILE).astype(float)
        table[column] = inside.where(table["success"])
    table["target_neighbour_difference"] = table["target_neighbour_share"] - table["real_share"]
    table["trial"] = list(zip(*(table[key] for key in (*task, "trial_index"))))
    return table


def direction_values(results: Results, dataset: str, model: str, table: pd.DataFrame) -> None:
    """Every measure of every direction and stop, on the trials with a successful search."""
    for (direction, stop), group in table.groupby(["direction", "stop"], sort=False):
        failure = 1 - group["success"].groupby(group["subject"]).mean()
        found = group[group["success"]]
        for measure in (*MEAN_MEASURES, *MEDIAN_MEASURES):
            by_subject = found[measure].astype(float).groupby(found["subject"])
            values = by_subject.median() if measure in MEDIAN_MEASURES else by_subject.mean()
            values = values.reindex(failure.index)
            if values.isna().all():
                continue
            labels = labels_of(dataset, model, "value", measure, direction, stop)
            rule = MEAN_MEASURES.get(measure, "") if direction in CRITERION_DIRECTIONS else ""
            results.add_subjects(labels, values, failure)
            results.add(labels, values, rule=rule, failure_rate=failure)


def mixed_minus_gradient(results: Results, dataset: str, model: str, table: pd.DataFrame) -> None:
    """Mixed minus gradient at the same rank and stop, on the trials where both searches succeed."""
    for rank in RANKS:
        for stop in STOPS:
            at_stop = table[table["stop"] == stop].set_index("trial")
            mixed = at_stop[at_stop["direction"] == f"mixed_{rank}"]
            gradient = at_stop[at_stop["direction"] == f"gradient_{rank}"].loc[mixed.index]
            subjects = mixed["subject"]
            success = {name: part["success"].astype(float).groupby(subjects).mean()
                       for name, part in (("mixed", mixed), ("gradient", gradient))}
            both = mixed["success"] & gradient["success"]
            for measure in MEAN_MEASURES:
                first = mixed.loc[both, measure].astype(float).groupby(subjects[both]).mean()
                second = gradient.loc[both, measure].astype(float).groupby(subjects[both]).mean()
                primary = measure in CRITERION_DIFFERENCES
                results.add(labels_of(dataset, model, "mixed_minus_gradient", measure, rank, stop),
                            first.reindex(success["mixed"].index), second,
                            rule="difference" if primary else "", family=measure if primary else "",
                            failure_rate=1 - success["mixed"], reference_failure_rate=1 - success["gradient"])
            results.add(labels_of(dataset, model, "mixed_minus_gradient", "success", rank, stop),
                        success["mixed"], success["gradient"])
            ratio = mixed.loc[both, "distance"] / gradient.loc[both, "distance"]
            medians = ratio.groupby(subjects[both]).median().reindex(success["mixed"].index)
            results.add(labels_of(dataset, model, "mixed_to_gradient", "distance_ratio", rank, stop), medians)


def montage(results: Results, tables: dict) -> None:
    """20 sensorimotor electrodes minus all the electrodes, on the subjects of both datasets."""
    subjects = pd.DataFrame(results.subject_rows)
    keys = ["model", "direction", "stop"]
    compared = (subjects["measure"] == "inside_share") & subjects["direction"].isin(CRITERION_DIRECTIONS)
    values = subjects[compared]
    for dataset in tables:
        if not dataset.endswith(MONTAGE):
            continue
        whole = dataset.removesuffix(MONTAGE)
        for (model, direction, stop), few in values[values["dataset"] == dataset].groupby(keys, sort=False):
            same = (values["dataset"] == whole) & (values["model"] == model)
            every = values[same & (values["direction"] == direction) & (values["stop"] == stop)]
            if every.empty:
                continue
            first = few.set_index("subject")["value"]
            second = every.set_index("subject")["value"]
            common = first.index.intersection(second.index)
            results.add(labels_of(dataset, model, "montage", "inside_share", direction, stop), first[common],
                        second[common], rule="difference", family="montage")


def role(dataset: str) -> str:
    """Role of a dataset in the protocol: only the confirmation datasets decide."""
    if dataset.endswith(MONTAGE):
        return "montage"
    return "development" if dataset == DEVELOPMENT else "confirmation"


def summarise(tables: dict) -> dict[str, pd.DataFrame]:
    """The three summary tables. ``tables`` maps a dataset to {model: (trials, real)}."""
    results = Results()
    for dataset, models in tables.items():
        for model, (trials, real) in models.items():
            table = trial_measures(trials, real)
            direction_values(results, dataset, model, table)
            mixed_minus_gradient(results, dataset, model, table)
    if not results.comparison_rows:
        return {}
    montage(results, tables)
    written = results.tables("mixed_directions")
    return {name: table if "subject" in table else table.assign(role=table["dataset"].map(role))
            for name, table in written.items()}


def read_tables(results_directory) -> dict:
    """The merged trial tables of batch 16 that exist in ``results_directory``."""
    tables = {}
    for dataset in DATASETS:
        for model in MODELS:
            parts = [f"mixed_directions_{ROW_KIND_FILES[kind]}" for kind in ("counterfactual", "real")]
            paths = [Path(results_directory, table_name(dataset, model, part)) for part in parts]
            if all(path.exists() for path in paths):
                tables.setdefault(dataset, {})[model] = tuple(pd.read_csv(path, low_memory=False)
                                                              for path in paths)
    return tables


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    tables = summarise(read_tables(options.results_directory))
    if not tables:
        print("no merged table of batch 16")
        return
    for name, table in tables.items():
        path = Path(options.results_directory, name)
        table.to_csv(path, index=False, float_format="%.8g")
        row_count = len(table)
        print(f"written {path} ({row_count} rows)")


if __name__ == "__main__":
    main()
