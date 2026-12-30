"""Subject tables, comparisons and verdicts of batch 17 (results/sweeps/README.md, section 27).

The merge writes the tables ``*_explanation_checks_{trials,real,maps,splits}``
of the three class pairs of BNCI2014_001, and
`scripts.sweeps.class_power_differences` writes the differences of the trials.
Then this module reads them and writes three tables::

    python -m scripts.sweeps.class_pairs_summary --results-directory results/sweeps

- ``class_pairs_subjects.csv``: one value per subject and measure;
- ``class_pairs_comparisons.csv``: mean over the subjects, 95 % Student
  interval, p-values and verdict (``descriptive`` without criterion);
- ``class_pairs_verdicts.csv``: the rows with a criterion only.

The column ``check`` is ``place`` (energy of the maps), ``contrast`` (sign of
the power change), ``data`` (the trials without a model) or ``accuracy``. The
rows that use several pairs have the dataset ``BNCI2014_001-class-pairs``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.sweeps.class_power_differences import PAIR_DATASETS, TABLE
from scripts.sweeps.explanation_check_rows import (CONTROL, LEFT_GROUP, MIDLINE_GROUP, PAIR_CONTRASTS,
                                                   RIGHT_GROUP)
from scripts.sweeps.explanation_checks_summary import (COMPONENTS, CONTRAST_MEASURES, CRITERION_CONTRASTS,
                                                       MAPS, MODELS, PARTS, PRIMARY_DIRECTIONS, Results,
                                                       labels_of, subject_maps, table_name)

HANDS, RIGHT_FEET, LEFT_FEET = PAIR_DATASETS
FEET_PAIRS = (RIGHT_FEET, LEFT_FEET)
ALL_PAIRS = "BNCI2014_001-class-pairs"
STOPS = ("boundary", "typical")
# Column suffix -> electrodes of the left side, the right side and the midline.
AREAS = {"": (LEFT_GROUP, RIGHT_GROUP, MIDLINE_GROUP), "_single": (("C3",), ("C4",), ("Cz",))}


def area_energy(energies: pd.DataFrame, electrodes) -> pd.Series:
    """Sum of the energy over the electrodes, one value per subject."""
    return energies[list(electrodes)].sum(axis=1, min_count=len(electrodes))


def place(results: Results, model: str, energies: dict, component: str, map_name: str, primary: bool) -> None:
    """Does the energy follow the hand, and does it go to the midline with the feet?

    ``energies`` maps each pair to a table with one row per subject and one
    column per electrode.
    """
    for suffix, (left, right, midline) in AREAS.items():
        side = {pair: area_energy(table, left) - area_energy(table, right)
                for pair, table in energies.items()}
        middle = {pair: area_energy(table, midline) for pair, table in energies.items()}
        for pair in PAIR_DATASETS:
            for measure, values in ((f"left_minus_right{suffix}", side), (f"midline{suffix}", middle)):
                labels = labels_of(pair, model, "place", f"{measure}_{component}", map_name)
                results.add_subjects(labels, values[pair])
                results.add(labels, values[pair])
        with_criterion = primary and not suffix
        options = {"rule": "difference", "family": "place"} if with_criterion else {}
        feet_middle = (middle[RIGHT_FEET] + middle[LEFT_FEET]) / 2
        results.add(labels_of(ALL_PAIRS, model, "place", f"follows_the_hand{suffix}_{component}", map_name),
                    side[RIGHT_FEET], side[LEFT_FEET], **options)
        results.add(labels_of(ALL_PAIRS, model, "place", f"midline_gain{suffix}_{component}", map_name),
                    feet_middle, middle[HANDS], **options)


def model_place(results: Results, model: str, maps: dict) -> None:
    """The energy of each component minus the energy of the random axis, for the three pairs."""
    by_pair = {pair: subject_maps(table) for pair, table in maps.items()}
    for component in COMPONENTS:
        for map_name in MAPS:
            energies = {}
            for pair, table in by_pair.items():
                random = table.xs(("random", map_name), level=(1, 2))
                excess = table.xs((component, map_name), level=(1, 2)) - random
                energies[pair] = excess.rename(columns=lambda name: name.removeprefix("energy_"))
            place(results, model, energies, component, map_name, primary=component == "weighted")


def data_place(results: Results, differences: pd.DataFrame) -> None:
    """The same measures for the squared power difference of the trials, and its contrasts in dB."""
    energies = {}
    for pair, table in differences.groupby("dataset", sort=False):
        values = table.pivot(index="subject", columns="electrode", values="difference_db")
        squares = values ** 2
        energies[pair] = squares.divide(squares.sum(axis=1), axis=0)
        classes = tuple(table[["first_class", "second_class"]].iloc[0])
        for prefix, (first, second) in PAIR_CONTRASTS[classes].items():
            for name, electrodes in (("first", first), ("second", second)):
                mean = values[list(electrodes)].mean(axis=1)
                labels = labels_of(pair, "trials", "data", f"{prefix}{name}_electrodes_db")
                results.add_subjects(labels, mean)
                results.add(labels, mean)
            contrast = values[list(first)].mean(axis=1) - values[list(second)].mean(axis=1)
            labels = labels_of(pair, "trials", "data", f"{prefix}contrast_db")
            results.add_subjects(labels, contrast)
            results.add(labels, contrast)
    place(results, "trials", energies, "squared_difference", "power", primary=False)


def direction_and_control(trials: pd.DataFrame, direction: str, stop: str) -> pd.DataFrame:
    """Rows of the trials where the direction and the control of the same stop both succeed."""
    keys = [key for key in ("subject", "split_seed", "network_seed", "trial_index") if key in trials]
    at_stop = trials[(trials["stop"] == stop) & trials["success"].astype(bool)]
    first, control = (at_stop[at_stop["direction"] == name] for name in (direction, CONTROL))
    return first.merge(control, on=keys, suffixes=("", "_control"))


def contrast(results: Results, model: str, trials: dict) -> None:
    """Direction minus control for each pair with the feet, and for the mean of the two pairs."""
    for direction in PRIMARY_DIRECTIONS:
        for stop in STOPS:
            pairs = {pair: direction_and_control(table, direction, stop) for pair, table in trials.items()}
            for measure in CONTRAST_MEASURES:
                values, controls = {}, {}
                for pair, both in pairs.items():
                    subjects = both["subject"]
                    values[pair] = both[measure].astype(float).groupby(subjects).mean()
                    controls[pair] = both[f"{measure}_control"].astype(float).groupby(subjects).mean()
                    labels = labels_of(pair, model, "contrast", measure, direction, stop)
                    results.add_subjects(labels, values[pair])
                    results.add(labels, values[pair], controls[pair])
                mean = sum(values[pair] for pair in FEET_PAIRS) / 2
                control_mean = sum(controls[pair] for pair in FEET_PAIRS) / 2
                primary = measure in CRITERION_CONTRASTS
                labels = labels_of(ALL_PAIRS, model, "contrast", measure, direction, stop)
                results.add_subjects(labels, mean)
                results.add(labels, mean, control_mean, rule="control" if primary else "",
                            family=measure if primary else "")


def summarise(tables: dict) -> dict[str, pd.DataFrame]:
    """The three summary tables from the merged tables (by file name). Every table is necessary."""
    results = Results()
    for model in MODELS:
        maps = {pair: tables[table_name(pair, model, PARTS["map"])] for pair in PAIR_DATASETS}
        model_place(results, model, maps)
        trials = {pair: tables[table_name(pair, model, PARTS["counterfactual"])] for pair in FEET_PAIRS}
        contrast(results, model, trials)
        for pair in PAIR_DATASETS:
            splits = tables[table_name(pair, model, PARTS["split"])]
            accuracy = splits.groupby("subject")["test_accuracy"].mean()
            labels = labels_of(pair, model, "accuracy", "test_accuracy")
            results.add_subjects(labels, accuracy)
            results.add(labels, accuracy)
    data_place(results, tables[TABLE])
    return results.tables("class_pairs")


def read_tables(results_directory) -> dict[str, pd.DataFrame]:
    """The merged tables that `summarise` needs."""
    names = [TABLE]
    for model in MODELS:
        names += [table_name(pair, model, PARTS[kind]) for pair in PAIR_DATASETS for kind in ("map", "split")]
        names += [table_name(pair, model, PARTS["counterfactual"]) for pair in FEET_PAIRS]
    return {name: pd.read_csv(Path(results_directory, name), low_memory=False) for name in names}


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    for name, table in summarise(read_tables(options.results_directory)).items():
        path = Path(options.results_directory, name)
        table.to_csv(path, index=False, float_format="%.8g")
        row_count = len(table)
        print(f"written {path} ({row_count} rows)")


if __name__ == "__main__":
    main()
