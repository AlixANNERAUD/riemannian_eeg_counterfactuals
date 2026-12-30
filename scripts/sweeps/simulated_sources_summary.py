"""Merged tables, subject values, comparisons and verdicts of batch 18 (results/sweeps/README.md, section 28).

The merge calls `merge_simulated_sources`, which writes six tables:

- ``simulated_sources_counterfactuals.csv.gz``, ``simulated_sources_maps.csv.gz``
  and ``simulated_sources_splits.csv``: the rows of
  `scripts.sweeps.simulated_source_checks`, one table per ``row_kind``;
- ``simulated_sources_subjects.csv``: one value per subject, contrast, site and
  measure (mean over the 10 draws). The site ``all`` is the mean of the sites;
- ``simulated_sources_comparisons.csv``: mean over the subjects, 95 %
  Student interval, p-values and verdict (``descriptive`` without criterion);
- ``simulated_sources_verdicts.csv``: the rows with a criterion only.
"""

from __future__ import annotations

import pandas as pd

from scripts.sweeps.explanation_check_rows import CONTROL, DIRECTIONS, STOP_BUDGETS
from scripts.sweeps.explanation_checks_summary import MAPS, Results, labels_of
from scripts.sweeps.simulated_source_checks import MODELS, RANDOM
from scripts.sweeps.simulated_sources import DATASET, SITES

JOB = "simulated-sources"
PRIMARY_CONTRAST = 3.0
NO_CONTRAST = 0.0
PRIMARY_COMPONENT = "1"
PRIMARY_DIRECTION = "gradient_rank1"
PRIMARY_STOP = "boundary"
ALL_SITES = "all"
MAP_MEASURES = ("identified", "similarity", "sign_agrees", "component_share")
COUNTERFACTUAL_MEASURES = ("truth_cosine", "remaining_distance", "power_correlation", "success_rate",
                           "true_rank_one_share")
SPLIT_MEASURES = ("test_accuracy", "trials_identify")
TABLES = {"counterfactual": "counterfactuals.csv.gz", "map": "maps.csv.gz", "split": "splits.csv"}


def site_means(rows: pd.DataFrame, columns: list[str], measures) -> pd.DataFrame:
    """Mean over the draws for each subject and site, with the mean of the sites as the site ``all``.

    ``columns`` are the other columns that name a row. The two target classes have the same weight.
    """
    keys = [*columns, "subject"]
    targets = ["target_class"] if "target_class" in rows else []
    by_target = rows.groupby([*keys, "site", *targets])[list(measures)].mean()
    by_site = by_target.groupby(level=[*keys, "site"]).mean()
    over_sites = by_site.groupby(level=keys).mean()
    over_sites = pd.concat({ALL_SITES: over_sites}, names=["site"]).reorder_levels([*keys, "site"])
    return pd.concat([by_site, over_sites])


def subject_values(table: pd.DataFrame, measure: str, **selection) -> pd.Series:
    """One value per subject of the row that ``selection`` names."""
    return table[measure].xs(tuple(selection.values()), level=tuple(selection))


def add_row(results: Results, labels: dict, values: pd.Series, reference=None, rule="", family="") -> None:
    if values.notna().any():
        results.add(labels, values, reference, rule=rule, family=family)


def place(results: Results, model: str, maps: pd.DataFrame, contrast: float, site: str) -> None:
    """Do the pattern and the filter of the components of G show the place of the source?"""
    primary = contrast == PRIMARY_CONTRAST and site == ALL_SITES
    options = {"family": "place"} if primary else {}
    where = {"contrast_db": contrast, "site": site}
    for measure in MAP_MEASURES:
        for map_name in MAPS:
            for component in ("1", "2", "3", RANDOM):
                values = subject_values(maps, measure, component=component, map=map_name, **where)
                if values.isna().all():
                    continue
                labels = {**labels_of(DATASET, model, "place", measure, f"{map_name}_{component}"), **where}
                results.add_subjects(labels, values)
                add_row(results, labels, values)
    chosen = {map_name: subject_values(maps, "identified", component=PRIMARY_COMPONENT, map=map_name, **where)
              for map_name in MAPS}
    for map_name in MAPS:
        control = subject_values(maps, "identified", component=RANDOM, map=map_name, **where)
        labels = {**labels_of(DATASET, model, "place", "identified_minus_control", map_name), **where}
        add_row(results, labels, chosen[map_name], control, rule="control" if primary else "", **options)
    labels = {**labels_of(DATASET, model, "place", "identified_pattern_minus_filter", "pattern"), **where}
    rule = "difference" if primary else ""
    add_row(results, labels, chosen["pattern"], chosen["filter"], rule=rule, **options)
    if contrast != NO_CONTRAST:
        without = subject_values(maps, "identified", component=PRIMARY_COMPONENT, map="pattern",
                                 contrast_db=NO_CONTRAST, site=site)
        labels = {**labels_of(DATASET, model, "place", "identified_minus_no_contrast", "pattern"), **where}
        add_row(results, labels, chosen["pattern"], without, rule=rule, **options)


def counterfactuals(results: Results, model: str, table: pd.DataFrame, contrast: float, site: str) -> None:
    """Do the directions point to the exact counterfactual of each trial?"""
    where = {"contrast_db": contrast, "site": site}
    for stop in STOP_BUDGETS:
        for measure in COUNTERFACTUAL_MEASURES:
            values = {direction: subject_values(table, measure, direction=direction, stop=stop, **where)
                      for direction in DIRECTIONS}
            for direction, found in values.items():
                if found.isna().all():
                    continue
                labels = {**labels_of(DATASET, model, "counterfactual", measure, direction, stop), **where}
                results.add_subjects(labels, found)
                add_row(results, labels, found)
            if measure != "truth_cosine" or stop != PRIMARY_STOP:
                continue
            primary = contrast == PRIMARY_CONTRAST and site == ALL_SITES
            for other in (CONTROL, "reference", "gradient"):
                rule = "control" if other == CONTROL else "difference"
                name = f"truth_cosine_minus_{other}"
                labels = labels_of(DATASET, model, "counterfactual", name, PRIMARY_DIRECTION, stop)
                labels.update(where)
                options = {"rule": rule, "family": "counterfactual"} if primary else {}
                add_row(results, labels, values[PRIMARY_DIRECTION], values[other], **options)


def summarise(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three summary tables from the rows of the job."""
    results = Results()
    contrasts = sorted(table["contrast_db"].unique())
    for model in MODELS:
        rows = {kind: group for kind, group in table[table["model"] == model].groupby("row_kind")}
        maps = site_means(rows["map"].drop(columns="target_class", errors="ignore"),
                          ["contrast_db", "component", "map"], MAP_MEASURES)
        searches = site_means(rows["counterfactual"], ["contrast_db", "direction", "stop"],
                              COUNTERFACTUAL_MEASURES)
        splits = site_means(rows["split"].drop(columns="target_class", errors="ignore"), ["contrast_db"],
                            SPLIT_MEASURES)
        for contrast in contrasts:
            for site in (ALL_SITES, *SITES):
                where = {"contrast_db": contrast, "site": site}
                for measure in SPLIT_MEASURES:
                    values = subject_values(splits, measure, **where)
                    labels = {**labels_of(DATASET, model, "data", measure), **where}
                    results.add_subjects(labels, values)
                    add_row(results, labels, values)
                place(results, model, maps, contrast, site)
                counterfactuals(results, model, searches, contrast, site)
    return results.tables("simulated_sources")


def merge_simulated_sources(loaded: dict) -> dict[str, pd.DataFrame]:
    """All the tables of batch 18 (no table when the job has no result)."""
    table = loaded.get(JOB)
    if table is None:
        return {}
    tables = {}
    for kind, end in TABLES.items():
        selected = table[table["row_kind"] == kind].drop(columns="row_kind")
        tables[f"simulated_sources_{end}"] = selected.dropna(axis=1, how="all")
    return {**tables, **summarise(table)}
