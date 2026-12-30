"""Subject tables, comparisons and verdicts of batch 15 (results/sweeps/README.md, section 25).

`scripts.sweeps.mixed_directions_summary` uses the same tables for batch 16.

`merge_explanation_checks` splits the result files of the jobs by ``row_kind``
into the merged tables; `scripts.sweeps.merge_results` calls it. Then this
module reads the merged tables and writes three tables::

    python -m scripts.sweeps.explanation_checks_summary --results-directory results/sweeps

- ``explanation_checks_subjects.csv``: one value per subject and measure;
- ``explanation_checks_comparisons.csv``: mean over the subjects, 95 %
  Student interval, p-values and verdict (``descriptive`` without criterion);
- ``explanation_checks_verdicts.csv``: the rows with a criterion only.

The unit of every comparison is the subject. A value of a subject pools its
trials over the splits and network seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import datasets, tasks
from scripts.sweeps.explanation_check_rows import CONTROL
from scripts.sweeps.summary_statistics import (add_holm, mean_interval, paired_test, require_ok_status,
                                               spearman)

DATASETS = ("BNCI2014_001", "Lee2019_MI", "Cho2017")
EARLY, LATE = "BNCI2014_001-early-window", "BNCI2014_001-late-window"
MODELS = ("mdm", "spdnet")
PRIMARY_DIRECTIONS = ("gradient_rank1", "gradient_rank3")
COMPARED_DIRECTIONS = (*PRIMARY_DIRECTIONS, "gradient", "reference")
CONTRAST_MEASURES = ("contrast_agrees", "group_contrast_agrees", "map_correlation")
CRITERION_CONTRASTS = ("contrast_agrees", "map_correlation")
POSTERIOR = ("P1", "Pz", "P2", "POz")
COMPONENTS = ("weighted", "1", "2", "3")
MAPS = ("pattern", "filter")
INSIDE_PERCENTILE = 0.95
INSIDE_SHARE = 0.85
LIKE_TARGET_MARGIN = -0.10
SIGNIFICANCE = 0.05
DESCRIPTIVE = "descriptive"

ROW_KIND_FILES = {"counterfactual": "trials.csv.gz", "real": "real.csv.gz", "map": "maps.csv.gz",
                  "split": "splits.csv"}
PARTS = {kind: f"explanation_checks_{end}" for kind, end in ROW_KIND_FILES.items()}
REMOVAL_PART = "electrode_removal_electrodes.csv"
# Module of a job -> (model, start of the names of its merged tables).
JOB_TABLES = {"mdm_explanation_checks": ("mdm", "explanation_checks_"),
              "spdnet_explanation_checks": ("spdnet", "explanation_checks_"),
              "mdm_electrode_removal": ("mdm", "electrode_removal_"),
              "mdm_mixed_directions": ("mdm", "mixed_directions_"),
              "spdnet_mixed_directions": ("spdnet", "mixed_directions_")}


def table_name(dataset: str, model: str, part: str) -> str:
    """Name of a merged table, for example ``cho2017_mdm_explanation_checks_maps.csv.gz``."""
    prefix = datasets.settings(dataset).file_prefix
    start = f"{prefix}_" if prefix else ""
    return f"{start}{model}_{part}"


def job_module(job: str) -> str:
    return tasks.JOBS[job]["module"].rsplit(".", 1)[1]


def output_prefixes() -> dict[str, str]:
    """Start of the names of the merged tables of each job of batches 15 and 16, for the manifest."""
    prefixes = {}
    for job in tasks.JOBS:
        if job_module(job) in JOB_TABLES:
            prefixes[table_name(tasks.job_dataset(job), *JOB_TABLES[job_module(job)])] = job
    return prefixes


def merge_explanation_checks(loaded: dict) -> dict[str, pd.DataFrame]:
    """Merged tables of the jobs of batches 15 and 16 that have results."""
    tables = {}
    for job, table in loaded.items():
        module = job_module(job)
        if table is None or module not in JOB_TABLES:
            continue
        dataset, (model, start) = tasks.job_dataset(job), JOB_TABLES[module]
        if module == "mdm_electrode_removal":
            tables[table_name(dataset, model, REMOVAL_PART)] = table
            continue
        require_ok_status(table[table["row_kind"] == "counterfactual"], job)
        for kind, end in ROW_KIND_FILES.items():
            selected = table[table["row_kind"] == kind].drop(columns="row_kind").dropna(axis=1, how="all")
            tables[table_name(dataset, model, f"{start}{end}")] = selected
    return tables


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

def inside_verdict(row) -> str:
    if row["lower_95"] >= INSIDE_SHARE:
        return "inside"
    if row["upper_95"] < INSIDE_SHARE:
        return "outside"
    return "inconclusive"


def like_target_verdict(row) -> str:
    if row["lower_95"] > LIKE_TARGET_MARGIN:
        return "like_target"
    if row["upper_95"] < LIKE_TARGET_MARGIN:
        return "not_like_target"
    return "inconclusive"


def shown_difference(row) -> int:
    """Sign of a difference with a Holm p-value below 0.05, else 0."""
    if not row["p_value_holm"] < SIGNIFICANCE:
        return 0
    return int(np.sign(row["mean"]))


def control_verdict(row) -> str:
    return {1: "above_control", -1: "below_control", 0: "not_shown"}[shown_difference(row)]


def cue_verdict(row) -> str:
    return "cue_supported" if shown_difference(row) == 1 else "not_shown"


def difference_verdict(row) -> str:
    return {1: "higher", -1: "lower", 0: "not_shown"}[shown_difference(row)]


def random_verdict(row) -> str:
    return {1: "above_random", -1: "below_random", 0: "not_shown"}[shown_difference(row)]


VERDICTS = {"inside": inside_verdict, "like_target": like_target_verdict, "control": control_verdict,
            "cue": cue_verdict, "random": random_verdict, "difference": difference_verdict}


class Results:
    """Subject rows and comparison rows of all the checks."""

    def __init__(self):
        self.subject_rows = []
        self.comparison_rows = []

    def add_subjects(self, labels: dict, values: pd.Series, failure_rate=None) -> None:
        for subject, value in values.items():
            failure = np.nan if failure_rate is None else failure_rate.get(subject, np.nan)
            self.subject_rows.append({**labels, "subject": subject, "value": value, "failure_rate": failure})

    def add(self, labels: dict, values: pd.Series, reference: pd.Series | None = None, *, rule="",
            family="", failure_rate=None, reference_failure_rate=None) -> None:
        """One comparison: mean of ``values`` (minus ``reference``, paired by subject) over the subjects."""
        if reference is None:
            found = values.dropna()
            summary = mean_interval(found)
            result = {"subjects": summary["subjects"], "mean": summary["subject_mean"],
                      "lower_95": summary["lower_95"], "upper_95": summary["upper_95"], "p_value": np.nan}
        else:
            paired = paired_test(values, reference)
            result = {"subjects": paired["subjects"], "mean": paired["difference"],
                      "lower_95": paired["lower_95"], "upper_95": paired["upper_95"],
                      "p_value": paired["p_value"]}
        failures = np.nan if failure_rate is None else float(failure_rate.mean())
        reference_failures = np.nan
        if reference_failure_rate is not None:
            reference_failures = float(reference_failure_rate.mean())
        self.comparison_rows.append({
            **labels, **result, "subjects_without_value": len(values) - result["subjects"],
            "failure_rate": failures, "reference_failure_rate": reference_failures,
            "rule": rule, "holm_family": family,
        })

    def tables(self, name: str = "explanation_checks") -> dict[str, pd.DataFrame]:
        """The three summary tables; ``name`` starts their file names."""
        comparisons = pd.DataFrame(self.comparison_rows)
        in_family = comparisons["holm_family"] != ""
        comparisons["p_value_holm"] = np.nan
        if in_family.any():
            adjusted = add_holm(comparisons[in_family], ["dataset", "model", "holm_family"])
            comparisons.loc[in_family, "p_value_holm"] = adjusted["p_value_holm"]
        verdicts = []
        for row in comparisons.to_dict("records"):
            if not row["rule"]:
                verdicts.append(DESCRIPTIVE)
            elif row["subjects"] == 0:
                verdicts.append("not_available")
            else:
                verdicts.append(VERDICTS[row["rule"]](row))
        comparisons["verdict"] = verdicts
        comparisons = comparisons.drop(columns="rule")
        return {
            f"{name}_subjects.csv": pd.DataFrame(self.subject_rows),
            f"{name}_comparisons.csv": comparisons,
            f"{name}_verdicts.csv": comparisons[comparisons["verdict"] != DESCRIPTIVE],
        }


def labels_of(dataset, model, check, measure, direction="", stop="") -> dict:
    return {"dataset": dataset, "model": model, "check": check, "measure": measure,
            "direction": direction, "stop": stop}


# ---------------------------------------------------------------------------
# Check 1: plausibility
# ---------------------------------------------------------------------------

def plausibility(results: Results, dataset: str, model: str, trials: pd.DataFrame,
                 real: pd.DataFrame) -> None:
    """Share inside the data, and share of target neighbours against the real trials of the split."""
    keys = [key for key in ("subject", "split_seed", "network_seed") if key in trials]
    real_share = real.groupby([*keys, "target_class"])["target_neighbour_share"].mean().rename("real_share")
    trials = trials.join(real_share, on=[*keys, "target_class"])
    # The original trial C: one row per trial.
    first = trials[(trials["direction"] == CONTROL) & (trials["stop"] == "boundary")]
    original = first.assign(direction="original", stop="", success=True,
                            d5_percentile=first["original_d5_percentile"],
                            target_neighbour_share=first["original_target_neighbour_share"])
    groups = pd.concat([trials, original]).groupby(["direction", "stop"], sort=False)
    for (direction, stop), group in groups:
        success = group["success"].astype(bool)
        failure = 1 - success.groupby(group["subject"]).mean()
        found = group[success]
        measures = {
            "inside_share": ((found["d5_percentile"] <= INSIDE_PERCENTILE).astype(float), "inside"),
            "target_neighbour_difference": (found["target_neighbour_share"] - found["real_share"],
                                            "like_target"),
        }
        for measure, (values, rule) in measures.items():
            by_subject = values.groupby(found["subject"]).mean().reindex(failure.index)
            labels = labels_of(dataset, model, "plausibility", measure, direction, stop)
            primary = direction in PRIMARY_DIRECTIONS
            results.add_subjects(labels, by_subject, failure)
            results.add(labels, by_subject, rule=rule if primary else "", failure_rate=failure)
    inside = (real["d5_percentile"] <= INSIDE_PERCENTILE).astype(float).groupby(real["subject"]).mean()
    labels = labels_of(dataset, model, "plausibility", "inside_share", "real")
    results.add_subjects(labels, inside)
    results.add(labels, inside)


# ---------------------------------------------------------------------------
# Check 2: left and right contrast
# ---------------------------------------------------------------------------

def contrast(results: Results, dataset: str, model: str, trials: pd.DataFrame) -> None:
    """Each direction minus the control of the same stop, on the trials where both succeed."""
    keys = [key for key in ("subject", "split_seed", "network_seed", "trial_index") if key in trials]
    for stop, at_stop in trials.groupby("stop", sort=False):
        control = at_stop[at_stop["direction"] == CONTROL]
        control_failure = 1 - control["success"].astype(bool).groupby(control["subject"]).mean()
        for direction in COMPARED_DIRECTIONS:
            pairs = at_stop[at_stop["direction"] == direction].merge(control, on=keys,
                                                                     suffixes=("", "_control"))
            success = pairs["success"].astype(bool)
            failure = 1 - success.groupby(pairs["subject"]).mean()
            both = pairs[success & pairs["success_control"].astype(bool)]
            for measure in CONTRAST_MEASURES:
                values = both[measure].astype(float).groupby(both["subject"]).mean().reindex(failure.index)
                reference = both[f"{measure}_control"].astype(float).groupby(both["subject"]).mean()
                labels = labels_of(dataset, model, "contrast", measure, direction, stop)
                primary = direction in PRIMARY_DIRECTIONS and measure in CRITERION_CONTRASTS
                results.add_subjects(labels, values, failure)
                results.add(labels, values, reference.reindex(failure.index), failure_rate=failure,
                            reference_failure_rate=control_failure, rule="control" if primary else "",
                            family=measure if primary else "")


# ---------------------------------------------------------------------------
# Check 3: visual cue
# ---------------------------------------------------------------------------

def subject_maps(maps: pd.DataFrame) -> pd.DataFrame:
    """Energy of each electrode by (subject, component, map), pooled over the trials of the tasks."""
    energies = [column for column in maps if column.startswith("energy_")]
    keys = [maps["subject"], maps["component"].astype(str), maps["map"]]
    totals = maps[energies].multiply(maps["trials"], axis=0).groupby(keys).sum()
    return totals.divide(maps["trials"].groupby(keys).sum(), axis=0)


def cue(results: Results, model: str, tables: dict) -> None:
    """Posterior energy and accuracy, early window against late window."""
    dataset = "BNCI2014_001"
    early = subject_maps(tables[table_name(EARLY, model, PARTS["map"])])
    late = subject_maps(tables[table_name(LATE, model, PARTS["map"])])
    columns = [f"energy_{name}" for name in POSTERIOR]
    for component in COMPONENTS:
        for map_name in MAPS:
            values = {}
            for window, maps in (("early", early), ("late", late)):
                selected = maps.xs((component, map_name), level=(1, 2))[columns]
                values[window] = selected.sum(axis=1, min_count=len(columns))
                labels = labels_of(dataset, model, "cue", f"posterior_energy_{component}_{window}", map_name)
                results.add_subjects(labels, values[window])
            primary = component == "weighted"
            labels = labels_of(dataset, model, "cue", f"posterior_energy_{component}", map_name)
            results.add(labels, values["early"], values["late"], rule="cue" if primary else "",
                        family="cue" if primary else "")
    accuracy = {}
    for window, name in (("early", EARLY), ("late", LATE)):
        splits = tables[table_name(name, model, PARTS["split"])]
        accuracy[window] = splits.groupby("subject")["test_accuracy"].mean()
        labels = labels_of(dataset, model, "cue", f"accuracy_{window}")
        results.add_subjects(labels, accuracy[window])
        results.add(labels, accuracy[window])
    results.add(labels_of(dataset, model, "cue", "accuracy"), accuracy["early"], accuracy["late"])


# ---------------------------------------------------------------------------
# Check 4: electrode removal
# ---------------------------------------------------------------------------

def removal(results: Results, dataset: str, electrodes: pd.DataFrame, maps: pd.DataFrame) -> None:
    """Spearman correlation of the importance with the energy maps, minus the one of the random axis."""
    importances = electrodes.groupby(["subject", "electrode"])[["accuracy_importance",
                                                                "margin_importance"]].mean()
    maps = subject_maps(maps)
    # A partial merge can have subjects in one table only.
    subjects = importances.index.unique("subject").intersection(maps.index.unique("subject"))
    for importance in importances.columns:
        for component in ("weighted", "1"):
            for map_name in MAPS:
                correlations = {component: [], "random": []}
                for subject in subjects:
                    values = importances.loc[subject, importance]
                    columns = [f"energy_{name}" for name in values.index]
                    for key, found in correlations.items():
                        energy = maps.loc[(subject, key, map_name), columns]
                        constant = values.nunique() < 2
                        found.append(np.nan if constant else spearman(values, energy))
                first = pd.Series(correlations[component], index=subjects)
                second = pd.Series(correlations["random"], index=subjects)
                measure = f"{importance}_component_{component}"
                results.add_subjects(labels_of(dataset, "mdm", "removal", measure, map_name), first)
                random_labels = labels_of(dataset, "mdm", "removal", f"{measure}_random", map_name)
                results.add_subjects(random_labels, second)
                primary = importance == "accuracy_importance"
                results.add(labels_of(dataset, "mdm", "removal", measure, map_name), first, second,
                            rule="random" if primary else "", family=measure)


def summarise(tables: dict) -> dict[str, pd.DataFrame]:
    """The three summary tables from the merged tables (by file name); absent tables are skipped."""
    results = Results()
    for dataset in DATASETS:
        for model in MODELS:
            trials = tables.get(table_name(dataset, model, PARTS["counterfactual"]))
            if trials is None:
                continue
            plausibility(results, dataset, model, trials, tables[table_name(dataset, model, PARTS["real"])])
            contrast(results, dataset, model, trials)
            splits = tables[table_name(dataset, model, PARTS["split"])]
            difference = splits.groupby("subject")["lateral_difference_c3_c4"].mean()
            labels = labels_of(dataset, model, "contrast", "real_lateral_difference_c3_c4")
            results.add_subjects(labels, difference)
            results.add(labels, difference)
        electrodes = tables.get(table_name(dataset, "mdm", REMOVAL_PART))
        maps = tables.get(table_name(dataset, "mdm", PARTS["map"]))
        if electrodes is not None and maps is not None:
            removal(results, dataset, electrodes, maps)
    for model in MODELS:
        if all(table_name(window, model, PARTS["map"]) in tables for window in (EARLY, LATE)):
            cue(results, model, tables)
    if not results.comparison_rows:
        return {}
    return results.tables()


def read_tables(results_directory) -> dict[str, pd.DataFrame]:
    """The merged tables of batch 15 that exist in ``results_directory``."""
    tables = {}
    for dataset in (*DATASETS, EARLY, LATE):
        for model in MODELS:
            for part in (*PARTS.values(), REMOVAL_PART):
                name = table_name(dataset, model, part)
                path = Path(results_directory) / name
                if path.exists():
                    tables[name] = pd.read_csv(path)
    return tables


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    parser.add_argument("--output-directory", default=None, help="default: the results directory")
    options = parser.parse_args(arguments)
    output = Path(options.output_directory or options.results_directory)
    output.mkdir(parents=True, exist_ok=True)
    tables = summarise(read_tables(options.results_directory))
    if not tables:
        print("no merged table of batch 15")
        return
    for name, table in tables.items():
        table.to_csv(output / name, index=False, float_format="%.8g")
        row_count = len(table)
        print(f"written {output / name} ({row_count} rows)")
    comparisons = tables["explanation_checks_comparisons.csv"]
    missing = comparisons[comparisons["subjects_without_value"] > 0]
    missing_count = len(missing)
    print(f"{missing_count} comparisons miss at least one subject (column subjects_without_value)")


if __name__ == "__main__":
    main()
