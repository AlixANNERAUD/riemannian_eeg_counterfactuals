"""Correction of the comparisons with random axes for the axes that all the subjects share.

`electrode_map_rows.random_axis` depends on the trial number only. So the
subjects of a data set share the same axes (one for each trial number), and
the errors of the random reference are correlated between the subjects. The
paired tests of `replication_electrode_maps` and `sensorimotor20_summary` use
the variance over the subjects only: their intervals are too narrow.

This module adds the variance over the axes to the published comparisons
(pattern minus random axis). The variance has two clusters, the subject and
the axis (Cameron, Gelbach and Miller, 2011): ``V = V_subject + V_axis -
V_subject_and_axis``, and at least ``V_subject``. The Student test has
``min(subjects, axes) - 1`` degrees of freedom. The Holm correction uses the
published families, in which the comparisons without random axes keep their
p-value::

    python -m scripts.sweeps.random_axis_sharing --results-directory results/sweeps

The command reads the merged tables and writes ``random_axis_sharing.csv``, with
one row per comparison of these families. A comparison with the filter keeps its
published p-value: its corrected standard error and interval are empty, and only
its Holm p-value can change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from scripts.sweeps import electrode_map_summary
from scripts.sweeps.causal_alignment_late_block_summary import holm_adjust
from scripts.sweeps.replication_electrode_maps import CONFIDENCE, REGIONS

COMPARISON_TABLES = ("replication_electrode_maps_comparisons.csv",
                     "sensorimotor20_electrode_maps_comparisons.csv")
TRIAL_PREFIXES = {
    "BNCI2014_001": "",
    "Lee2019_MI": "lee2019_mi_",
    "Cho2017": "cho2017_",
    "Lee2019_MI-sensorimotor20": "lee2019_mi_sensorimotor20_",
    "Cho2017-sensorimotor20": "cho2017_sensorimotor20_",
}
MEASURES = {"central_energy_share": "central", "c3_c4_energy_share": "c3_c4"}
FAMILY = "pattern_location"
OUTPUT = "random_axis_sharing.csv"


def cluster_variance(scores: pd.Series, groups) -> float:
    """Variance of a mean from the sums of its scores in independent groups."""
    sums = scores.groupby(groups).sum()
    count = len(sums)
    return float(count / (count - 1) * np.sum(sums ** 2))


def two_way_test(differences: pd.Series, subjects: pd.Series, axes: pd.Series) -> dict:
    """Mean over the subjects of the difference, with the subject and the axis as clusters."""
    by_subject = differences.groupby(subjects)
    subject_count, axis_count = subjects.nunique(), axes.nunique()
    mean = float(by_subject.mean().mean())
    weights = 1 / (subject_count * by_subject.transform("size"))
    scores = weights * (differences - mean)
    subject_variance = cluster_variance(scores, subjects)
    axis_variance = cluster_variance(scores, axes)
    cell_variance = cluster_variance(scores, [subjects, axes])
    variance = max(subject_variance + axis_variance - cell_variance, subject_variance)
    standard_error = float(np.sqrt(variance))
    freedom = min(subject_count, axis_count) - 1
    margin = float(stats.t.ppf(0.5 + CONFIDENCE / 2, freedom)) * standard_error
    return {
        "subjects": subject_count, "axes": axis_count, "difference": mean,
        "subject_standard_error": float(np.sqrt(subject_variance)),
        "corrected_standard_error": standard_error,
        "corrected_lower_95": mean - margin, "corrected_upper_95": mean + margin,
        "corrected_p_value": float(2 * stats.t.sf(abs(mean) / standard_error, freedom)),
    }


def region_share(trials: pd.DataFrame, source: str, region: str) -> pd.Series:
    """Energy share of a region for each trial, from its column or from the unit vectors."""
    column = f"{source}_{region}_energy_share"
    if column in trials:
        return trials[column].astype(float)
    prefix = {"pattern": "pattern", "random": "random_pattern"}[source]
    electrodes = [f"{prefix}_{name}" for name in REGIONS[region]]
    return (trials[electrodes].astype(float) ** 2).sum(axis=1)


def rank_one_trials(path) -> pd.DataFrame:
    """Successful rank-one rows of a merged trial table, with the columns of this module only."""
    wanted = {"subject", "trial_index", "direction", "success"}
    for region in MEASURES.values():
        wanted |= {f"{source}_{region}_energy_share" for source in ("pattern", "random")}
        wanted |= {f"{prefix}_{name}" for prefix in ("pattern", "random_pattern") for name in REGIONS[region]}
    trials = pd.read_csv(path, usecols=lambda column: column in wanted)
    return trials[(trials["direction"] == "gradient_rank1") & trials["success"].astype(bool)]


def corrected_table(published: pd.DataFrame, trials_by_dataset: dict) -> pd.DataFrame:
    """All the comparisons of the family: published p-values and corrected values."""
    table = published[published["holm_family"] == FAMILY].reset_index(drop=True)
    corrections = {}
    for index, row in table[table["reference_source"] == "random"].iterrows():
        trials = trials_by_dataset[row["dataset"], row["model"]]
        region = MEASURES[row["measure"]]
        differences = region_share(trials, "pattern", region) - region_share(trials, "random", region)
        found = two_way_test(differences, trials["subject"], trials["trial_index"])
        if not np.isclose(found["difference"], row["difference"], atol=1e-6):
            raise ValueError("the trials do not give the published difference")
        corrections[index] = found
    corrected = table["p_value"].copy()
    for index, found in corrections.items():
        corrected[index] = found["corrected_p_value"]
    holm = pd.Series(np.nan, index=table.index)
    for _, group in table.groupby("dataset", sort=False):
        holm[group.index] = holm_adjust(corrected[group.index].to_numpy())
    rows = []
    for index, row in table.iterrows():
        unchanged = {"subjects": row["subjects"], "difference": row["difference"],
                     "corrected_p_value": row["p_value"]}
        rows.append({
            "dataset": row["dataset"], "model": row["model"], "measure": row["measure"],
            "reference_source": row["reference_source"], **corrections.get(index, unchanged),
            "published_p_value": row["p_value"], "published_p_value_holm": row["p_value_holm"],
            "corrected_p_value_holm": holm[index],
        })
    return pd.DataFrame(rows)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", default="results/sweeps")
    options = parser.parse_args(arguments)
    directory = Path(options.results_directory)
    published = pd.concat([pd.read_csv(directory / name) for name in COMPARISON_TABLES])
    published = published.drop_duplicates(["dataset", "model", "measure", "source", "reference_source"])
    published = published[published["dataset"].isin(TRIAL_PREFIXES)]
    trials = {}
    for dataset, prefix in TRIAL_PREFIXES.items():
        for model in electrode_map_summary.DIRECTIONS:
            path = directory / f"{prefix}{model}_electrode_maps_trials.csv.gz"
            trials[dataset, model] = rank_one_trials(path)
    table = corrected_table(published, trials)
    table.to_csv(directory / OUTPUT, index=False, float_format="%.8g")
    row_count = len(table)
    print(f"written {directory / OUTPUT} ({row_count} rows)")


if __name__ == "__main__":
    main()
