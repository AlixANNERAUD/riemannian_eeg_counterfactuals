"""Merge the result files of ``dimitri_spdnet.py`` into two tables.

Input: one CSV file per run, named ``<variant>_seed<seed>_subject<subject>.csv``, where the
variant is ``as-written`` (his protocol), ``full-epochs`` (no early stopping) or
``fresh-network`` (no early stopping, new network at each fold).

Output, in ``--output-directory``:

- ``dimitri_spdnet_folds.csv.gz``: one row per run and fold, with the accuracy of every epoch;
- ``dimitri_spdnet_summary.csv``: one row per variant and subject (and one row ``all``).
  Accuracies are means over the 3 folds (96 test trials each, so also the accuracy over the
  288 trials of the subject), then means over the seeds. ``*_std`` is the standard deviation
  over the seeds.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

PATTERN = re.compile(r"(?P<variant>[a-z-]+)_seed(?P<seed>\d+)_subject(?P<subject>\d+)\.csv$")


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, variant_folds in folds.groupby("variant"):
        # One value per run (subject, seed): the mean over the 3 folds.
        runs = variant_folds.groupby(["subject", "seed"]).agg(
            best=("best_accuracy", "mean"),
            last=("last_epoch_accuracy", "mean"),
            epochs=("epochs_trained", "mean"),
            best_epoch=("best_epoch", "mean"),
        ).reset_index()
        first = variant_folds[variant_folds["fold"] == 1].groupby(["subject", "seed"])["best_accuracy"].mean()
        later = variant_folds[variant_folds["fold"] > 1].groupby(["subject", "seed"])["best_accuracy"].mean()
        runs = runs.join(first.rename("best_fold_1"), on=["subject", "seed"])
        runs = runs.join(later.rename("best_folds_2_3"), on=["subject", "seed"])
        groups = [(subject, group) for subject, group in runs.groupby("subject")]
        groups.append(("all", runs.groupby("seed").mean(numeric_only=True).reset_index()))
        for subject, group in groups:
            rows.append({
                "variant": variant,
                "subject": subject,
                "seeds": len(group),
                "best_accuracy": group["best"].mean(),
                "best_accuracy_std": group["best"].std(ddof=1),
                "last_epoch_accuracy": group["last"].mean(),
                "last_epoch_accuracy_std": group["last"].std(ddof=1),
                "best_accuracy_fold_1": group["best_fold_1"].mean(),
                "best_accuracy_folds_2_3": group["best_folds_2_3"].mean(),
                "epochs_trained_mean": group["epochs"].mean(),
                "best_epoch_mean": group["best_epoch"].mean(),
            })
    return pd.DataFrame(rows)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-directory", required=True)
    parser.add_argument("--output-directory", default="results/baselines")
    options = parser.parse_args(arguments)

    frames = []
    for path in sorted(Path(options.input_directory).glob("*.csv")):
        match = PATTERN.match(path.name)
        if match is None:
            print(f"warning: skipped {path.name}: the name does not match <variant>_seed<seed>_subject<subject>.csv", file=sys.stderr)
            continue
        frame = pd.read_csv(path)
        frame.insert(0, "variant", match["variant"])
        frames.append(frame)
    if not frames:
        sys.exit(f"error: no file named <variant>_seed<seed>_subject<subject>.csv in {options.input_directory}")
    folds = pd.concat(frames, ignore_index=True)
    output = Path(options.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / "dimitri_spdnet_folds.csv.gz", index=False)
    summary = summarise(folds)
    summary.to_csv(output / "dimitri_spdnet_summary.csv", index=False, float_format="%.6g")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
