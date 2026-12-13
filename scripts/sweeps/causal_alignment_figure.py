"""Figure of the causal alignment job of batch 7 (French labels).

Reads ``results/sweeps/causal_alignment_summary.csv`` and writes one PNG
file: the balanced accuracy of each alignment of the second session, for
the SPDNet and the MDM, with the reference rows. Each alignment is scored
on the trials that it evaluates: all 144 trials, except the block
alignments of N trials (trials N + 1 to 144). The whiskers are one
unpaired standard error over the 9 subject means (standard deviation / 3).
They do not measure the difference with the offline row. The paired
standard errors of that difference are in the summary file
(``*_difference_with_offline_standard_error``).

Usage, from the repository root::

    python -m scripts.sweeps.causal_alignment_figure
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = REPOSITORY / "results" / "sweeps" / "causal_alignment_summary.csv"
DEFAULT_OUTPUT = REPOSITORY / "figures" / "25-alignement-causal-entre-sujets.png"

# Rows from top to bottom: (alignment, French label). None marks a gap between groups.
ROWS = [
    ("none", "aucun alignement"),
    ("offline_session_two", "session 2 entière (hors ligne, non causal)"),
    ("session_one_mean", "session 1 seule"),
    None,
    ("block_5", "bloc : 5 premiers essais"),
    ("block_10", "bloc : 10 premiers essais"),
    ("block_20", "bloc : 20 premiers essais"),
    ("block_40", "bloc : 40 premiers essais"),
    None,
    ("incremental_identity", "incrémental, départ identité"),
    ("incremental_session_one_weight_10", "incrémental, départ session 1 (poids 10)"),
    ("incremental_session_one_weight_144", "incrémental, départ session 1 (poids 144)"),
    ("forgetting_0.05_identity", "oubli w = 0,05, départ identité"),
    ("forgetting_0.1_identity", "oubli w = 0,1, départ identité"),
    ("forgetting_0.05_session_one", "oubli w = 0,05, départ session 1"),
    ("forgetting_0.1_session_one", "oubli w = 0,1, départ session 1"),
]
# Series: (model trainings, French label, colour). The first training of each
# series gives the dots of the aligned rows, the second one the "none" row.
SERIES = [
    (("recentred", "raw"), "entre sujets, recentrage", "#257de0"),
    (("rotated", None), "entre sujets, Procrustes (rotation sur la session 1)", "#f47230"),
    (("within_recentred", "within"), "intra-sujet (appris sur la session 1), recentrage", "#00b894"),
]
CLASSIFIERS = (("spdnet", "SPDNet"), ("mdm", "MDM"))
TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e6e6e6"


def own_trials(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows scored on the trials that each alignment evaluates (block N: start N, others: start 0)."""
    return summary[summary["first_evaluated_trial"] == summary["block_size"]]


def make_figure(summary: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = own_trials(summary).set_index(["model_training", "alignment"])
    positions = []
    labels = []
    y = 0.0
    for row in ROWS:
        if row is None:
            y += 0.6
            continue
        positions.append((row[0], y))
        labels.append(row[1])
        y += 1.0
    offsets = np.linspace(-0.22, 0.22, len(SERIES))

    figure, axes = plt.subplots(1, 2, figsize=(12, 7.5), sharey=True)
    for axis, (classifier, title) in zip(axes, CLASSIFIERS):
        column = f"{classifier}_balanced_accuracy"
        for (trainings, label, colour), offset in zip(SERIES, offsets):
            xs, ys, errors = [], [], []
            for alignment, row_y in positions:
                training = trainings[1] if alignment == "none" else trainings[0]
                if training is None or (training, alignment) not in table.index:
                    continue
                values = table.loc[(training, alignment)]
                xs.append(100 * values[column])
                errors.append(100 * values[f"{column}_subject_std"] / np.sqrt(values["subjects"]))
                ys.append(row_y + offset)
            axis.errorbar(xs, ys, xerr=errors, fmt="o", markersize=7, color=colour, ecolor=colour,
                          elinewidth=1.5, capsize=0, markeredgecolor="white", markeredgewidth=1.5,
                          label=label, zorder=3)
        axis.set_title(title, color=TEXT, fontsize=13, loc="left")
        axis.set_xlabel("précision équilibrée moyenne sur 9 sujets (%)", color=SECONDARY)
        axis.grid(axis="x", color=GRID, linewidth=1)
        axis.axvline(50, color=SECONDARY, linewidth=1, linestyle=":")
        axis.tick_params(colors=SECONDARY, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_yticks([row_y for _, row_y in positions], labels, color=TEXT)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.5, 0.995))
    figure.suptitle("Alignement causal de la session 2 du sujet testé (3 graines, test sur la session 2)",
                    color=TEXT, fontsize=14, y=1.04)
    note = ("Ligne « aucun alignement » : bleu = modèle entre sujets sans alignement, vert = modèle intra-sujet "
            "sans alignement. Blocs de N essais : évalués sur les essais N + 1 à 144, les autres sur les 144 "
            "essais.\nMoustaches : erreur type non appariée sur les 9 sujets (elle ne mesure pas l'écart avec "
            "« session 2 entière »). Seule la ligne « session 2 entière » utilise des essais futurs ; "
            "aucune variante n'utilise les étiquettes de la session 2.")
    figure.text(0.01, -0.04, note, color=SECONDARY, fontsize=9, ha="left", va="top")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(arguments)
    make_figure(pd.read_csv(options.summary), options.output)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
