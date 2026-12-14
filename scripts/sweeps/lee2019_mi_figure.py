"""Figure of the Lee2019_MI replication of batch 11 (French labels).

Reads the merged tables of `results/sweeps/` and writes one PNG file:

- top panel: within-subject accuracy (3-fold cross-validation, protocol of
  RESULTS.md section 8.2) of each subject, MDM and SPDNet (mean of the 5
  network seeds), for BNCI2014_001 (9 subjects) and Lee2019_MI. A dot is a
  subject, a bar is the mean over the subjects;
- bottom panels: paired difference of balanced accuracy between the
  incremental (causal) alignment and the offline alignment (complete second
  session), for the three aligned models of section 8.18, SPDNet and MDM,
  both datasets. A dot is the mean over the subjects of the paired
  differences (each subject: mean over the 3 network seeds), a whisker is
  the 95 % Student interval of that mean. The grey band is +-1 point.

Usage, from the repository root::

    python -m scripts.sweeps.lee2019_mi_figure
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]
RESULTS = REPOSITORY / "results" / "sweeps"
DEFAULT_OUTPUT = REPOSITORY / "figures" / "29-replication-lee2019-mi.png"
DATASETS = (("BNCI2014_001", "BNCI2014_001"), ("Lee2019_MI", "Lee2019_MI"))
DATASET_COLOURS = {"BNCI2014_001": "#257de0", "Lee2019_MI": "#f47230"}
CLASSIFIERS = (("spdnet", "SPDNet"), ("mdm", "MDM"))
MODELS = (
    ("recentred", "entre sujets,\nrecentrage"),
    ("rotated", "entre sujets,\nProcrustes"),
    ("within_recentred", "intra-sujet (session 1),\nrecentrage"),
)
TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e6e6e6"
BAND = "#f0f0f0"


def subject_accuracies(bnci: pd.DataFrame, lee: pd.DataFrame) -> dict:
    """Accuracy of each subject, by (dataset, classifier)."""
    tables = {"BNCI2014_001": bnci, "Lee2019_MI": lee}
    columns = {"mdm": "mdm_accuracy", "spdnet": "spdnet_accuracy_mean"}
    values = {}
    for dataset, table in tables.items():
        for classifier, column in columns.items():
            values[(dataset, classifier)] = table[column].to_numpy()
    return values


def draw_accuracy_panel(axis, accuracies: dict) -> None:
    rng = np.random.default_rng(0)
    positions = []
    labels = []
    position = 0
    for classifier, classifier_title in CLASSIFIERS:
        for dataset, dataset_title in DATASETS:
            values = 100 * accuracies[(dataset, classifier)]
            jitter = rng.uniform(-0.18, 0.18, len(values))
            colour = DATASET_COLOURS[dataset]
            axis.scatter(position + jitter, values, s=18, color=colour, alpha=0.7, edgecolor="none", zorder=3)
            mean = float(values.mean())
            axis.plot([position - 0.3, position + 0.3], [mean, mean], color=TEXT, linewidth=2, zorder=4)
            subject_count = len(values)
            mean_text = f"{mean:.1f} %"
            axis.text(position + 0.34, mean, mean_text, color=TEXT, fontsize=9, va="center")
            positions.append(position)
            labels.append(f"{classifier_title}\n{dataset_title} ({subject_count} sujets)")
            position += 1
        position += 0.5
    axis.axhline(50, color=SECONDARY, linewidth=1, linestyle=":")
    axis.set_xticks(positions, labels, color=TEXT, fontsize=9)
    axis.set_ylabel("précision intra-sujet (%)", color=SECONDARY)
    axis.set_title("Validation croisée à 3 plis par sujet (protocole de 8.2) : un point par sujet, "
                   "trait = moyenne", color=TEXT, fontsize=11, loc="left")
    style_axis(axis, "y")


def draw_difference_panel(axis, comparisons: pd.DataFrame, classifier: str, classifier_title: str) -> None:
    selected = comparisons[(comparisons["classifier"] == classifier)
                           & (comparisons["alignment"] == "incremental_identity")
                           & (comparisons["reference_alignment"] == "offline_session_two")
                           & (comparisons["model_training"] == comparisons["reference_model_training"])]
    table = selected.set_index(["dataset", "model_training"])
    offsets = {"BNCI2014_001": -0.15, "Lee2019_MI": 0.15}
    axis.axvspan(-1, 1, color=BAND, zorder=0)
    for dataset, dataset_title in DATASETS:
        xs, ys, lower, upper = [], [], [], []
        for position, (model, _) in enumerate(MODELS):
            if (dataset, model) not in table.index:
                continue
            row = table.loc[(dataset, model)]
            difference = 100 * float(row["difference"])
            xs.append(difference)
            lower.append(difference - 100 * float(row["lower_95"]))
            upper.append(100 * float(row["upper_95"]) - difference)
            ys.append(position + offsets[dataset])
        colour = DATASET_COLOURS[dataset]
        axis.errorbar(xs, ys, xerr=[lower, upper], fmt="o", markersize=7, color=colour, ecolor=colour,
                      elinewidth=1.5, capsize=0, markeredgecolor="white", markeredgewidth=1.5,
                      label=dataset_title, zorder=3)
    axis.axvline(0, color=SECONDARY, linewidth=1, linestyle=":")
    axis.set_yticks(range(len(MODELS)), [label for _, label in MODELS], color=TEXT, fontsize=9)
    axis.invert_yaxis()
    axis.set_title(f"{classifier_title} : incrémental - hors ligne", color=TEXT, fontsize=11, loc="left")
    axis.set_xlabel("écart apparié de précision équilibrée (points)", color=SECONDARY)
    style_axis(axis, "x")


def style_axis(axis, grid_axis: str) -> None:
    axis.grid(axis=grid_axis, color=GRID, linewidth=1)
    axis.tick_params(colors=SECONDARY, length=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)


def draw_figure(bnci_subjects: pd.DataFrame, lee_subjects: pd.DataFrame, comparisons: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(12, 9))
    grid = figure.add_gridspec(2, 2, height_ratios=[4, 3])
    top = figure.add_subplot(grid[0, :])
    draw_accuracy_panel(top, subject_accuracies(bnci_subjects, lee_subjects))
    bottom_left = figure.add_subplot(grid[1, 0])
    bottom_right = figure.add_subplot(grid[1, 1], sharex=bottom_left)
    bottom_axes = [bottom_left, bottom_right]
    for axis, (classifier, classifier_title) in zip(bottom_axes, CLASSIFIERS):
        draw_difference_panel(axis, comparisons, classifier, classifier_title)
    bottom_axes[1].tick_params(labelleft=False)
    handles, labels = bottom_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.5, 0.995))
    figure.suptitle("Réplication sur Lee2019_MI : précision intra-sujet et alignement causal entre sujets",
                    color=TEXT, fontsize=14, y=1.03)
    subject_counts = comparisons.groupby("dataset")["subjects"].max()
    bnci_degrees_of_freedom = int(subject_counts["BNCI2014_001"]) - 1
    lee_degrees_of_freedom = int(subject_counts["Lee2019_MI"]) - 1
    note = ("Bas : point = moyenne sur les sujets de l'écart apparié entre l'alignement incrémental "
            "(moyenne riemannienne des essais passés de la session 2, sans étiquette) et l'alignement "
            "hors ligne (toute la session 2), chaque sujet étant la moyenne des 3 graines ; "
            "moustaches = intervalle à 95 % "
            f"(loi de Student, {bnci_degrees_of_freedom} degrés de liberté pour BNCI2014_001, "
            f"{lee_degrees_of_freedom} pour Lee2019_MI). "
            "Intervalles non corrigés par Holm ; après correction, 3 couples sur 6 de Lee2019_MI "
            "sont non inférieurs (marge 1 point). "
            "Bande grise : plus ou moins 1 point. Tous les essais de la session 2 sont évalués "
            "(144 pour BNCI2014_001, 200 pour Lee2019_MI). RESULTS.md section 8.21.")
    figure.text(0.01, -0.02, textwrap.fill(note, 150), color=SECONDARY, fontsize=9, ha="left", va="top")
    figure.tight_layout()
    return figure


def main(arguments=None) -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(arguments)
    directory = options.results_directory
    bnci_subjects = pd.read_csv(directory / "spdnet_cross_validation_subjects.csv")
    lee_subjects = pd.read_csv(directory / "lee2019_mi_spdnet_cross_validation_subjects.csv")
    comparisons = pd.read_csv(directory / "lee2019_mi_causal_alignment_comparisons.csv")
    figure = draw_figure(bnci_subjects, lee_subjects, comparisons)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(options.output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
