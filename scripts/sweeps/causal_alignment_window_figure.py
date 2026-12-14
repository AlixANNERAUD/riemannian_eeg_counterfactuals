"""Figure of the sliding window job of batch 9 (French labels).

Reads ``results/sweeps/causal_alignment_window_comparisons.csv`` and writes
one PNG file: the paired difference of the balanced accuracy of the sliding
windows (W = 20, 40, 80 trials) with the fixed block of the first 40 trials
and with the incremental mean, on the trials 41 to 144, for the SPDNet and
the MDM. A dot is the mean over the 9 subjects of the paired differences
(each subject: mean over the 3 network seeds). A whisker is the 95 %
interval of that mean (Student quantile with 8 degrees of freedom). The
bottom row also shows the difference between the block and the incremental
mean, which is the difference of batch 7 that the windows try to explain.

Usage, from the repository root::

    python -m scripts.sweeps.causal_alignment_window_figure
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_COMPARISONS = REPOSITORY / "results" / "sweeps" / "causal_alignment_window_comparisons.csv"
DEFAULT_OUTPUT = REPOSITORY / "figures" / "27-fenetre-glissante-alignement-causal.png"

# Panel rows from top to bottom: (reference, French title, [(alignment, French label), ...]).
PANELS = [
    ("block_40", "écart avec le bloc fixe de 40 essais",
     [("window_20", "fenêtre de 20 essais"), ("window_40", "fenêtre de 40 essais"),
      ("window_80", "fenêtre de 80 essais")]),
    ("incremental_identity", "écart avec la moyenne incrémentale",
     [("window_20", "fenêtre de 20 essais"), ("window_40", "fenêtre de 40 essais"),
      ("window_80", "fenêtre de 80 essais"), ("block_40", "bloc fixe de 40 essais (lot 7)")]),
]
SERIES = [
    ("recentred", "entre sujets, recentrage", "#257de0"),
    ("rotated", "entre sujets, Procrustes (rotation sur la session 1)", "#f47230"),
    ("within_recentred", "intra-sujet (appris sur la session 1), recentrage", "#00b894"),
]
CLASSIFIERS = (("spdnet", "SPDNet"), ("mdm", "MDM"))
TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e6e6e6"


def draw_figure(comparisons: pd.DataFrame):
    """Figure with one panel per reference (rows) and classifier (columns)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = comparisons.set_index(["model_training", "classifier", "alignment", "reference"])
    offsets = np.linspace(-0.25, 0.25, len(SERIES))
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 4]})
    for row_axes, (reference, row_title, rows) in zip(axes, PANELS):
        for axis, (classifier, classifier_title) in zip(row_axes, CLASSIFIERS):
            for (training, label, colour), offset in zip(SERIES, offsets):
                xs, ys, lower, upper = [], [], [], []
                for position, (alignment, _) in enumerate(rows):
                    key = (training, classifier, alignment, reference)
                    if key not in table.index:
                        continue
                    values = table.loc[key]
                    difference = float(values["difference"])
                    xs.append(100 * difference)
                    lower.append(100 * (difference - float(values["lower_95"])))
                    upper.append(100 * (float(values["upper_95"]) - difference))
                    ys.append(position + offset)
                axis.errorbar(xs, ys, xerr=[lower, upper], fmt="o", markersize=7, color=colour, ecolor=colour,
                              elinewidth=1.5, capsize=0, markeredgecolor="white", markeredgewidth=1.5,
                              label=label, zorder=3)
            axis.axvline(0, color=SECONDARY, linewidth=1, linestyle=":")
            axis.set_yticks(range(len(rows)), [label for _, label in rows], color=TEXT)
            axis.invert_yaxis()
            axis.set_title(f"{classifier_title} : {row_title}", color=TEXT, fontsize=11, loc="left")
            axis.grid(axis="x", color=GRID, linewidth=1)
            axis.tick_params(colors=SECONDARY, length=0)
            for side in ("top", "right", "left"):
                axis.spines[side].set_visible(False)
            axis.spines["bottom"].set_color(GRID)
        row_axes[1].tick_params(labelleft=False)
    for axis in axes[1]:
        axis.set_xlabel("écart apparié de précision équilibrée (points)", color=SECONDARY)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.5, 0.995))
    figure.suptitle("Fenêtre glissante contre bloc fixe et moyenne incrémentale (essais 41 à 144, 3 graines)",
                    color=TEXT, fontsize=14, y=1.04)
    note = ("Point : moyenne sur 9 sujets de l'écart apparié (moyenne des 3 graines de chaque sujet). "
            "Moustaches : intervalle à 95 % de cette moyenne (loi de Student à 8 degrés de liberté). "
            "Les fenêtres n'utilisent que les essais passés de la session 2, sans étiquette. "
            "La fenêtre de 40 essais a le nombre d'essais du bloc. La fenêtre de 80 essais utilise les mêmes "
            "essais que la moyenne incrémentale jusqu'à l'essai 81 (moyenne de Karcher contre récurrence "
            "géodésique). La moyenne incrémentale part de l'identité. "
            "La ligne « bloc fixe » est le résultat du lot 7.")
    figure.text(0.01, -0.03, textwrap.fill(note, 150), color=SECONDARY, fontsize=9, ha="left", va="top")
    figure.tight_layout()
    return figure


def make_figure(comparisons: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt

    figure = draw_figure(comparisons)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparisons", type=Path, default=DEFAULT_COMPARISONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(arguments)
    make_figure(pd.read_csv(options.comparisons), options.output)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
