"""Figure of the rank-two optimisation jobs of batch 8 (French labels).

Reads ``results/sweeps/<model>_rank_two_optimisation_trials.csv.gz`` for the
MDM and the SPDNet and writes one PNG file. For each model, each row is the
distribution over the trials of one distance divided by the optimised rank-one
distance of the same trial: box from the first to the third quartile, mark at
the median, whiskers from the 5 % to the 95 % quantile. A failed search counts
as an infinite distance (`failure_aware_ratio`): the ratio is infinite when
the direction fails, and 0 when only the optimised rank one fails. The label
of a row gives the number of these trials.

Usage, from the repository root::

    python -m scripts.sweeps.rank_two_optimisation_figure
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.rank_two_optimisation_summary import distance_column
from scripts.sweeps.summary_statistics import failure_aware_ratio
from utilities.reporting import quantile

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPOSITORY / "results" / "sweeps"
DEFAULT_OUTPUT = REPOSITORY / "figures" / "26-rang-deux-optimise.png"

MODELS = (("mdm", "MDM"), ("spdnet", "SPDNet"))
# Rows from top to bottom: (distance column, success column, French label, colour).
ROWS = (
    ("gradient_distance", "gradient_success", "gradient complet (rang 22)", "#00b894"),
    ("optimised_distance", None, "rang 2 optimisé", "#257de0"),
    ("optimised_initial_distance", None, "rang 2 du gradient (départ)", "#f47230"),
    ("first_axis_distance", "first_axis_success", "axe du gradient (rang 1)", "#666666"),
)
TEXT = "#191919"
SECONDARY = "#666666"
GRID = "#e6e6e6"
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def ratios(trials: pd.DataFrame, column: str, success: str | None) -> np.ndarray:
    """Distance divided by the optimised rank-one distance, ``inf`` when the distance is a failure."""
    distance = distance_column(trials, column, success)
    rank_one = distance_column(trials, "rank_one_optimised_distance")
    return failure_aware_ratio(distance, rank_one).to_numpy(dtype=float)


def draw_model(axis, trials: pd.DataFrame, title: str) -> None:
    """One panel: one horizontal box per row of ``ROWS``."""
    labels = []
    upper_limit = 1.25
    for position, (column, success, label, colour) in enumerate(ROWS):
        values = ratios(trials, column, success)
        low, first, median, third, high = (quantile(values, fraction) for fraction in QUANTILES)
        infinite = int(np.isinf(values).sum())
        zero = int((values == 0).sum())
        axis.plot([low, high], [position, position], color=colour, linewidth=2,
                  solid_capstyle="round", zorder=2)
        axis.barh(position, third - first, left=first, height=0.5, color=colour, alpha=0.35,
                  edgecolor=colour, linewidth=1.5, zorder=3)
        axis.plot([median, median], [position - 0.25, position + 0.25], color=colour, linewidth=3, zorder=4)
        median_text = f"{median:.3f}".replace(".", ",")
        axis.text(median, position - 0.33, median_text, color=TEXT, fontsize=9, ha="center", va="bottom")
        notes = []
        if infinite:
            notes.append(f"{infinite} × infini")
        if zero:
            notes.append(f"{zero} × 0")
        row_label = label
        if notes:
            row_label = label + "\n(" + ", ".join(notes) + ")"
        labels.append(row_label)
        if np.isfinite(high):
            upper_limit = max(upper_limit, high + 0.05)
    axis.axvline(1.0, color=SECONDARY, linewidth=1, linestyle=":")
    axis.set_xlim(0.3, min(upper_limit, 2.5))
    axis.set_yticks(range(len(ROWS)), labels, color=TEXT)
    axis.set_ylim(len(ROWS) - 0.5, -0.9)
    count = len(trials)
    axis.set_title(f"{title} ({count} essais)", color=TEXT, fontsize=13, loc="left")
    axis.set_xlabel("distance de basculement / distance du rang 1 optimisé (même essai)", color=SECONDARY)
    axis.grid(axis="x", color=GRID, linewidth=1)
    axis.tick_params(colors=SECONDARY, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def make_figure(tables: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for axis, (model, title) in zip(axes, MODELS):
        draw_model(axis, tables[model], title)
    figure.suptitle("Contrefactuel de rang 2 optimisé contre rang 1 optimisé (9 sujets, même budget)",
                    color=TEXT, fontsize=14, y=1.02)
    note = ("Boîte : premier et troisième quartiles ; trait épais : médiane (valeur écrite) ; "
            "moustaches : quantiles 5 % et 95 %. Pointillés : le rang 1 optimisé.\n"
            "Rang 1 optimisé : lot 2 (MDM : marge minimale 0 ; SPDNet : départ à l'axe du gradient). "
            "Un échec compte comme une distance infinie : « infini » = la direction échoue, "
            "« 0 » = seul le rang 1 optimisé échoue.")
    figure.text(0.01, -0.02, note, color=SECONDARY, fontsize=9, ha="left", va="top")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(arguments)
    tables = {}
    for model, _ in MODELS:
        path = options.results_directory / f"{model}_rank_two_optimisation_trials.csv.gz"
        tables[model] = pd.read_csv(path)
    make_figure(tables, options.output)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
