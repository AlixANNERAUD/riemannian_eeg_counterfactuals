"""Style, command line and output shared by the figure scripts of the sweeps (French labels)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REPORT_DPI = 150
REPOSITORY = Path(__file__).resolve().parents[2]
RESULTS = REPOSITORY / "results" / "sweeps"
FIGURES = REPOSITORY / "figures"
CLASSIFIERS = (("spdnet", "SPDNet"), ("mdm", "MDM"))
# Series of the causal alignment figures: (model training, French label, colour).
ALIGNMENT_SERIES = (
    ("recentred", "entre sujets, recentrage", "#257de0"),
    ("rotated", "entre sujets, Procrustes (rotation sur la session 1)", "#f47230"),
    ("within_recentred", "intra-sujet (appris sur la session 1), recentrage", "#00b894"),
)
MODEL_NAMES = {"mdm": "MDM", "spdnet": "SPDNet"}
MODEL_COLOURS = {"mdm": "#2c6fbb", "spdnet": "#c0392b"}


def french(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def set_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_PRIMARY, "figure.facecolor": "white",
    })


def parse_paths(description: str, arguments, **defaults: Path) -> argparse.Namespace:
    """Command line with one path option for each keyword, `--output-directory` for `output_directory`."""
    parser = argparse.ArgumentParser(description=description.splitlines()[0])
    for name, default in defaults.items():
        option = "--" + name.replace("_", "-")
        parser.add_argument(option, type=Path, default=default)
    return parser.parse_args(arguments)


def start_batch_figures(description: str, arguments) -> argparse.Namespace:
    """Options of a script that writes the figures of one batch, its output directory and its style."""
    options = parse_paths(description, arguments, results_directory=Path("results/sweeps"),
                          output_directory=Path("figures"))
    options.output_directory.mkdir(parents=True, exist_ok=True)
    set_style()
    return options


def write_figure(figure, path: Path, **options) -> None:
    """Write the figure to a file with a white background, then close it."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", facecolor="white", **options)
    plt.close(figure)


def save(figure, path: Path, title: str, note: str, note_height: float = -0.01) -> None:
    """Add the title and the note of a batch figure, write it and print its path."""
    figure.suptitle(title, fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, note_height, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.tight_layout()
    write_figure(figure, path)
    print(path)


def mean_marker(axis, position: float, values: pd.Series, **options) -> None:
    """Black point at the mean of the values, with its 95 % Student interval."""
    from scipy import stats

    count = len(values)
    mean = float(values.mean())
    error = float(values.std() / np.sqrt(count))
    factor = float(stats.t.ppf(0.975, count - 1))
    margin = factor * error
    axis.errorbar(position, mean, yerr=margin, fmt="o", color=TEXT_PRIMARY, markersize=4, capsize=3,
                  **options)


def holm_text(value: float) -> str:
    if value < 0.001:
        return "< 0,001"
    rounded = french(value, 3)
    return f"= {rounded}"


def interval_text(row: pd.Series, factor: float, digits: int, unit: str) -> str:
    """Difference and 95 % interval of one row of a montage comparison table, in French."""
    scaled_difference = factor * row["difference"]
    scaled_lower = factor * row["lower_95"]
    scaled_upper = factor * row["upper_95"]
    difference = french(scaled_difference, digits)
    lower = french(scaled_lower, digits)
    upper = french(scaled_upper, digits)
    return f"{difference}{unit} [{lower} ; {upper}]"


def dot_whiskers(axis, xs: list, ys: list, errors: list, colour: str, label: str) -> None:
    """One series of horizontal dots with their whiskers."""
    axis.errorbar(xs, ys, xerr=errors, fmt="o", markersize=7, color=colour, ecolor=colour,
                  elinewidth=1.5, capsize=0, markeredgecolor="white", markeredgewidth=1.5,
                  label=label, zorder=3)


def style_axis(axis, grid_axis: str = "x", left_spine: bool = False) -> None:
    """Light grid and frame of one panel of a report figure."""
    axis.grid(axis=grid_axis, color=GRID, linewidth=1)
    axis.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    if left_spine:
        axis.spines["left"].set_color(GRID)
    else:
        axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def interval_panel(axis, table: pd.DataFrame, classifier: str, rows: list) -> None:
    """Paired differences in points with their 95 % interval, one dot for each series and row.

    `rows` gives (key, label). `table` has the index (model training, classifier, *key). A missing
    index gives no dot.
    """
    offsets = np.linspace(-0.25, 0.25, len(ALIGNMENT_SERIES))
    for (training, label, colour), offset in zip(ALIGNMENT_SERIES, offsets):
        xs, ys, lower, upper = [], [], [], []
        for position, (key, _) in enumerate(rows):
            index = (training, classifier) + key
            if index not in table.index:
                continue
            values = table.loc[index]
            difference = float(values["difference"])
            xs.append(100 * difference)
            lower.append(100 * (difference - float(values["lower_95"])))
            upper.append(100 * (float(values["upper_95"]) - difference))
            ys.append(position + offset)
        dot_whiskers(axis, xs, ys, [lower, upper], colour, label)
    axis.axvline(0, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    axis.set_yticks(range(len(rows)), [label for _, label in rows], color=TEXT_PRIMARY)
    axis.invert_yaxis()
    style_axis(axis)


def top_legend(figure, axis, columns: int = 3) -> None:
    """Legend of the series of one panel, above the figure."""
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=columns, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.5, 0.995))


def title_and_note(figure, title: str, title_height: float, note: str, note_height: float) -> None:
    """Title and note of a report figure, then the tight layout."""
    figure.suptitle(title, color=TEXT_PRIMARY, fontsize=14, y=title_height)
    figure.text(0.01, note_height, note, color=TEXT_SECONDARY, fontsize=9, ha="left", va="top")
    figure.tight_layout()
