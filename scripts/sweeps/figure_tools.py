"""Style, command line and output shared by the figure scripts of the sweeps (French labels)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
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
