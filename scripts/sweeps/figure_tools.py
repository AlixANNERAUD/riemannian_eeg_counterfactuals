"""Style, command line and output shared by the figure scripts of the sweeps (French labels)."""

from __future__ import annotations

import argparse
from pathlib import Path

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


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
