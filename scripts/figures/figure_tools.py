"""Command line, style and output shared by the figure scripts.

The import of this module adds the repository root to the module path, so that the scripts can import
`utilities`. The text colours and `french` are those of the figure scripts of the sweeps.
"""

import argparse
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from scripts.sweeps.figure_tools import GRID, TEXT_PRIMARY, TEXT_SECONDARY, french

REPORT_STYLE = {
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.facecolor": "white",
}


def parse_output_directory(description):
    """Create and return the output directory chosen on the command line.

    The default is the directory `figures/` at the root of the repository.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-directory", type=Path, default=REPOSITORY / "figures",
        help="directory that receives the PNG files (default: figures/ at the repository root)")
    directory = parser.parse_args().output_directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save(figure, path):
    """Write the figure with a white background, close it and print its path."""
    import matplotlib.pyplot as plt

    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def source_note(figure, text, height=-0.02):
    figure.text(0.01, height, text, fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")
