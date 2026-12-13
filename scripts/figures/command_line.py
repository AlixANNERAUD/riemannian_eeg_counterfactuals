"""Command-line options shared by the figure scripts."""

import argparse
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]


def parse_output_directory(description):
    """Return the output directory chosen on the command line.

    The default is the directory `figures/` at the root of the repository.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-directory", type=Path, default=REPOSITORY / "figures",
        help="directory that receives the PNG files (default: figures/ at the repository root)")
    return parser.parse_args().output_directory
