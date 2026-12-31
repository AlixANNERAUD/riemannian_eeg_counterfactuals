"""Calibration of batch 18: accuracy of the two models for several contrasts of the simulated source.

Usage, inside a job and after the preparation (`scripts.sweeps.simulated_sources`)::

    python -m scripts.sweeps.simulated_sources_calibration --processes 96

The draws are not those of the sweep, and no map is computed. The table
``simulated_sources_calibration.csv`` has one row per contrast, site, subject
and draw. The contrast of the criteria is the one with the mean accuracy of
the MDM that is nearest to 0.73 (results/sweeps/README.md, section 28).
"""

from __future__ import annotations

import argparse
import functools
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from scripts.sweeps import common, datasets
from scripts.sweeps.simulated_source_checks import NETWORK_SEED
from scripts.sweeps.simulated_sources import DATASET, SITES, simulated_subject

CONTRASTS_DB = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
DRAWS = (100, 101, 102)


@functools.cache
def trials() -> dict:
    """The prepared trials, read once in each process."""
    common.limit_threads(1)
    return common.load_covariances(datasets.default_covariance_path(DATASET))


def accuracy_row(task: tuple) -> dict:
    from scripts.sweeps.spdnet_directions import prepare_spdnet_task

    contrast_db, site, subject, draw = task
    simulated = simulated_subject(trials(), subject, site, contrast_db, draw)
    columns = prepare_spdnet_task(simulated, subject, draw, NETWORK_SEED)["task_columns"]
    return {"contrast_db": contrast_db, "site": site, "subject": subject, "draw": draw,
            "mdm_accuracy": columns["mdm_accuracy"], "spdnet_accuracy": columns["spdnet_accuracy"]}


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--output-directory", type=Path, default=Path("results/sweeps"))
    options = parser.parse_args(arguments)
    grid = itertools.product(CONTRASTS_DB, SITES, datasets.settings(DATASET).subjects, DRAWS)
    with ProcessPoolExecutor(options.processes) as pool:
        table = pd.DataFrame(pool.map(accuracy_row, grid))
    table.to_csv(options.output_directory / "simulated_sources_calibration.csv", index=False,
                 float_format="%.8g")
    print(table.groupby("contrast_db")[["mdm_accuracy", "spdnet_accuracy"]].mean())


if __name__ == "__main__":
    main()
