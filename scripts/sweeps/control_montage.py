"""Rule of the control montage of batch 14: 20 electrodes away from the motor cortex.

The rule uses the electrode names and the standard head positions only, never
the EEG data or a result:

1. Candidates: the electrodes of the rows `CANDIDATE_ROWS` (Fp, AF, F, P, PO
   and O) that both Lee2019_MI and Cho2017 have (`LEE2019_MI_CHANNELS`,
   `CHO2017_CHANNELS`, the channel names of their covariance files). The rows
   FC, C and CP hold the sensorimotor electrodes; the rows FT, T and TP (and
   the half positions of Lee2019_MI, for example FTT9h) are next to them, so
   they are not candidates.
2. Distance of a candidate: the Euclidean distance between its position and
   the position of the nearest electrode of `datasets.SENSORIMOTOR20`, in the
   template montage `MONTAGE` of MNE.
3. The control montage keeps the `CONTROL_SIZE` candidates with the largest
   distance, in the order of `CANDIDATE_ROWS` and then from left to right.

Command-line use, from the repository root (MNE is imported only here)::

    python -m scripts.sweeps.control_montage
"""

from __future__ import annotations

import argparse
import re

import numpy as np

from scripts.sweeps import datasets

# Template montage of MNE. With MNE 1.13.2, it gives the positions of "standard_1020", which is deprecated.
MONTAGE = "colin27_1020"
CONTROL_SIZE = 20
CANDIDATE_ROWS = ("Fp", "AF", "F", "P", "PO", "O")
# Channel names of the covariance files of batches 11 and 12, in the order of the files.
LEE2019_MI_CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8",
    "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10",
    "FC3", "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz", "CP4", "P1", "P2", "POz", "FT9", "FTT9h", "TTP7h",
    "TP7", "TPP9h", "FT10", "FTT10h", "TPP8h", "TP8", "TPP10h", "F9", "F10", "AF7", "AF3", "AF4", "AF8",
    "PO3", "PO4",
)
CHO2017_CHANNELS = (
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1", "C1", "C3", "C5", "T7", "TP7",
    "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7", "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz",
    "Fpz", "Fp2", "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4", "FC2", "FCz", "Cz",
    "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2", "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
)
# Name of a 10-10 electrode: row letters, then a number or "z" (no half positions such as FTT9h).
NAME_PATTERN = re.compile(r"^([A-Za-z]+?)(\d+|z)$")


def row_and_column(name: str) -> tuple[str, str] | None:
    """Row letters and column (number or ``z``) of a 10-10 name, or None for another name."""
    match = NAME_PATTERN.match(name)
    if match is None:
        return None
    return match.group(1), match.group(2)


def column_order(column: str) -> float:
    """Position from left to right: odd numbers (left) from the largest, then z, then even numbers."""
    if column == "z":
        return 0.0
    number = int(column)
    if number % 2 == 1:
        return -float(number)
    return float(number)


def candidates(first=LEE2019_MI_CHANNELS, second=CHO2017_CHANNELS, rows=CANDIDATE_ROWS) -> list[str]:
    """Names of both lists in the rows ``rows``, sorted by row and then from left to right."""
    common = [name for name in first if name in second]
    kept = []
    for name in common:
        parts = row_and_column(name)
        if parts is None or parts[0] not in rows:
            continue
        kept.append(name)

    def key(name):
        row, column = row_and_column(name)
        return rows.index(row), column_order(column)

    return sorted(kept, key=key)


def positions(names, montage: str = MONTAGE) -> dict:
    """Head positions (metres) of ``names`` in the template montage of MNE."""
    import mne

    template = mne.channels.make_standard_montage(montage)
    all_positions = template.get_positions()["ch_pos"]
    missing = [name for name in names if name not in all_positions]
    if missing:
        raise ValueError(f"the montage {montage} has no position for {missing}")
    return {name: np.asarray(all_positions[name], dtype=float) for name in names}


def nearest_distances(names, reference=datasets.SENSORIMOTOR20, montage: str = MONTAGE) -> dict:
    """For each name: (distance in metres to the nearest electrode of ``reference``, that electrode)."""
    all_names = list(names) + list(reference)
    found = positions(all_names, montage)
    result = {}
    for name in names:
        distances = []
        for other in reference:
            offset = found[name] - found[other]
            distance = float(np.linalg.norm(offset))
            distances.append(distance)
        nearest = int(np.argmin(distances))
        result[name] = (distances[nearest], reference[nearest])
    return result


def select(size: int = CONTROL_SIZE, montage: str = MONTAGE) -> tuple[str, ...]:
    """The control montage: the ``size`` candidates farthest from the sensorimotor electrodes."""
    names = candidates()
    distances = nearest_distances(names, montage=montage)
    by_distance = sorted(names, key=lambda name: -distances[name][0])
    kept = set(by_distance[:size])
    return tuple(name for name in names if name in kept)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--montage", default=MONTAGE)
    options = parser.parse_args(arguments)
    names = candidates()
    distances = nearest_distances(names, montage=options.montage)
    kept = select(montage=options.montage)
    for name in sorted(names, key=lambda item: distances[item][0]):
        distance, nearest = distances[name]
        millimetres = 1000 * distance
        status = "kept" if name in kept else "removed"
        print(f"{name:>4} {millimetres:6.1f} mm, nearest {nearest:>4}: {status}")
    print("control montage:", ", ".join(kept))


if __name__ == "__main__":
    main()
