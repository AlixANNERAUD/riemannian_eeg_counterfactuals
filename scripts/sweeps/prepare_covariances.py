"""Download BNCI2014_001, or compute the covariances of its 9 subjects into one file.

Two separate steps, because the compute nodes may have no Internet access:

1. ``--download-only`` (login node): MOABB downloads the raw files, no processing.
2. without it (compute node): same loading as notebook 06 (7-35 Hz
   `FilterBankMotorImagery`, left hand and right hand, one subject at a time),
   then one sample covariance per trial (`compute_covariances`, in µV²).

Set ``MNE_DATA`` to choose where MOABB stores the raw files.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

from scripts.sweeps.common import DEFAULT_COVARIANCES, EVENTS, FILTER_BAND
from scripts.sweeps.tasks import SUBJECTS


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", default=DEFAULT_COVARIANCES)
    options = parser.parse_args(arguments)

    import mne
    from moabb.datasets import BNCI2014_001

    mne.set_log_level("WARNING")
    warnings.filterwarnings("ignore", message="Montage name 'standard_1005'")
    dataset = BNCI2014_001()
    if options.download_only:
        for subject in SUBJECTS:
            dataset.data_path(subject)
            print(f"subject {subject} downloaded")
        return

    from utilities.covariances import compute_covariances
    from utilities.preprocessing import load_motor_imagery_epochs

    blocks = {"covariances": [], "labels": [], "subjects": [], "sessions": [], "runs": []}
    channel_names = None
    for subject in SUBJECTS:
        epochs, labels, metadata = load_motor_imagery_epochs(
            dataset, subjects=[subject], filters=[FILTER_BAND], events=EVENTS
        )
        if channel_names is None:
            channel_names = list(epochs.ch_names)
        elif list(epochs.ch_names) != channel_names:
            raise RuntimeError(f"subject {subject} has different channels")
        blocks["covariances"].append(compute_covariances(epochs.get_data()))
        # Fixed-width strings: object arrays would need pickle to be read back.
        blocks["labels"].append(np.asarray(labels, dtype=str))
        blocks["subjects"].append(np.full(len(labels), subject))
        blocks["sessions"].append(np.asarray(metadata["session"].astype(str), dtype=str))
        blocks["runs"].append(np.asarray(metadata["run"].astype(str), dtype=str))
        print(f"subject {subject}: {len(labels)} trials")
        del epochs

    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        channel_names=np.asarray(channel_names, dtype=str),
        **{name: np.concatenate(values) for name, values in blocks.items()},
    )
    print(f"written {output}")


if __name__ == "__main__":
    main()
