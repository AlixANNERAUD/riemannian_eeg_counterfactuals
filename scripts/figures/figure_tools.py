"""Command line, style, output and reference trials shared by the figure scripts.

The import of this module adds the repository root to the module path, so that the scripts can import
`utilities`. The text colours and `french` are those of the figure scripts of the sweeps.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from scripts.sweeps.figure_tools import GRID, TEXT_PRIMARY, TEXT_SECONDARY, french

# Data and models of figures 11 to 14 and 16 to 18, as in notebooks 05, 07 and 09.
SUBJECT_ID = 1
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
SPLIT_SEED = 0
SPDNET_SEED = 42
TRIALS_PER_CLASS = 2
CLASS_NAMES = {"left_hand": "main gauche", "right_hand": "main droite"}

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


def load_reference_trials():
    """Split covariances of the reference subject, the MDM and the trials that the figures show.

    `chosen` holds the first `TRIALS_PER_CLASS` correct test trials of each class. `example` is the
    first of them.
    """
    from moabb.datasets import BNCI2014_001
    from pyriemann.classification import MDM

    from utilities.covariances import compute_covariances
    from utilities.preprocessing import load_motor_imagery_epochs, split_stratified

    epochs, labels, _ = load_motor_imagery_epochs(
        BNCI2014_001(), subjects=[SUBJECT_ID], filters=[FILTER_BAND], events=EVENTS)
    info = epochs.info.copy()
    channel_names = list(epochs.ch_names)
    covariances = compute_covariances(epochs.get_data())
    del epochs
    train_index, test_index = split_stratified(labels, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    X_train, X_test = covariances[train_index], covariances[test_index]
    y_train, y_test = labels[train_index], labels[test_index]
    mdm = MDM(metric="riemann").fit(X_train, y_train)
    prediction = mdm.predict(X_test)
    correct = np.flatnonzero(prediction == y_test)
    chosen = []
    for class_name in mdm.classes_:
        chosen.extend([index for index in correct if prediction[index] == class_name][:TRIALS_PER_CLASS])
    return SimpleNamespace(
        info=info, channel_names=channel_names, X_train=X_train, X_test=X_test, y_train=y_train,
        y_test=y_test, mdm=mdm, prediction=prediction, chosen=chosen, example=chosen[0])


def train_reference_spdnet(trials):
    """SPDNet of the reference trials, its test predictions and the trial that its figures show.

    The trial is `trials.example` if the network classifies it correctly, else the first correct trial.
    """
    from sklearn.preprocessing import LabelEncoder

    from utilities.classification.spdnet import build_spdnet, train_spdnet
    from utilities.spdnet_counterfactuals import freeze_spdnet_float64, spdnet_logits

    encoder = LabelEncoder().fit(trials.y_train)
    spdnet = build_spdnet(input_dim=trials.X_train.shape[1], n_outputs=2, seed=SPDNET_SEED)
    spdnet, _, seconds = train_spdnet(spdnet, trials.X_train, encoder.transform(trials.y_train),
                                      seed=SPDNET_SEED, device="cpu")
    network = freeze_spdnet_float64(spdnet)
    prediction = spdnet_logits(network, trials.X_test).argmax(axis=1)
    correct = np.flatnonzero(prediction == encoder.transform(trials.y_test))
    example = trials.example if trials.example in correct else int(correct[0])
    return SimpleNamespace(
        encoder=encoder, network=network, prediction=prediction, example=example, seconds=seconds)
