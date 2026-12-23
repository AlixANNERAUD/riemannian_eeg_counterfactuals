"""Figure of the causal alignment job of batch 7 (French labels).

Reads ``results/sweeps/causal_alignment_summary.csv`` and writes one PNG
file: the balanced accuracy of each alignment of the second session, for
the SPDNet and the MDM, with the reference rows. Each alignment is scored
on the trials that it evaluates: all 144 trials, except the block
alignments of N trials (trials N + 1 to 144). The whiskers are one
unpaired standard error over the 9 subject means (standard deviation / 3).
They do not measure the difference with the offline row. The paired
standard errors of that difference are in the summary file
(``*_difference_with_offline_standard_error``).

Usage, from the repository root::

    python -m scripts.sweeps.causal_alignment_figure
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.figure_tools import (
    ALIGNMENT_SERIES, CLASSIFIERS, FIGURES, REPORT_DPI, RESULTS, TEXT_PRIMARY, TEXT_SECONDARY, dot_whiskers,
    parse_paths, style_axis, title_and_note, top_legend, write_figure,
)

DEFAULT_SUMMARY = RESULTS / "causal_alignment_summary.csv"
DEFAULT_OUTPUT = FIGURES / "25-alignement-causal-entre-sujets.png"

# Rows from top to bottom: (alignment, French label). None marks a gap between groups.
ROWS = [
    ("none", "aucun alignement"),
    ("offline_session_two", "session 2 entière (hors ligne, non causal)"),
    ("session_one_mean", "session 1 seule"),
    None,
    ("block_5", "bloc : 5 premiers essais"),
    ("block_10", "bloc : 10 premiers essais"),
    ("block_20", "bloc : 20 premiers essais"),
    ("block_40", "bloc : 40 premiers essais"),
    None,
    ("incremental_identity", "incrémental, départ identité"),
    ("incremental_session_one_weight_10", "incrémental, départ session 1 (poids 10)"),
    ("incremental_session_one_weight_144", "incrémental, départ session 1 (poids 144)"),
    ("forgetting_0.05_identity", "oubli w = 0,05, départ identité"),
    ("forgetting_0.1_identity", "oubli w = 0,1, départ identité"),
    ("forgetting_0.05_session_one", "oubli w = 0,05, départ session 1"),
    ("forgetting_0.1_session_one", "oubli w = 0,1, départ session 1"),
]
# Model trainings of each series of `ALIGNMENT_SERIES`: the first one gives the dots of the aligned
# rows, the second one the dot of the "none" row.
TRAININGS = (("recentred", "raw"), ("rotated", None), ("within_recentred", "within"))


def own_trials(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows scored on the trials that each alignment evaluates (block N: start N, others: start 0)."""
    return summary[summary["first_evaluated_trial"] == summary["block_size"]]


def make_figure(summary: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = own_trials(summary).set_index(["model_training", "alignment"])
    positions = []
    labels = []
    y = 0.0
    for row in ROWS:
        if row is None:
            y += 0.6
            continue
        positions.append((row[0], y))
        labels.append(row[1])
        y += 1.0
    offsets = np.linspace(-0.22, 0.22, len(TRAININGS))

    figure, axes = plt.subplots(1, 2, figsize=(12, 7.5), sharey=True)
    for axis, (classifier, title) in zip(axes, CLASSIFIERS):
        column = f"{classifier}_balanced_accuracy"
        for trainings, (_, label, colour), offset in zip(TRAININGS, ALIGNMENT_SERIES, offsets):
            xs, ys, errors = [], [], []
            for alignment, row_y in positions:
                training = trainings[1] if alignment == "none" else trainings[0]
                if training is None or (training, alignment) not in table.index:
                    continue
                values = table.loc[(training, alignment)]
                xs.append(100 * values[column])
                errors.append(100 * values[f"{column}_subject_std"] / np.sqrt(values["subjects"]))
                ys.append(row_y + offset)
            dot_whiskers(axis, xs, ys, errors, colour, label)
        axis.set_title(title, color=TEXT_PRIMARY, fontsize=13, loc="left")
        axis.set_xlabel("précision équilibrée moyenne sur 9 sujets (%)", color=TEXT_SECONDARY)
        axis.axvline(50, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        style_axis(axis)
    axes[0].set_yticks([row_y for _, row_y in positions], labels, color=TEXT_PRIMARY)
    axes[0].invert_yaxis()
    top_legend(figure, axes[0])
    note = ("Ligne « aucun alignement » : bleu = modèle entre sujets sans alignement, vert = modèle intra-sujet "
            "sans alignement. Blocs de N essais : évalués sur les essais N + 1 à 144, les autres sur les 144 "
            "essais.\nMoustaches : erreur type non appariée sur les 9 sujets (elle ne mesure pas l'écart avec "
            "« session 2 entière »). Seule la ligne « session 2 entière » utilise des essais futurs ; "
            "aucune variante n'utilise les étiquettes de la session 2.")
    title = "Alignement causal de la session 2 du sujet testé (3 graines, test sur la session 2)"
    title_and_note(figure, title, 1.04, note, -0.04)
    write_figure(figure, output, dpi=REPORT_DPI)


def main(arguments=None) -> None:
    options = parse_paths(__doc__, arguments, summary=DEFAULT_SUMMARY, output=DEFAULT_OUTPUT)
    make_figure(pd.read_csv(options.summary), options.output)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
