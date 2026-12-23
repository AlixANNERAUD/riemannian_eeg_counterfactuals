"""Figure of the sliding window job of batch 9 (French labels).

Reads ``results/sweeps/causal_alignment_window_comparisons.csv`` and writes
one PNG file: the paired difference of the balanced accuracy of the sliding
windows (W = 20, 40, 80 trials) with the fixed block of the first 40 trials
and with the incremental mean, on the trials 41 to 144, for the SPDNet and
the MDM. A dot is the mean over the 9 subjects of the paired differences
(each subject: mean over the 3 network seeds). A whisker is the 95 %
interval of that mean (Student quantile with 8 degrees of freedom). The
bottom row also shows the difference between the block and the incremental
mean, which is the difference of batch 7 that the windows try to explain.

Usage, from the repository root::

    python -m scripts.sweeps.causal_alignment_window_figure
"""

from __future__ import annotations

import textwrap

import pandas as pd

from scripts.sweeps.figure_tools import (
    CLASSIFIERS, FIGURES, REPORT_DPI, RESULTS, TEXT_PRIMARY, TEXT_SECONDARY, interval_panel, parse_paths,
    title_and_note, top_legend, write_figure,
)

DEFAULT_COMPARISONS = RESULTS / "causal_alignment_window_comparisons.csv"
DEFAULT_OUTPUT = FIGURES / "27-fenetre-glissante-alignement-causal.png"

# Panel rows from top to bottom: (reference, French title, [(alignment, French label), ...]).
PANELS = [
    ("block_40", "écart avec le bloc fixe de 40 essais",
     [("window_20", "fenêtre de 20 essais"), ("window_40", "fenêtre de 40 essais"),
      ("window_80", "fenêtre de 80 essais")]),
    ("incremental_identity", "écart avec la moyenne incrémentale",
     [("window_20", "fenêtre de 20 essais"), ("window_40", "fenêtre de 40 essais"),
      ("window_80", "fenêtre de 80 essais"), ("block_40", "bloc fixe de 40 essais (lot 7)")]),
]


def draw_figure(comparisons: pd.DataFrame):
    """Figure with one panel per reference (rows) and classifier (columns)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = comparisons.set_index(["model_training", "classifier", "alignment", "reference"])
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 4]})
    for row_axes, (reference, row_title, rows) in zip(axes, PANELS):
        keyed_rows = [((alignment, reference), label) for alignment, label in rows]
        for axis, (classifier, classifier_title) in zip(row_axes, CLASSIFIERS):
            interval_panel(axis, table, classifier, keyed_rows)
            axis.set_title(f"{classifier_title} : {row_title}", color=TEXT_PRIMARY, fontsize=11, loc="left")
        row_axes[1].tick_params(labelleft=False)
    for axis in axes[1]:
        axis.set_xlabel("écart apparié de précision équilibrée (points)", color=TEXT_SECONDARY)
    top_legend(figure, axes[0][0])
    note = ("Point : moyenne sur 9 sujets de l'écart apparié (moyenne des 3 graines de chaque sujet). "
            "Moustaches : intervalle à 95 % de cette moyenne (loi de Student à 8 degrés de liberté). "
            "Les fenêtres n'utilisent que les essais passés de la session 2, sans étiquette. "
            "La fenêtre de 40 essais a le nombre d'essais du bloc. La fenêtre de 80 essais utilise les mêmes "
            "essais que la moyenne incrémentale jusqu'à l'essai 81 (moyenne de Karcher contre récurrence "
            "géodésique). La moyenne incrémentale part de l'identité. "
            "La ligne « bloc fixe » est le résultat du lot 7.")
    title = "Fenêtre glissante contre bloc fixe et moyenne incrémentale (essais 41 à 144, 3 graines)"
    title_and_note(figure, title, 1.04, textwrap.fill(note, 150), -0.03)
    return figure


def main(arguments=None) -> None:
    options = parse_paths(__doc__, arguments, comparisons=DEFAULT_COMPARISONS, output=DEFAULT_OUTPUT)
    figure = draw_figure(pd.read_csv(options.comparisons))
    write_figure(figure, options.output, dpi=REPORT_DPI)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
