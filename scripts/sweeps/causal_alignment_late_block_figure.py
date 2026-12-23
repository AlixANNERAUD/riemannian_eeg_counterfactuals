"""Figure of the late block job of batch 10 (French labels).

Reads ``results/sweeps/causal_alignment_late_block_comparisons.csv`` and
``results/sweeps/causal_alignment_late_block_drift.csv`` and writes one PNG
file with three rows of panels and one column per classifier (SPDNet, MDM):

- top: paired difference of the balanced accuracy on the trials 81 to 144
  between the fixed block of the trials 41 to 80, the fixed block of the
  trials 1 to 40 and the window of 40 trials;
- middle: change of the balanced accuracy from the trials 81 to 112 to the
  trials 113 to 144, for the two fixed blocks, the window of 40 trials and the
  incremental mean;
- bottom: change of the difference between each fixed block and the window of
  40 trials, between the same two halves.

A dot is the mean over the 9 subjects of the paired differences (each subject:
mean over the 3 network seeds). A whisker is the 95 % interval of that mean
(Student quantile with 8 degrees of freedom).

Usage, from the repository root::

    python -m scripts.sweeps.causal_alignment_late_block_figure
"""

from __future__ import annotations

import textwrap

import pandas as pd

from scripts.sweeps.figure_tools import (
    CLASSIFIERS, FIGURES, REPORT_DPI, RESULTS, TEXT_PRIMARY, TEXT_SECONDARY, interval_panel, parse_paths,
    title_and_note, top_legend, write_figure,
)

DEFAULT_COMPARISONS = RESULTS / "causal_alignment_late_block_comparisons.csv"
DEFAULT_DRIFT = RESULTS / "causal_alignment_late_block_drift.csv"
DEFAULT_OUTPUT = FIGURES / "28-bloc-fixe-tardif-alignement-causal.png"

LATE_BLOCK = "block_40_from_40"
FIRST_BLOCK = "block_40"
WINDOW = "window_40"
INCREMENTAL = "incremental_identity"

# Panel rows from top to bottom: (source, French title, [(key, French label), ...]).
# A key is (alignment, reference) for the comparisons and (statistic, alignment) for the drift table.
PANELS = [
    ("comparisons", "écart sur les essais 81 à 144",
     [((LATE_BLOCK, WINDOW), "bloc 41-80 − fenêtre de 40 essais"),
      ((FIRST_BLOCK, WINDOW), "bloc 1-40 − fenêtre de 40 essais"),
      ((LATE_BLOCK, FIRST_BLOCK), "bloc 41-80 − bloc 1-40")]),
    ("drift", "variation de la précision des essais 81-112 aux essais 113-144",
     [(("half_change", FIRST_BLOCK), "bloc 1-40"),
      (("half_change", LATE_BLOCK), "bloc 41-80"),
      (("half_change", WINDOW), "fenêtre de 40 essais"),
      (("half_change", INCREMENTAL), "moyenne incrémentale")]),
    ("drift", "variation de l'écart avec la fenêtre de 40 essais",
     [(("gap_change", FIRST_BLOCK), "bloc 1-40 − fenêtre"),
      (("gap_change", LATE_BLOCK), "bloc 41-80 − fenêtre")]),
]


def interval_tables(comparisons: pd.DataFrame, drift: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tables indexed by (model, classifier, key), where the key is the one of `PANELS`."""
    comparison_index = comparisons.set_index(["model_training", "classifier", "alignment", "reference"])
    drift_index = drift.set_index(["model_training", "classifier", "statistic", "alignment"])
    return {"comparisons": comparison_index, "drift": drift_index}


def draw_figure(comparisons: pd.DataFrame, drift: pd.DataFrame):
    """Figure with one panel per row of `PANELS` and per classifier."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tables = interval_tables(comparisons, drift)
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), sharex="row",
                                gridspec_kw={"height_ratios": [3, 4, 2.5]})
    for row_axes, (source, row_title, rows) in zip(axes, PANELS):
        for axis, (classifier, classifier_title) in zip(row_axes, CLASSIFIERS):
            interval_panel(axis, tables[source], classifier, rows)
            wrapped_row_title = textwrap.fill(row_title, 48)
            title = f"{classifier_title} : {wrapped_row_title}"
            axis.set_title(title, color=TEXT_PRIMARY, fontsize=10.5, loc="left")
        row_axes[1].tick_params(labelleft=False)
        for axis in row_axes:
            axis.set_xlabel("points de précision équilibrée", color=TEXT_SECONDARY)
    top_legend(figure, axes[0][0])
    note = ("Point : moyenne sur 9 sujets de l'écart apparié (moyenne des 3 graines de chaque sujet). "
            "Moustaches : intervalle à 95 % de cette moyenne (loi de Student à 8 degrés de liberté), "
            "sans correction du nombre de comparaisons. "
            "Le bloc 41-80 est la moyenne riemannienne des essais 41 à 80, appliquée à partir de "
            "l'essai 81. Le bloc 1-40 est celui du lot 7. "
            "Aucun n'utilise une étiquette de la session 2 ni un essai à partir de l'essai 81. "
            "Une moitié contient 32 essais. "
            "Un bloc fixe qui vieillit donne une variation négative de l'écart avec la fenêtre "
            "(ligne du bas).")
    title_and_note(figure, "Bloc fixe pris plus tard dans la session 2 (essais 81 à 144, 3 graines)", 1.03,
                   textwrap.fill(note, 150), -0.02)
    return figure


def main(arguments=None) -> None:
    options = parse_paths(__doc__, arguments, comparisons=DEFAULT_COMPARISONS, drift=DEFAULT_DRIFT,
                          output=DEFAULT_OUTPUT)
    figure = draw_figure(pd.read_csv(options.comparisons), pd.read_csv(options.drift))
    write_figure(figure, options.output, dpi=REPORT_DPI)
    print(f"written {options.output}")


if __name__ == "__main__":
    main()
