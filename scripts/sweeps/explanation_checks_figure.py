"""Figure of batch 15: plausibility of the counterfactuals, from the trial to the typical margin.

Usage, from the repository root::

    python -m scripts.sweeps.explanation_checks_figure [--results-directory results/sweeps] \
        [--output-directory figures]

One PNG file with French labels, ``41-plausibilite-contrefactuels.png``. One
panel for each model and dataset. A path joins three means over the subjects:
the original trial, the counterfactual on the boundary and the counterfactual
at the typical margin of the target class (``explanation_checks_comparisons.csv``).
``plausibility_figure`` also draws the English figure of the memo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.sweeps.explanation_checks_summary import DATASETS, INSIDE_SHARE, LIKE_TARGET_MARGIN
from scripts.sweeps.figure_tools import MODEL_NAMES, TEXT_SECONDARY, save, start_batch_figures

COLOURS = {"gradient_rank1": "#2563eb", "gradient_rank3": "#f47230", "reference": "#00897b"}
MARKERS = {"original": "o", "boundary": "s", "typical": "D"}
FRENCH = {
    "gradient_rank1": "gradient, rang 1", "gradient_rank3": "gradient, rang 3",
    "reference": "géodésique vers la moyenne", "original": "essai de départ",
    "boundary": "sur la frontière", "typical": "à la marge typique",
    "x": "Voisins de la classe cible\n(écart aux vrais essais de cette classe)",
    "y": "Part dans le nuage\nde la classe cible",
}
ENGLISH = {
    "gradient_rank1": "gradient, rank 1", "gradient_rank3": "gradient, rank 3",
    "reference": "geodesic to the class mean", "original": "original trial",
    "boundary": "on the boundary", "typical": "at the typical margin",
    "x": "Neighbours of the target class\n(difference from its real trials)",
    "y": "Share inside the data\nof the target class",
}


def path_points(comparisons: pd.DataFrame, dataset: str, model: str, direction: str) -> pd.DataFrame:
    """Mean of the two plausibility measures at the original trial and at the two stops."""
    selected = comparisons[(comparisons["check"] == "plausibility") & (comparisons["dataset"] == dataset)
                           & (comparisons["model"] == model)
                           & comparisons["direction"].isin(["original", direction])]
    stops = selected["stop"].fillna("original")
    means = selected.assign(stop=stops).pivot(index="stop", columns="measure", values="mean")
    return means.loc[list(MARKERS)]


def plausibility_figure(comparisons: pd.DataFrame, labels: dict, size: tuple):
    """Grid of panels, one row for each model and one column for each dataset."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(MODEL_NAMES), len(DATASETS), figsize=size, sharex=True, sharey=True)
    for row, (model, model_name) in zip(axes, MODEL_NAMES.items()):
        for axis, dataset in zip(row, DATASETS):
            axis.axhline(INSIDE_SHARE, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            axis.axvline(LIKE_TARGET_MARGIN, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            for direction, colour in COLOURS.items():
                points = path_points(comparisons, dataset, model, direction)
                xs = points["target_neighbour_difference"]
                ys = points["inside_share"]
                axis.plot(xs, ys, color=colour, linewidth=1.5)
                for stop, marker in MARKERS.items():
                    face = "white" if stop == "original" else colour
                    edge = TEXT_SECONDARY if stop == "original" else "white"
                    axis.plot(xs[stop], ys[stop], marker=marker, markersize=6, color=face,
                              markeredgecolor=edge, markeredgewidth=0.8, zorder=3)
            axis.set_title(f"{model_name}, {dataset}")
            axis.grid(color="#eeeeee", linewidth=0.6)
            axis.set_axisbelow(True)
    figure.supxlabel(labels["x"], fontsize="medium")
    figure.supylabel(labels["y"], fontsize="medium", ha="center")
    handles = [plt.Line2D([], [], color=colour, linewidth=1.5, label=labels[direction])
               for direction, colour in COLOURS.items()]
    for stop, marker in MARKERS.items():
        face = "white" if stop == "original" else TEXT_SECONDARY
        handle = plt.Line2D([], [], linestyle="", marker=marker, color=face, markersize=6,
                            markeredgecolor=TEXT_SECONDARY, label=labels[stop])
        handles.append(handle)
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0),
                  frameon=False, fontsize="small", columnspacing=1.2, handletextpad=0.5)
    figure.tight_layout()
    return figure


def main(arguments=None) -> None:
    options = start_batch_figures(__doc__, arguments)
    comparisons = pd.read_csv(options.results_directory / "explanation_checks_comparisons.csv")
    figure = plausibility_figure(comparisons, FRENCH, (9.6, 6.0))
    note = ("Moyennes des sujets. Le trajet relie l'essai de départ, le contrefactuel sur la frontière et le "
            "contrefactuel à la marge typique de la classe cible.\nTirets : seuils fixés avant le calcul (0,85 et "
            "−0,10). Les intervalles à 95 % sont dans explanation_checks_comparisons.csv.")
    path = options.output_directory / "41-plausibilite-contrefactuels.png"
    save(figure, path, "Plausibilité : de l'essai au contrefactuel", note, note_height=-0.06)


if __name__ == "__main__":
    main()
