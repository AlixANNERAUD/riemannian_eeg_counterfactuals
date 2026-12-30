"""Figure of batch 16: share of the counterfactuals inside the data, gradient and mixed direction.

Usage, from the repository root::

    python -m scripts.sweeps.mixed_directions_figure [--results-directory results/sweeps] \
        [--output-directory figures]

One PNG file with French labels, ``42-direction-mixte.png``. One panel for each
model and dataset, one pair of points for each rank and stop: mean over the
subjects and 95 % interval of ``inside_share``
(``mixed_directions_comparisons.csv``). ``mixed_directions_figure`` also draws
the English figure of the memo.
"""

from __future__ import annotations

import pandas as pd

from scripts.sweeps.explanation_checks_summary import DATASETS, INSIDE_SHARE
from scripts.sweeps.figure_tools import MODEL_NAMES, TEXT_SECONDARY, save, start_batch_figures
from scripts.sweeps.mixed_directions_summary import RANKS, STOPS

SERIES = {"gradient": ("#2563eb", "o", -0.13), "mixed": ("#c2188b", "D", 0.13)}
FRENCH = {
    "gradient": "gradient", "mixed": "direction mixte (gradient et géodésique)",
    "rank1": "rang 1", "rank3": "rang 3", "boundary": "frontière", "typical": "typique",
    "y": "Part dans le nuage\nde la classe cible",
}
ENGLISH = {
    "gradient": "gradient", "mixed": "mixed direction (gradient and geodesic)",
    "rank1": "rank 1", "rank3": "rank 3", "boundary": "boundary", "typical": "typical",
    "y": "Share inside the data\nof the target class",
}


def mixed_directions_figure(comparisons: pd.DataFrame, labels: dict, size: tuple):
    """Grid of panels, one row for each model and one column for each dataset."""
    import matplotlib.pyplot as plt

    shares = comparisons[(comparisons["check"] == "value") & (comparisons["measure"] == "inside_share")]
    shares = shares.set_index(["dataset", "model", "direction", "stop"])
    groups = [(rank, stop) for rank in RANKS for stop in STOPS]
    ticks = [f"{labels[rank]}\n{labels[stop]}" for rank, stop in groups]
    figure, axes = plt.subplots(len(MODEL_NAMES), len(DATASETS), figsize=size, sharex=True, sharey=True)
    for row, (model, model_name) in zip(axes, MODEL_NAMES.items()):
        for axis, dataset in zip(row, DATASETS):
            axis.axhline(INSIDE_SHARE, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            for name, (colour, marker, offset) in SERIES.items():
                for position, (rank, stop) in enumerate(groups):
                    share = shares.loc[(dataset, model, f"{name}_{rank}", stop)]
                    x = position + offset
                    axis.plot([x, x], [share["lower_95"], share["upper_95"]], color=colour, linewidth=1.5)
                    axis.plot(x, share["mean"], marker=marker, markersize=5, color=colour,
                              markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            axis.set_xticks(range(len(groups)), ticks, fontsize="small")
            axis.set_title(f"{model_name}, {dataset}")
            axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
            axis.set_axisbelow(True)
    figure.supylabel(labels["y"], fontsize="medium", ha="center")
    handles = [plt.Line2D([], [], color=colour, marker=marker, markersize=5, markeredgecolor="white",
                          linewidth=1.5, label=labels[name])
               for name, (colour, marker, _) in SERIES.items()]
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0),
                  frameon=False, fontsize="small")
    figure.tight_layout()
    return figure


def main(arguments=None) -> None:
    options = start_batch_figures(__doc__, arguments)
    comparisons = pd.read_csv(options.results_directory / "mixed_directions_comparisons.csv")
    figure = mixed_directions_figure(comparisons, FRENCH, (9.6, 5.6))
    note = ("Moyennes des sujets et intervalles à 95 %. Tirets : seuil fixé avant le calcul (0,85). "
            "BNCI2014_001 a servi à choisir la direction : seuls Lee2019_MI et Cho2017 la confirment.\n"
            "Les recherches qui échouent ne sont pas comptées (mixed_directions_comparisons.csv).")
    path = options.output_directory / "42-direction-mixte.png"
    save(figure, path, "Contrefactuels dans le nuage : gradient et direction mixte", note, note_height=-0.06)


if __name__ == "__main__":
    main()
