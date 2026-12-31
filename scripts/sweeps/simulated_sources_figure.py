"""Figure of batch 18: the simulated sources, the maps of the two models and the exact counterfactual.

Usage, from the repository root::

    python -m scripts.sweeps.simulated_sources_figure [--results-directory results/sweeps] \
        [--output-directory figures]

One PNG file with French labels, ``44-source-simulee.png``. The first row of
maps has the potential of the simulated source. The next rows have the pattern
energy of the strongest component of the gradient, divided by the uniform
energy, for each model (contrast of 3 dB, means over the subjects and draws).
The two panels on the right have one point per subject, with the mean and its
95 % interval: the share of the trials where the map identifies the site, and
the cosine between the direction and the exact counterfactual.
``simulated_sources_figure`` also draws the English figure of the memo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.electrode_map_figures import montage_info
from scripts.sweeps.figure_tools import (GRID, MODEL_COLOURS, MODEL_NAMES, TEXT_PRIMARY, TEXT_SECONDARY,
                                         mean_marker, start_batch_figures, write_figure)
from scripts.sweeps.simulated_sources import SITES, source_patterns
from scripts.sweeps.simulated_sources_summary import (ALL_SITES, PRIMARY_COMPONENT, PRIMARY_CONTRAST,
                                                      PRIMARY_STOP)

PLACE_ROWS = ("pattern_1", "filter_1", "pattern_random")
COUNTERFACTUAL_ROWS = ("gradient_rank1", "gradient_rank3", "gradient", "reference", "random_rank1")
FRENCH = {
    "truth": "Source simulée", "potential": "Potentiel", "energy": "Énergie / uniforme",
    "identified": "Site retrouvé (part des essais)", "truth_cosine": "Cosinus avec le vrai contrefactuel",
    "pattern_1": "motif", "filter_1": "filtre", "pattern_random": "motif d'un\naxe au hasard",
    "gradient_rank1": "rang 1", "gradient_rank3": "rang 3", "gradient": "gradient\ncomplet",
    "reference": "géodésique", "random_rank1": "axe au\nhasard",
}
ENGLISH = {
    "truth": "Simulated source", "potential": "Potential", "energy": "Energy / uniform",
    "identified": "Site identified (share of trials)", "truth_cosine": "Cosine with the exact counterfactual",
    "pattern_1": "pattern", "filter_1": "filter", "pattern_random": "pattern of a\nrandom axis",
    "gradient_rank1": "rank 1", "gradient_rank3": "rank 3", "gradient": "full\ngradient",
    "reference": "geodesic", "random_rank1": "random\naxis",
}


def mean_energies(directory: Path) -> tuple[list[str], dict]:
    """Electrode names, and the mean pattern energy divided by the uniform energy for each (model, site)."""
    table = pd.read_csv(directory / "simulated_sources_maps.csv.gz", dtype={"component": str})
    columns = [name for name in table if name.startswith("energy_")]
    chosen = (table["contrast_db"] == PRIMARY_CONTRAST) & (table["component"] == PRIMARY_COMPONENT)
    chosen &= table["map"] == "pattern"
    means = table[chosen].groupby(["model", "site"])[columns].mean()
    names = [name.removeprefix("energy_") for name in columns]
    return names, {key: len(names) * row.to_numpy() for key, row in means.iterrows()}


def subject_panel(axis, subjects: pd.DataFrame, measure: str, rows: tuple, labels: dict,
                  font_size: float) -> None:
    """One point per subject for each row and model, with the mean and its 95 % interval."""
    selected = subjects[subjects["measure"] == measure]
    for position, row in enumerate(rows):
        of_row = selected[selected["direction"] == row]
        for model, shift in zip(MODEL_NAMES, (-0.2, 0.2)):
            values = of_row[of_row["model"] == model]["value"]
            offsets = np.linspace(-0.13, 0.01, len(values))
            axis.scatter(position + shift + offsets, values, s=9, color=MODEL_COLOURS[model], alpha=0.65,
                         linewidths=0, label=MODEL_NAMES[model] if position == 0 else None)
            mean_marker(axis, position + shift + 0.09, values)
    axis.set_xticks(range(len(rows)), [labels[row] for row in rows], fontsize=font_size - 1)
    axis.set_xlim(-0.5, len(rows) - 0.5)
    axis.set_ylim(0, 1.05)
    axis.set_title(labels[measure], fontsize=font_size, loc="left")
    axis.tick_params(axis="y", labelsize=font_size - 1)
    axis.tick_params(axis="both", length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)


def simulated_sources_figure(directory: Path, labels: dict, size: tuple, font_size: float):
    """Scalp maps (one column per site) and the two panels with the subject values."""
    import matplotlib.pyplot as plt
    import mne

    names, energies = mean_energies(directory)
    subjects = pd.read_csv(directory / "simulated_sources_subjects.csv")
    subjects = subjects[(subjects["contrast_db"] == PRIMARY_CONTRAST) & (subjects["site"] == ALL_SITES)]
    subjects = subjects[subjects["stop"].isna() | (subjects["stop"] == PRIMARY_STOP)]
    info = montage_info(names)
    rows = {"truth": labels["truth"], **MODEL_NAMES}
    maps = {("truth", site): pattern for site, pattern in zip(SITES, source_patterns(names))}
    maps.update(energies)
    figure = plt.figure(figsize=size)
    grid = figure.add_gridspec(1, 2, width_ratios=(1.45, 1), wspace=0.32)
    map_grid = grid[0].subgridspec(len(rows), len(SITES) + 1, width_ratios=(*[1] * len(SITES), 0.07),
                                   wspace=0.06, hspace=0.08)
    energy_bound = max(energy.max() for energy in energies.values())
    for row_index, (row, row_label) in enumerate(rows.items()):
        is_truth = row == "truth"
        limits = (-1, 1) if is_truth else (0, energy_bound)
        for column, site in enumerate(SITES):
            axis = figure.add_subplot(map_grid[row_index, column])
            ring = {"marker": "o", "markerfacecolor": "none", "markeredgecolor": TEXT_PRIMARY,
                    "markeredgewidth": 0.9, "markersize": font_size / 2}
            image, _ = mne.viz.plot_topomap(maps[row, site], info, axes=axis, show=False,
                                            cmap="RdBu_r" if is_truth else "Reds", vlim=limits, contours=0,
                                            sensors="k.", mask=np.isin(names, [site]), mask_params=ring,
                                            extrapolate="local")
            for line in axis.lines:
                if line.get_marker() == ".":
                    line.set_markersize(font_size / 4)
            if is_truth:
                axis.set_title(site, fontsize=font_size)
            if column == 0:
                axis.text(-0.15, 0.5, row_label, rotation=90, ha="center", va="center", fontsize=font_size,
                          fontweight="bold", color=TEXT_PRIMARY, transform=axis.transAxes)
        colour_bar = figure.colorbar(image, cax=figure.add_subplot(map_grid[row_index, len(SITES)]))
        colour_bar.outline.set_visible(False)
        colour_bar.ax.tick_params(labelsize=font_size - 1, length=2)
        colour_bar.set_label(labels["potential" if is_truth else "energy"], fontsize=font_size - 1)
    panels = grid[1].subgridspec(2, 1, hspace=0.45)
    axis = figure.add_subplot(panels[0])
    subject_panel(axis, subjects, "identified", PLACE_ROWS, labels, font_size)
    axis.legend(loc="lower left", fontsize=font_size - 1, frameon=False, markerscale=1.6, handletextpad=0.2)
    subject_panel(figure.add_subplot(panels[1]), subjects, "truth_cosine", COUNTERFACTUAL_ROWS, labels,
                  font_size)
    return figure


def main(arguments=None) -> None:
    options = start_batch_figures(__doc__, arguments)
    figure = simulated_sources_figure(options.results_directory, FRENCH, (12.5, 5.0), 9)
    note = ("Essais réels de BNCI2014_001 avec une source simulée ; la classe change sa puissance de 3 dB. "
            "Cartes des modèles : motif de la composante la plus forte du gradient, moyennes des 9 sujets ; "
            "cercle : électrode au-dessus de la source.\n"
            "À droite : un point par sujet (moyenne des 5 sites), moyenne et intervalle à 95 % en noir. "
            "Le vrai contrefactuel d'un essai est le même essai avec la puissance de l'autre classe.")
    figure.suptitle("Une source simulée dont on connaît la place : l'explication la retrouve-t-elle ?",
                    fontsize=11, fontweight="bold", color=TEXT_PRIMARY, y=0.99)
    figure.text(0.1, 0.02, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    path = options.output_directory / "44-source-simulee.png"
    write_figure(figure, path)
    print(path)


if __name__ == "__main__":
    main()
