"""Figure of batch 17: the maps of the three class pairs, one hand against the other hand or the feet.

Usage, from the repository root::

    python -m scripts.sweeps.class_pairs_figure [--results-directory results/sweeps] \
        [--output-directory figures]

One PNG file with French labels, ``43-mains-et-pieds.png``. The first row has
the power difference between the classes in the trials, without a model. The
next rows have the pattern energy of the components 1 to 3 of the gradient,
divided by the uniform energy, for each model. All the maps are means over the
9 subjects. The last column has one point per subject for the two measures of
the place, with the mean and its 95 % interval. ``class_pairs_figure`` also
draws the English figure of the memo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.class_pairs_summary import HANDS, LEFT_FEET, RIGHT_FEET
from scripts.sweeps.class_power_differences import PAIR_DATASETS, TABLE
from scripts.sweeps.electrode_map_figures import montage_info
from scripts.sweeps.explanation_checks_summary import PARTS, subject_maps, table_name
from scripts.sweeps.figure_tools import (GRID, MODEL_NAMES, TEXT_PRIMARY, TEXT_SECONDARY, mean_marker,
                                         start_batch_figures, write_figure)

LABELLED = ("C3", "Cz", "C4")
SUBJECT_COLOUR = "#2563eb"
FRENCH = {
    HANDS: "main gauche\n- main droite", RIGHT_FEET: "pieds\n- main droite",
    LEFT_FEET: "pieds\n- main gauche", "trials": "Essais, sans modèle",
    "difference": "Écart de puissance (dB)", "energy": "Énergie / uniforme",
    "follows": "suit\nla main", "midline": "va vers\nla ligne\nmédiane",
    "place": "Écart d'énergie,\npar sujet",
}
ENGLISH = {
    HANDS: "left hand\n- right hand", RIGHT_FEET: "feet\n- right hand", LEFT_FEET: "feet\n- left hand",
    "trials": "Trials, no model", "difference": "Power difference (dB)", "energy": "Energy / uniform",
    "follows": "follows\nthe hand", "midline": "goes to\nthe midline",
    "place": "Energy difference,\nby subject",
}


def mean_maps(directory: Path) -> tuple[list[str], dict]:
    """Electrode names, and one mean map for each row (``trials`` or a model) and pair."""
    differences = pd.read_csv(directory / TABLE)
    names = list(differences["electrode"].drop_duplicates())
    maps = {}
    for pair in PAIR_DATASETS:
        of_pair = differences[differences["dataset"] == pair]
        maps["trials", pair] = of_pair.groupby("electrode")["difference_db"].mean()[names].to_numpy()
        for model in MODEL_NAMES:
            table = subject_maps(pd.read_csv(directory / table_name(pair, model, PARTS["map"])))
            energies = table.xs(("weighted", "pattern"), level=(1, 2)).mean()
            maps[model, pair] = len(names) * energies[[f"energy_{name}" for name in names]].to_numpy()
    return names, maps


def place_values(subjects: pd.DataFrame, row: str) -> dict[str, pd.Series]:
    """The two measures of the place for each subject (README, section 27)."""
    component = "squared_difference" if row == "trials" else "weighted"
    selected = subjects[(subjects["model"] == row) & subjects["direction"].isin(("pattern", "power"))]
    values = selected.set_index(["measure", "dataset", "subject"])["value"]
    side = values.loc[f"left_minus_right_{component}"]
    midline = values.loc[f"midline_{component}"]
    return {"follows": side.loc[RIGHT_FEET] - side.loc[LEFT_FEET],
            "midline": (midline.loc[RIGHT_FEET] + midline.loc[LEFT_FEET]) / 2 - midline.loc[HANDS]}


def class_pairs_figure(directory: Path, labels: dict, size: tuple, font_size: float):
    """Grid of scalp maps (one row for the trials and one for each model) and the subject values."""
    import matplotlib.pyplot as plt
    import mne

    names, maps = mean_maps(directory)
    subjects = pd.read_csv(directory / "class_pairs_subjects.csv")
    info = montage_info(names)
    rows = {"trials": labels["trials"], **MODEL_NAMES}
    # Columns: three maps, the colour bar, a gap for its labels, the subject values.
    figure, axes = plt.subplots(len(rows), len(PAIR_DATASETS) + 3, figsize=size, squeeze=False,
                                gridspec_kw={"width_ratios": (1, 1, 1, 0.06, 0.45, 1), "wspace": 0.08,
                                             "hspace": 0.1})
    difference_bound = max(np.abs(maps["trials", pair]).max() for pair in PAIR_DATASETS)
    energy_bound = max(maps[model, pair].max() for model in MODEL_NAMES for pair in PAIR_DATASETS)
    ring = {"marker": "o", "markerfacecolor": "none", "markeredgecolor": TEXT_PRIMARY,
            "markeredgewidth": 0.9, "markersize": font_size / 2}
    labelled = np.isin(names, LABELLED)
    for row_axes, (row, row_label) in zip(axes, rows.items()):
        with_sign = row == "trials"
        colours = "RdBu_r" if with_sign else "Reds"
        limits = (-difference_bound, difference_bound) if with_sign else (0, energy_bound)
        for axis, pair in zip(row_axes, PAIR_DATASETS):
            image, _ = mne.viz.plot_topomap(maps[row, pair], info, axes=axis, show=False, cmap=colours,
                                            vlim=limits, contours=0, sensors="k.", mask=labelled,
                                            mask_params=ring, extrapolate="local")
            for line in axis.lines:
                if line.get_marker() == ".":
                    line.set_markersize(font_size / 3)
            if with_sign:
                axis.set_title(labels[pair], fontsize=font_size)
        row_axes[0].text(-0.1, 0.5, row_label, rotation=90, ha="center", va="center", fontsize=font_size,
                         fontweight="bold", color=TEXT_PRIMARY, transform=row_axes[0].transAxes)
        colour_bar = figure.colorbar(image, cax=row_axes[3])
        colour_bar.outline.set_visible(False)
        colour_bar.ax.tick_params(labelsize=font_size - 1, length=2)
        colour_bar.set_label(labels["difference" if with_sign else "energy"], fontsize=font_size - 1)
        row_axes[4].set_axis_off()
        axis = row_axes[5]
        axis.axhline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
        for position, values in enumerate(place_values(subjects, row).values()):
            offsets = np.linspace(-0.22, -0.06, len(values))
            axis.scatter(position + offsets, values, s=10, color=SUBJECT_COLOUR, alpha=0.6, linewidths=0)
            mean_marker(axis, position + 0.15, values)
        axis.set_xlim(-0.5, 1.5)
        axis.set_ylim(-0.25, 0.9)
        axis.set_xticks([0, 1], [labels["follows"], labels["midline"]] if row == list(rows)[-1] else ["", ""],
                        fontsize=font_size - 1)
        axis.tick_params(axis="y", labelsize=font_size - 1)
        axis.yaxis.tick_right()
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "left"):
            axis.spines[side].set_visible(False)
        if with_sign:
            axis.set_title(labels["place"], fontsize=font_size)
    return figure


def main(arguments=None) -> None:
    options = start_batch_figures(__doc__, arguments)
    figure = class_pairs_figure(options.results_directory, FRENCH, (9.6, 7.2), 9)
    note = ("BNCI2014_001, moyennes des 9 sujets ; cercles : C3, Cz et C4. "
            "Cartes des modèles : motif des composantes 1 à 3 du gradient, sans signe.\n"
            "À droite : un point par sujet, moyenne et intervalle à 95 % en noir (moins l'axe au hasard "
            "pour les modèles).\n"
            "« Suit la main » : énergie (gauche - droite) pour pieds et main droite, moins la même "
            "différence pour pieds et main gauche.\n"
            "« Va vers la ligne médiane » : énergie sur FCz, Cz et CPz avec les pieds, moins la même "
            "énergie pour les deux mains.")
    figure.suptitle("Une main contre l'autre main ou contre les pieds : où sont les cartes ?", fontsize=11,
                    fontweight="bold", color=TEXT_PRIMARY, y=0.98)
    figure.text(0.1, 0.03, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    path = options.output_directory / "43-mains-et-pieds.png"
    write_figure(figure, path)
    print(path)


if __name__ == "__main__":
    main()
