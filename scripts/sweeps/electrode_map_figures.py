"""Scalp maps of batch 6 (jobs 20 and 21), from the merged tables of `results/sweeps/`.

Usage, from the repository root::

    python -m scripts.sweeps.electrode_map_figures [--results-directory results/sweeps] [--output-directory figures]

For each model (MDM, SPDNet), three PNG files with French titles:

- the mean Riemannian electrode map of method 1 (the strongest axis of the
  margin gradient), for all subjects and for each subject, one row per
  target class;
- the mean energy of the normalised pattern of method 1, with the same
  layout, and one more column for the patterns of random axes;
- the mean Riemannian map and the mean absolute power change of each
  direction, all subjects and target classes together.

The electrode positions come from the ``standard_1005`` montage of MNE, the
montage that MOABB gives to BNCI2014_001.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SEQUENTIAL_MAP = "Reds"
MODELS = {"mdm": "MDM", "spdnet": "SPDNet"}
TARGET_NAMES = {"left_hand": "vers main gauche", "right_hand": "vers main droite"}
DIRECTION_NAMES = {"reference": "Géodésique vers le centre\nopposé (rang 22)",
                   "gradient": "Gradient complet\n(rang 22)",
                   "gradient_rank1": "Méthode 1 : axe le plus fort\ndu gradient (rang 1)"}
FIRST_NUMBER = 19


def french(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def set_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_PRIMARY, "figure.facecolor": "white",
    })


def montage_info(names):
    import mne

    mne.set_log_level("WARNING")
    info = mne.create_info(list(names), sfreq=250.0, ch_types="eeg")
    with warnings.catch_warnings():
        # MNE 1.13 renames this montage; the positions are the same.
        warnings.simplefilter("ignore", FutureWarning)
        info.set_montage("standard_1005")
    return info


def electrode_map(electrodes: pd.DataFrame, names, column: str, scope: str, target: str, direction: str):
    rows = electrodes[(electrodes["scope"] == scope) & (electrodes["target_name"] == target)
                      & (electrodes["direction"] == direction)].set_index("electrode")
    if rows.empty:
        return None, 0
    return rows.loc[list(names), column].to_numpy(dtype=float), int(rows["trials"].iloc[0])


def draw(axis, values, info, names, bound, title):
    import mne

    # extrapolate="local": colours only inside the area of the electrodes, no values invented up to the head.
    image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False, cmap=SEQUENTIAL_MAP, vlim=(0, bound),
                                    contours=0, sensors="k,", names=list(names), extrapolate="local")
    for text in axis.texts:
        text.set_fontsize(5.5)
    axis.set_title(title, fontsize=8)
    return image


PANELS_PER_ROW = 6


def subject_grid(electrodes, names, info, column, title, colour_label, note, path, extra_column=None):
    """One block of rows per target class: all subjects, then each subject (and an optional extra panel)."""
    import matplotlib.pyplot as plt

    scopes = ["all", *sorted({scope for scope in electrodes["scope"] if scope != "all"}, key=int)]
    panels = [(scope, column) for scope in scopes]
    if extra_column is not None:
        panels.append(("all", extra_column))
    maps = {}
    for target in TARGET_NAMES:
        for scope, value_column in panels:
            maps[(target, scope, value_column)] = electrode_map(electrodes, names, value_column, scope, target,
                                                                "gradient_rank1")
    bound = max(np.max(values) for values, _ in maps.values() if values is not None)
    rows_per_target = -(-len(panels) // PANELS_PER_ROW)
    figure, axes = plt.subplots(len(TARGET_NAMES) * rows_per_target, PANELS_PER_ROW,
                                figsize=(2.3 * PANELS_PER_ROW, 2.55 * len(TARGET_NAMES) * rows_per_target))
    for axis in axes.flat:
        axis.axis("off")
    image = None
    for block, target in enumerate(TARGET_NAMES):
        for position, (scope, value_column) in enumerate(panels):
            values, trials = maps[(target, scope, value_column)]
            axis = axes[block * rows_per_target + position // PANELS_PER_ROW, position % PANELS_PER_ROW]
            if values is None:
                continue
            axis.axis("on")
            if value_column != column:
                label = f"Axes au hasard, tous les sujets\n({trials} essais)"
            elif scope == "all":
                label = f"Tous les sujets\n({trials} essais)"
            else:
                label = f"Sujet {scope}\n({trials} essais)"
            image = draw(axis, values, info, names, bound, label)
        first = axes[block * rows_per_target, 0]
        first.text(-0.2, 0.5, TARGET_NAMES[target], rotation=90, ha="center", va="center",
                   transform=first.transAxes, fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    figure.colorbar(image, ax=axes, shrink=0.6, pad=0.01, label=colour_label)
    figure.suptitle(title, fontsize=12, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, 0.0, note, fontsize=7.5, color=TEXT_SECONDARY, ha="left", va="top")
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def direction_grid(electrodes, summary, names, info, model, path):
    """Rows: Riemannian map and absolute power change. Columns: the directions of the model."""
    import matplotlib.pyplot as plt

    directions = [direction for direction in DIRECTION_NAMES if direction in set(electrodes["direction"])]
    figure, axes = plt.subplots(2, len(directions), figsize=(3.0 * len(directions), 6.4), squeeze=False)
    rows = (("riemannian_share_mean", "Part riemannienne\n1 − δ(C⁽⁻ᶜ⁾, X⁽⁻ᶜ⁾) / δ(C, X)"),
            ("absolute_power_change_db_mean", "|10 log10(Xᵢᵢ / Cᵢᵢ)| (dB)"))
    for row, (column, label) in enumerate(rows):
        maps = [electrode_map(electrodes, names, column, "all", "all", direction)[0] for direction in directions]
        bound = max(np.max(values) for values in maps)
        image = None
        for position, (direction, values) in enumerate(zip(directions, maps)):
            line = summary[(summary["scope"] == "all") & (summary["target_name"] == "all")
                           & (summary["direction"] == direction)].iloc[0]
            title = DIRECTION_NAMES[direction]
            if row == 1:
                title = (f"Spearman par essai : {french(line['spearman_riemannian_power_median'], 2)}\n"
                         f"part diagonale : {french(line['diagonal_share_median'], 2)}")
            image = draw(axes[row, position], values, info, names, bound, title)
        figure.colorbar(image, ax=axes[row, :], shrink=0.8, pad=0.01, label=label)
    figure.suptitle(f"{MODELS[model]} : carte riemannienne et carte de puissance\nde chaque direction "
                    f"(tous les sujets, moyennes)", fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, -0.02,
                "Ligne 1 : part de chaque électrode dans la distance AIRM du contrefactuel X à l'essai C\n"
                "(on retire la ligne et la colonne c).\n"
                "Ligne 2 : changement de puissance de chaque électrode, en valeur absolue.\n"
                "Spearman : corrélation de rang médiane entre les deux cartes d'un même essai.\n"
                "Part diagonale : médiane de la part de ‖(X − C)ᵢⱼ / √(Cᵢᵢ Cⱼⱼ)‖² sur la diagonale.",
                fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--output-directory", type=Path, default=Path("figures"))
    options = parser.parse_args(arguments)
    options.output_directory.mkdir(parents=True, exist_ok=True)
    set_style()
    number = FIRST_NUMBER
    for model, model_name in MODELS.items():
        electrodes = pd.read_csv(options.results_directory / f"{model}_electrode_maps_electrodes.csv",
                                 dtype={"scope": str})
        summary = pd.read_csv(options.results_directory / f"{model}_electrode_maps_summary.csv", dtype={"scope": str})
        names = list(dict.fromkeys(electrodes["electrode"]))
        info = montage_info(names)
        subject_grid(
            electrodes, names, info, "riemannian_share_mean",
            f"{model_name}, méthode 1 (rang 1) : part de chaque électrode dans la distance riemannienne",
            "Part moyenne : 1 − δ(C⁽⁻ᶜ⁾, X⁽⁻ᶜ⁾) / δ(C, X)",
            "Contrefactuel X au premier basculement le long de l'axe le plus fort du gradient de la marge. "
            "On retire la ligne et la colonne de l'électrode c de C et de X\n"
            "(méthode de de Surrel et al., MLSP 2025). Moyenne sur les essais qui basculent dans le budget. "
            "Pour un contrefactuel de rang 1, cette part ne dépend que du filtre w = C^-1/2 u.",
            options.output_directory / f"{number}-{model}-carte-riemannienne-par-sujet.png")
        subject_grid(
            electrodes, names, info, "pattern_energy_mean",
            f"{model_name}, méthode 1 (rang 1) : énergie moyenne du motif normalisé",
            "Énergie moyenne ṽᵢ² / Σ ṽ²",
            "Motif v = C^1/2 u normalisé par électrode : ṽᵢ = vᵢ / √Cᵢᵢ. L'énergie ne dépend pas du signe de v. "
            "Dernier panneau de chaque bloc : même calcul pour un axe u tiré au hasard\n"
            "par essai (tous les sujets). Le changement de puissance de l'électrode i vaut 10 log10(1 + (e^±r − 1) ṽᵢ²) "
            "avec ‖u‖ = 1 : il suit le même classement.",
            options.output_directory / f"{number + 1}-{model}-energie-du-motif-par-sujet.png",
            extra_column="random_pattern_energy_mean")
        direction_grid(electrodes, summary, names, info, model,
                       options.output_directory / f"{number + 2}-{model}-cartes-par-direction.png")
        number += 3


if __name__ == "__main__":
    main()
