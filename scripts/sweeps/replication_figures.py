"""Figures of batch 12 (electrode maps and rank one on three datasets), from the merged tables.

Usage, from the repository root::

    python -m scripts.sweeps.replication_figures [--results-directory results/sweeps] \
        [--output-directory figures]

Three PNG files with French titles:

- ``30-replication-energie-motrice-par-sujet.png``: for each dataset and
  model, the energy share of the motor areas (C3, C4 and their 8 neighbours)
  of each subject, for the normalised pattern and the normalised filter of
  method 1 and for the pattern of the random axes
  (``replication_electrode_maps_subjects.csv``);
- ``31-replication-cartes-motif-filtre.png``: scalp maps of the mean energy
  of the pattern, of the filter and of the random patterns, all subjects of
  Lee2019_MI and Cho2017 (``<prefix>_<model>_electrode_maps_electrodes.csv``);
- ``32-replication-rang-un.png``: for each dataset and model, the share of
  the trials of each subject that the gradient axis flips within the budget,
  and the median ratio of its flip distance to the flip distance of the full
  gradient (``replication_rank_one_subjects.csv``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import datasets
from scripts.sweeps.electrode_map_figures import TEXT_PRIMARY, TEXT_SECONDARY, french, montage_info, set_style

DATASET_ORDER = ("BNCI2014_001", "Lee2019_MI", "Cho2017")
MODEL_NAMES = {"mdm": "MDM", "spdnet": "SPDNet"}
SOURCE_NAMES = {"pattern": "Motif ṽ", "filter": "Filtre w̃", "random": "Axe au hasard"}
SOURCE_COLOURS = {"pattern": "#c0392b", "filter": "#2c6fbb", "random": "#8c8c8c"}
MAP_COLUMNS = {"pattern_energy_mean": "Motif ṽ (méthode 1)", "filter_energy_mean": "Filtre w̃ (méthode 1)",
               "random_pattern_energy_mean": "Motif d'un axe au hasard"}
LABELLED_ELECTRODES = ("C3", "C4")
FIRST_NUMBER = 30
POINT_SIZE = 9
JITTER = 0.08


def subject_strip(axis, values: dict, uniform: float, title: str) -> None:
    """Points per subject for each source, lines between the sources of a subject, mean and 95 % interval."""
    from scipy import stats

    sources = list(values)
    rng = np.random.default_rng(0)
    first = values[sources[0]]
    offsets = rng.uniform(-JITTER, JITTER, len(first))
    positions = np.arange(len(sources))
    for subject_position in range(len(first)):
        heights = [values[source].iloc[subject_position] for source in sources]
        axis.plot(positions + offsets[subject_position], heights, color="#d0d0d0", linewidth=0.5, zorder=1)
    for position, source in enumerate(sources):
        series = values[source]
        x = position + offsets
        axis.scatter(x, series, s=POINT_SIZE, color=SOURCE_COLOURS[source], alpha=0.75, zorder=2,
                     edgecolors="none")
        count = len(series)
        mean = float(series.mean())
        error = float(series.std() / np.sqrt(count))
        factor = float(stats.t.ppf(0.975, count - 1))
        margin = factor * error
        axis.errorbar(position + 0.28, mean, yerr=margin, fmt="o", color=TEXT_PRIMARY, markersize=4,
                      capsize=3, zorder=3)
    axis.axhline(uniform, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8)
    axis.set_xticks(positions)
    labels = [SOURCE_NAMES[source] for source in sources]
    axis.set_xticklabels(labels, fontsize=7.5)
    axis.set_xlim(-0.5, len(sources) - 0.3)
    axis.set_title(title, fontsize=9)
    axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
    axis.set_axisbelow(True)


def motor_energy_figure(subjects: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    present = [dataset for dataset in DATASET_ORDER if dataset in set(subjects["dataset"])]
    figure, axes = plt.subplots(len(MODEL_NAMES), len(present), figsize=(3.6 * len(present), 6.4),
                                squeeze=False, sharey=True)
    for row, (model, model_name) in enumerate(MODEL_NAMES.items()):
        for column, dataset in enumerate(present):
            selected = subjects[(subjects["dataset"] == dataset) & (subjects["model"] == model)]
            if selected.empty:
                axes[row, column].axis("off")
                continue
            values = {}
            for source in SOURCE_NAMES:
                rows = selected[selected["source"] == source].sort_values("subject")
                values[source] = rows["central_energy_share"].reset_index(drop=True)
            uniform = float(selected["uniform_central_energy_share"].iloc[0])
            count = len(values["pattern"])
            electrodes = int(selected["electrodes"].iloc[0])
            title = f"{model_name}, {dataset}\n({count} sujets, {electrodes} électrodes)"
            subject_strip(axes[row, column], values, uniform, title)
        axes[row, 0].set_ylabel("Part de l'énergie sur C3, C4\net leurs 8 voisines")
    figure.suptitle("Méthode 1 (axe le plus fort du gradient) : énergie sur les aires motrices, par sujet",
                    fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, -0.01,
                "Un point par sujet : moyenne de xᵢ² sur ses contrefactuels de rang 1 qui basculent dans le "
                "budget (vecteurs x de norme 1), part sur FC3, C1, C3, C5, CP3, FC4, C2, C4, C6, CP4.\n"
                "Trait gris : même sujet. Point noir : moyenne des sujets et intervalle à 95 % "
                "(loi de Student). Tirets : part d'une énergie répartie également sur les électrodes.",
                fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def pooled_map(electrodes: pd.DataFrame, column: str) -> tuple[list, np.ndarray, int]:
    rows = electrodes[(electrodes["scope"] == "all") & (electrodes["target_name"] == "all")
                      & (electrodes["direction"] == "gradient_rank1")]
    names = list(rows["electrode"])
    values = rows[column].to_numpy(dtype=float)
    trials = int(rows["trials"].iloc[0])
    return names, values, trials


def scalp_maps_figure(results_directory: Path, path: Path) -> None:
    import matplotlib.pyplot as plt
    import mne

    panels = []
    for dataset in DATASET_ORDER[1:]:
        prefix = datasets.settings(dataset).file_prefix
        for model in MODEL_NAMES:
            file = results_directory / f"{prefix}_{model}_electrode_maps_electrodes.csv"
            if file.exists():
                electrodes = pd.read_csv(file, dtype={"scope": str})
                panels.append((dataset, model, electrodes))
    figure, axes = plt.subplots(len(panels), len(MAP_COLUMNS), figsize=(2.9 * len(MAP_COLUMNS),
                                                                          2.7 * len(panels)), squeeze=False)
    for row, (dataset, model, electrodes) in enumerate(panels):
        maps = {}
        for column in MAP_COLUMNS:
            maps[column] = pooled_map(electrodes, column)
        bound = max(float(np.max(values)) for _, values, _ in maps.values())
        image = None
        for position, (column, label) in enumerate(MAP_COLUMNS.items()):
            names, values, trials = maps[column]
            info = montage_info(names)
            shown = [name if name in LABELLED_ELECTRODES else "" for name in names]
            image, _ = mne.viz.plot_topomap(values, info, axes=axes[row, position], show=False, cmap="Reds",
                                            vlim=(0, bound), contours=0, sensors="k.", names=shown,
                                            extrapolate="local")
            for text in axes[row, position].texts:
                text.set_fontsize(7)
                text.set_fontweight("bold")
            title = label
            if row > 0:
                title = ""
            axes[row, position].set_title(title, fontsize=9)
        model_name = MODEL_NAMES[model]
        first = axes[row, 0]
        first.text(-0.25, 0.5, f"{model_name}\n{dataset}\n({trials} essais)", rotation=90, ha="center",
                   va="center", transform=first.transAxes, fontsize=9, fontweight="bold", color=TEXT_PRIMARY)
        figure.colorbar(image, ax=axes[row, :], shrink=0.8, pad=0.01, label="Énergie moyenne xᵢ²")
    figure.suptitle("Énergie moyenne du motif, du filtre et des motifs au hasard (tous les sujets)",
                    fontsize=11, fontweight="bold", color=TEXT_PRIMARY, y=0.93)
    figure.text(0.01, 0.08,
                "Motif ṽᵢ = vᵢ / √Cᵢᵢ avec v = C^1/2 u, filtre w̃ᵢ = wᵢ / √(C⁻¹)ᵢᵢ avec w = C^-1/2 u, "
                "ramenés à une norme de 1 ; u : axe le plus fort du gradient de la marge.\n"
                "Une échelle par ligne. Électrodes nommées : C3 et C4.",
                fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def rank_one_figure(rank_one: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    present = [dataset for dataset in DATASET_ORDER if dataset in set(rank_one["dataset"])]
    panels = (("rank_one_flip_share", "Part des essais basculés\npar l'axe du gradient dans le budget"),
              ("rank_one_to_gradient_median", "Distance de l'axe / distance\ndu gradient complet (médiane)"))
    figure, axes = plt.subplots(1, len(panels), figsize=(11, 3.8))
    rng = np.random.default_rng(0)
    colours = {"mdm": "#2c6fbb", "spdnet": "#c0392b"}
    for axis, (column, label) in zip(axes, panels):
        ticks = []
        tick_labels = []
        for position, dataset in enumerate(present):
            for shift, model in ((-0.18, "mdm"), (0.18, "spdnet")):
                selected = rank_one[(rank_one["dataset"] == dataset) & (rank_one["model"] == model)]
                if selected.empty:
                    continue
                values = selected[column].to_numpy(dtype=float)
                x = position + shift + rng.uniform(-0.06, 0.06, len(values))
                name = MODEL_NAMES[model]
                axis.scatter(x, values, s=POINT_SIZE, color=colours[model], alpha=0.75, edgecolors="none",
                             label=name if position == 0 else None)
                median = float(np.median(values))
                axis.hlines(median, position + shift - 0.12, position + shift + 0.12, color=TEXT_PRIMARY,
                            linewidth=1.5)
            ticks.append(position)
            dataset_rows = rank_one[rank_one["dataset"] == dataset]
            subjects = dataset_rows["subject"]
            count = subjects.nunique()
            tick_labels.append(f"{dataset}\n({count} sujets)")
        axis.set_xticks(ticks)
        axis.set_xticklabels(tick_labels, fontsize=8)
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    figure.suptitle("Contrefactuel de rang 1 le long de l'axe le plus fort du gradient, par sujet",
                    fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, -0.02,
                "Un point par sujet. Trait noir : médiane des sujets. Budget : distance AIRM au centre MDM "
                "de la classe opposée. Panneau de droite : essais où les deux directions basculent.",
                fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.tight_layout()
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
    subjects = pd.read_csv(options.results_directory / "replication_electrode_maps_subjects.csv")
    rank_one = pd.read_csv(options.results_directory / "replication_rank_one_subjects.csv")
    number = FIRST_NUMBER
    motor_path = options.output_directory / f"{number}-replication-energie-motrice-par-sujet.png"
    motor_energy_figure(subjects, motor_path)
    number += 1
    scalp_maps_figure(options.results_directory,
                      options.output_directory / f"{number}-replication-cartes-motif-filtre.png")
    number += 1
    rank_one_figure(rank_one, options.output_directory / f"{number}-replication-rang-un.png")


if __name__ == "__main__":
    main()
