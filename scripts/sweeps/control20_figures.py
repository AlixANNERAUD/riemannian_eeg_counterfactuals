"""Figures of batch 14 (control montage against the sensorimotor montage and all the electrodes).

Usage, from the repository root::

    python -m scripts.sweeps.control20_figures [--results-directory results/sweeps] \
        [--output-directory figures]

Four PNG files with French titles. In the first three figures, each grey
line is one subject, with its value for the three montages (all the
electrodes, the 20 sensorimotor electrodes, the 20 control electrodes); the
black points are the means over the subjects with their 95 % Student
interval. Lee2019_MI: the 48 subjects of batch 11; Cho2017: the 52 subjects.

- ``37-montage-temoin-precision.png``: accuracy of the 3-fold
  cross-validation, MDM and SPDNet (``*_spdnet_cross_validation_subjects.csv``);
- ``38-montage-temoin-procrustes.png``: Lee2019_MI, balanced accuracy of the
  rotated (Procrustes) model minus the recentred model, offline and
  incremental alignment (``*_batch_11_subjects_causal_alignment_runs.csv.gz``
  and ``lee2019_mi_causal_alignment_runs.csv.gz``);
- ``39-montage-temoin-cout-rang-un.png``: subject median of the ratio of the
  flip distance of the gradient axis to the flip distance of the full
  gradient (``sensorimotor20_rank_one_subjects.csv``,
  ``control20_rank_one_subjects.csv``);
- ``40-montage-temoin-ecarts.png``: the three paired differences of each
  primary measure with their 95 % interval and the reading of section 24
  (``control20_readings.csv``).

The text of the panels of the first three figures gives the differences
control20 minus all the electrodes and control20 minus sensorimotor20, with
their Holm-corrected p-values (``control20_montage_comparisons.csv``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps import datasets
from scripts.sweeps.electrode_map_figures import TEXT_PRIMARY, TEXT_SECONDARY, french, set_style
from scripts.sweeps.sensorimotor20_figures import rotation_by_subject

FIRST_NUMBER = 37
MODEL_NAMES = {"mdm": "MDM", "spdnet": "SPDNet"}
MODEL_COLOURS = {"mdm": "#2c6fbb", "spdnet": "#c0392b"}
LINE_COLOUR = "#c8c8c8"
MONTAGE_ORDER = ("all_electrodes", "sensorimotor20", "control20")
# Labels of the montages of each dataset: (dataset label, French label).
MONTAGES = {
    "Lee2019_MI": {"all_electrodes": ("Lee2019_MI", "toutes (62)"),
                   "sensorimotor20": ("Lee2019_MI-sensorimotor20", "20 sensori-\nmotrices"),
                   "control20": ("Lee2019_MI-control20", "20 témoins")},
    "Cho2017": {"all_electrodes": ("Cho2017", "toutes (64)"),
                "sensorimotor20": ("Cho2017-sensorimotor20", "20 sensori-\nmotrices"),
                "control20": ("Cho2017-control20", "20 témoins")},
}
CROSS_VALIDATION_FILES = {
    "Lee2019_MI": "lee2019_mi_spdnet_cross_validation_subjects.csv",
    "Lee2019_MI-sensorimotor20": "lee2019_mi_sensorimotor20_spdnet_cross_validation_subjects.csv",
    "Lee2019_MI-control20": "lee2019_mi_control20_spdnet_cross_validation_subjects.csv",
    "Cho2017": "cho2017_spdnet_cross_validation_subjects.csv",
    "Cho2017-sensorimotor20": "cho2017_sensorimotor20_spdnet_cross_validation_subjects.csv",
    "Cho2017-control20": "cho2017_control20_spdnet_cross_validation_subjects.csv",
}
CROSS_VALIDATION_COLUMNS = {"mdm": "mdm_accuracy", "spdnet": "spdnet_accuracy_mean"}
CAUSAL_RUN_FILES = {
    "all_electrodes": "lee2019_mi_causal_alignment_runs.csv.gz",
    "sensorimotor20": "lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_runs.csv.gz",
    "control20": "lee2019_mi_control20_batch_11_subjects_causal_alignment_runs.csv.gz",
}
ALIGNMENTS = {"offline": ("offline_session_two", "hors ligne"),
              "incremental": ("incremental_identity", "incrémental")}
RANK_ONE_FILES = ("sensorimotor20_rank_one_subjects.csv", "control20_rank_one_subjects.csv")
READING_NAMES = {"dimension": "dimension", "position": "position", "intermediate": "intermédiaire",
                 "not_shown": "non démontré", "no_sensorimotor_effect": "pas d'effet à séparer"}
DIFFERENCE_NAMES = {"sensorimotor_minus_all": "sensorimotrices − toutes",
                    "control_minus_all": "témoins − toutes",
                    "control_minus_sensorimotor": "témoins − sensorimotrices"}
DIFFERENCE_COLOURS = {"sensorimotor_minus_all": "#7f7f7f", "control_minus_all": "#2c6fbb",
                      "control_minus_sensorimotor": "#c0392b"}
# Primary measures by panel of figure 40: (measure, label, factor).
DIFFERENCE_PANELS = {
    "Précision de la validation croisée (points)": (
        ("mdm_cross_validation_accuracy", "MDM", 100),
        ("spdnet_cross_validation_accuracy", "SPDNet", 100),
    ),
    "Procrustes − recentré, SPDNet, Lee2019_MI (points)": (
        ("spdnet_rotated_minus_recentred_offline", "hors ligne", 100),
        ("spdnet_rotated_minus_recentred_incremental", "incrémental", 100),
    ),
    "Rapport médian rang 1 / gradient complet": (
        ("mdm_rank_one_to_gradient_median", "MDM", 1),
        ("spdnet_rank_one_to_gradient_median", "SPDNet", 1),
    ),
}


def holm_text(value: float) -> str:
    if value < 0.001:
        return "< 0,001"
    rounded = french(value, 3)
    return f"= {rounded}"


def comparison_text(comparisons: pd.DataFrame, dataset: str, measure: str, factor: float, digits: int,
                    unit: str) -> str:
    """The differences control20 minus all and control20 minus sensorimotor20, in French."""
    lines = []
    names = {"all_electrodes": "témoins − toutes", "sensorimotor20": "témoins − sensorimotrices"}
    for reference, name in names.items():
        selected = comparisons[(comparisons["dataset"] == dataset) & (comparisons["measure"] == measure)
                               & (comparisons["montage"] == "control20")
                               & (comparisons["reference"] == reference)]
        if selected.empty:
            continue
        row = selected.iloc[0]
        scaled_difference = factor * row["difference"]
        scaled_lower = factor * row["lower_95"]
        scaled_upper = factor * row["upper_95"]
        difference = french(scaled_difference, digits)
        lower = french(scaled_lower, digits)
        upper = french(scaled_upper, digits)
        holm = holm_text(row["p_value_holm"])
        lines.append(f"{name} : {difference}{unit} [{lower} ; {upper}], p Holm {holm}")
    return "\n".join(lines)


def batch_11_subjects(dataset: str, values: pd.Series) -> pd.Series:
    """Values of the subjects of batch 11 for Lee2019_MI, all the values for another dataset."""
    if dataset != "Lee2019_MI":
        return values
    subjects = datasets.settings("Lee2019_MI").subjects
    kept = values.index.isin(subjects)
    return values[kept]


def mean_interval(values: np.ndarray) -> tuple[float, float]:
    """Mean and half-width of the 95 % Student interval."""
    from scipy import stats

    count = len(values)
    mean = float(np.mean(values))
    error = float(np.std(values, ddof=1) / np.sqrt(count))
    factor = float(stats.t.ppf(0.975, count - 1))
    margin = factor * error
    return mean, margin


def three_montages(axis, values: dict, labels: list, colour: str, text: str) -> None:
    """One grey line per subject over the montages, and the mean with its interval."""
    series = [values[montage] for montage in MONTAGE_ORDER]
    common = series[0].index
    for other in series[1:]:
        common = common.intersection(other.index)
    if common.empty:
        axis.axis("off")
        return
    columns = [other.loc[common].to_numpy(dtype=float) for other in series]
    matrix = np.column_stack(columns)
    positions = np.arange(len(MONTAGE_ORDER))
    for subject_values in matrix:
        axis.plot(positions, subject_values, color=LINE_COLOUR, linewidth=0.6, alpha=0.8)
    for position in positions:
        mean, margin = mean_interval(matrix[:, position])
        axis.errorbar(position, mean, yerr=margin, fmt="o", color=colour, markersize=5, capsize=3, zorder=3)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=7.5)
    axis.set_xlim(-0.4, len(MONTAGE_ORDER) - 0.6)
    axis.text(0.02, 0.98, text, transform=axis.transAxes, fontsize=6.5, va="top", ha="left",
              color=TEXT_PRIMARY)
    axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
    axis.set_axisbelow(True)


def save(figure, path: Path, title: str, note: str) -> None:
    import matplotlib.pyplot as plt

    figure.suptitle(title, fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, -0.01, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def montage_labels(dataset: str) -> list:
    return [MONTAGES[dataset][montage][1] for montage in MONTAGE_ORDER]


def accuracy_figure(results_directory: Path, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(MODEL_NAMES), len(MONTAGES), figsize=(8.4, 7.6), squeeze=False)
    for column, (dataset, montages) in enumerate(MONTAGES.items()):
        tables = {}
        for montage, (label, _) in montages.items():
            table = pd.read_csv(results_directory / CROSS_VALIDATION_FILES[label])
            tables[montage] = table.set_index("subject")
        for row, (model, model_name) in enumerate(MODEL_NAMES.items()):
            measure = CROSS_VALIDATION_COLUMNS[model]
            values = {}
            for montage, table in tables.items():
                percent = 100 * table[measure]
                values[montage] = batch_11_subjects(dataset, percent)
            text = comparison_text(comparisons, dataset, f"{model}_cross_validation_accuracy", 100, 1, " pt")
            axis = axes[row, column]
            three_montages(axis, values, montage_labels(dataset), MODEL_COLOURS[model], text)
            axis.axhline(50, color="#999999", linewidth=0.6, linestyle="--")
            axis.set_title(f"{model_name}, {dataset}", fontsize=9)
            axis.set_ylabel("Précision (%)")
    note = ("Un trait par sujet (moyenne des 3 plis ; SPDNet : moyenne des 5 graines). Point : moyenne des "
            "sujets et intervalle à 95 % (loi de Student). Lee2019_MI : les 48 sujets du onzième lot.\n"
            "Texte : écart apparié moyen, intervalle à 95 % et valeur p corrigée par Holm dans le jeu de "
            "données et la famille.")
    save(figure, path, "Validation croisée à 3 plis : trois montages des mêmes sujets", note)


def procrustes_figure(results_directory: Path, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    runs = {}
    for montage, name in CAUSAL_RUN_FILES.items():
        runs[montage] = pd.read_csv(results_directory / name)
    figure, axes = plt.subplots(len(MODEL_NAMES), len(ALIGNMENTS), figsize=(8.4, 7.6), squeeze=False)
    for row, model in enumerate(("spdnet", "mdm")):
        for column, (name, (alignment, label)) in enumerate(ALIGNMENTS.items()):
            values = {}
            for montage, montage_runs in runs.items():
                difference = rotation_by_subject(montage_runs, model, alignment)
                values[montage] = 100 * difference
            measure = f"{model}_rotated_minus_recentred_{name}"
            text = comparison_text(comparisons, "Lee2019_MI", measure, 100, 1, " pt")
            axis = axes[row, column]
            three_montages(axis, values, montage_labels("Lee2019_MI"), MODEL_COLOURS[model], text)
            axis.axhline(0, color="#999999", linewidth=0.6, linestyle="--")
            model_name = MODEL_NAMES[model]
            axis.set_title(f"{model_name}, alignement {label}", fontsize=9)
            axis.set_ylabel("Procrustes − recentré (points)")
    note = ("Lee2019_MI, un trait par sujet (48 sujets du onzième lot, moyenne des 3 graines) : précision "
            "équilibrée de la session 2 du modèle entre sujets avec rotation de Procrustes,\nmoins celle du "
            "modèle entre sujets recentré. Les modèles apprennent sur les 47 mêmes autres sujets avec les "
            "trois montages. Au-dessus de 0 : la rotation aide.")
    save(figure, path, "Rotation de Procrustes entre sujets : trois montages", note)


def rank_one_figure(rank_one: pd.DataFrame, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(MODEL_NAMES), len(MONTAGES), figsize=(8.4, 7.6), squeeze=False)
    for column, (dataset, montages) in enumerate(MONTAGES.items()):
        for row, (model, model_name) in enumerate(MODEL_NAMES.items()):
            values = {}
            for montage, (label, _) in montages.items():
                selected = rank_one[(rank_one["dataset"] == label) & (rank_one["model"] == model)]
                indexed = selected.set_index("subject")
                ratio = indexed["rank_one_to_gradient_median"]
                values[montage] = batch_11_subjects(dataset, ratio)
            text = comparison_text(comparisons, dataset, f"{model}_rank_one_to_gradient_median", 1, 2, "")
            axis = axes[row, column]
            three_montages(axis, values, montage_labels(dataset), MODEL_COLOURS[model], text)
            axis.set_title(f"{model_name}, {dataset}", fontsize=9)
            axis.set_ylabel("Rapport médian rang 1 / gradient complet")
    note = ("Un trait par sujet : médiane, sur ses essais où les deux directions basculent, de la distance "
            "de l'axe le plus fort du gradient (rang 1) divisée par la distance du gradient complet.\n"
            "Les essais bien classés, le budget et les réseaux changent avec le montage : les médianes ne "
            "portent pas sur les mêmes essais.")
    save(figure, path, "Coût du rang 1 : trois montages des mêmes sujets", note)


def differences_figure(readings: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(DIFFERENCE_PANELS), figsize=(11.5, 5.4), squeeze=False)
    for column, (panel, measures) in enumerate(DIFFERENCE_PANELS.items()):
        axis = axes[0, column]
        labels = []
        position = 0
        for dataset in MONTAGES:
            for measure, measure_label, factor in measures:
                selected = readings[(readings["dataset"] == dataset) & (readings["measure"] == measure)]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                for offset, name in enumerate(DIFFERENCE_NAMES):
                    scaled_difference = factor * row[f"{name}_difference"]
                    scaled_lower = factor * row[f"{name}_lower_95"]
                    scaled_upper = factor * row[f"{name}_upper_95"]
                    y = position - 0.22 * (offset - 1)
                    error = [[scaled_difference - scaled_lower], [scaled_upper - scaled_difference]]
                    shown = row[f"{name}_shown_sign"] != 0
                    colour = DIFFERENCE_COLOURS[name]
                    face = colour if shown else "white"
                    axis.errorbar(scaled_difference, y, xerr=error, fmt="o", color=colour,
                                  markerfacecolor=face, markersize=5, capsize=2.5)
                reading = READING_NAMES[row["reading"]]
                labels.append((position, f"{dataset}, {measure_label}\n({reading})"))
                position -= 1
        axis.axvline(0, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8)
        axis.set_yticks([item[0] for item in labels])
        axis.set_yticklabels([item[1] for item in labels], fontsize=7.5)
        axis.set_title(panel, fontsize=9)
        axis.grid(axis="x", color="#eeeeee", linewidth=0.6)
        axis.set_axisbelow(True)
    handles = []
    for name, label in DIFFERENCE_NAMES.items():
        handle = plt.Line2D([], [], marker="o", linestyle="", color=DIFFERENCE_COLOURS[name], label=label)
        handles.append(handle)
    figure.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
                  bbox_to_anchor=(0.5, -0.07))
    note = ("Écarts appariés moyens sur les mêmes sujets et intervalles à 95 % (loi de Student). "
            "Point plein : écart montré (p corrigée par Holm sous 0,05) ; point vide : non démontré.\n"
            "Entre parenthèses : lecture fixée avant les résultats (section 24 de results/sweeps/README.md).")
    save(figure, path, "Nombre d'électrodes ou position : les trois écarts de chaque mesure", note)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--output-directory", type=Path, default=Path("figures"))
    options = parser.parse_args(arguments)
    options.output_directory.mkdir(parents=True, exist_ok=True)
    set_style()
    directory = options.results_directory
    comparisons = pd.read_csv(directory / "control20_montage_comparisons.csv")
    readings = pd.read_csv(directory / "control20_readings.csv")
    rank_one_tables = [pd.read_csv(directory / name) for name in RANK_ONE_FILES]
    rank_one = pd.concat(rank_one_tables, ignore_index=True)
    output = options.output_directory
    number = FIRST_NUMBER
    accuracy_figure(directory, comparisons, output / f"{number}-montage-temoin-precision.png")
    number += 1
    procrustes_figure(directory, comparisons, output / f"{number}-montage-temoin-procrustes.png")
    number += 1
    rank_one_figure(rank_one, comparisons, output / f"{number}-montage-temoin-cout-rang-un.png")
    number += 1
    differences_figure(readings, output / f"{number}-montage-temoin-ecarts.png")


if __name__ == "__main__":
    main()
