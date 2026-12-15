"""Figures of batch 13 (20 sensorimotor electrodes against all the electrodes), from the merged tables.

Usage, from the repository root::

    python -m scripts.sweeps.sensorimotor20_figures [--results-directory results/sweeps] \
        [--output-directory figures]

Four PNG files with French titles. Each point is one subject, with all the
electrodes of the dataset on the horizontal axis and the 20 electrodes on the
vertical axis, except in the last figure:

- ``33-sous-ensemble-20-precision.png``: accuracy of the 3-fold
  cross-validation, MDM and SPDNet (``*_spdnet_cross_validation_subjects.csv``);
- ``34-sous-ensemble-20-procrustes.png``: Lee2019_MI, balanced accuracy of
  the rotated (Procrustes) model minus the recentred model, offline and
  incremental alignment, subjects of batch 11
  (``*_causal_alignment_runs.csv.gz``);
- ``35-sous-ensemble-20-cout-rang-un.png``: median ratio of the flip
  distance of the gradient axis to the flip distance of the full gradient
  (``sensorimotor20_rank_one_subjects.csv``);
- ``36-sous-ensemble-20-motif-filtre.png``: pattern minus filter, energy
  share of the 10 motor electrodes and of C3 and C4, for each montage
  (``sensorimotor20_electrode_maps_subjects.csv``).

The text of each panel gives the mean difference (20 electrodes minus all
the electrodes) and its 95 % interval from
``sensorimotor20_montage_comparisons.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sweeps.electrode_map_figures import TEXT_PRIMARY, TEXT_SECONDARY, french, set_style

FIRST_NUMBER = 33
MODEL_NAMES = {"mdm": "MDM", "spdnet": "SPDNet"}
MODEL_COLOURS = {"mdm": "#2c6fbb", "spdnet": "#c0392b"}
POINT_SIZE = 12
# Dataset with all the electrodes, subset of 20 electrodes, number of electrodes of the dataset.
MONTAGES = {"Lee2019_MI": ("Lee2019_MI-sensorimotor20", 62), "Cho2017": ("Cho2017-sensorimotor20", 64)}
CROSS_VALIDATION_FILES = {
    "Lee2019_MI": "lee2019_mi_spdnet_cross_validation_subjects.csv",
    "Lee2019_MI-sensorimotor20": "lee2019_mi_sensorimotor20_spdnet_cross_validation_subjects.csv",
    "Cho2017": "cho2017_spdnet_cross_validation_subjects.csv",
    "Cho2017-sensorimotor20": "cho2017_sensorimotor20_spdnet_cross_validation_subjects.csv",
}
CROSS_VALIDATION_COLUMNS = {"mdm": "mdm_accuracy", "spdnet": "spdnet_accuracy_mean"}
CAUSAL_RUN_FILES = {
    62: "lee2019_mi_causal_alignment_runs.csv.gz",
    20: "lee2019_mi_sensorimotor20_batch_11_subjects_causal_alignment_runs.csv.gz",
}
ALIGNMENTS = {"offline": ("offline_session_two", "hors ligne"),
              "incremental": ("incremental_identity", "incrémental")}
SHARE_MEASURES = {"central_energy_share": "10 électrodes motrices", "c3_c4_energy_share": "C3 et C4"}


def comparison_text(comparisons: pd.DataFrame, dataset: str, measure: str, factor: float, digits: int,
                    unit: str) -> str:
    """Mean difference and 95 % interval of one montage comparison, in French."""
    selected = comparisons[(comparisons["dataset"] == dataset) & (comparisons["measure"] == measure)
                           & (comparisons["reference"] == "all_electrodes")]
    if selected.empty:
        return ""
    row = selected.iloc[0]
    scaled_difference = factor * row["difference"]
    scaled_lower = factor * row["lower_95"]
    scaled_upper = factor * row["upper_95"]
    difference = french(scaled_difference, digits)
    lower = french(scaled_lower, digits)
    upper = french(scaled_upper, digits)
    holm_value = row["p_value_holm"]
    holm = "= " + french(holm_value, 3)
    if holm_value < 0.001:
        holm = "< 0,001"
    return f"20 − toutes : {difference}{unit} [{lower} ; {upper}]\np Holm {holm}"


def paired_scatter(axis, first: pd.Series, second: pd.Series, colour: str, text: str) -> None:
    """Points (first, second) of the common subjects, the diagonal and the text of the comparison."""
    common = first.index.intersection(second.index)
    if common.empty:
        axis.axis("off")
        return
    x = first.loc[common].to_numpy(dtype=float)
    y = second.loc[common].to_numpy(dtype=float)
    axis.scatter(x, y, s=POINT_SIZE, color=colour, alpha=0.75, edgecolors="none")
    low = float(min(x.min(), y.min()))
    high = float(max(x.max(), y.max()))
    margin = 0.05 * (high - low)
    bounds = (low - margin, high + margin)
    axis.plot(bounds, bounds, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8)
    axis.set_xlim(bounds)
    axis.set_ylim(bounds)
    axis.set_aspect("equal")
    axis.text(0.03, 0.97, text, transform=axis.transAxes, fontsize=7, va="top", ha="left", color=TEXT_PRIMARY)
    axis.grid(color="#eeeeee", linewidth=0.6)
    axis.set_axisbelow(True)


def save(figure, path: Path, title: str, note: str) -> None:
    import matplotlib.pyplot as plt

    figure.suptitle(title, fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    figure.text(0.01, -0.01, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="top")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def accuracy_figure(results_directory: Path, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(MODEL_NAMES), len(MONTAGES), figsize=(7.2, 7.2), squeeze=False)
    for column, (dataset, (subset, electrodes)) in enumerate(MONTAGES.items()):
        full = pd.read_csv(results_directory / CROSS_VALIDATION_FILES[dataset]).set_index("subject")
        reduced = pd.read_csv(results_directory / CROSS_VALIDATION_FILES[subset]).set_index("subject")
        for row, (model, model_name) in enumerate(MODEL_NAMES.items()):
            measure = CROSS_VALIDATION_COLUMNS[model]
            text = comparison_text(comparisons, dataset, f"{model}_cross_validation_accuracy", 100, 1, " pt")
            axis = axes[row, column]
            full_percent = 100 * full[measure]
            reduced_percent = 100 * reduced[measure]
            paired_scatter(axis, full_percent, reduced_percent, MODEL_COLOURS[model], text)
            axis.axhline(50, color="#bbbbbb", linewidth=0.6)
            axis.axvline(50, color="#bbbbbb", linewidth=0.6)
            axis.set_title(f"{model_name}, {dataset}", fontsize=9)
            axis.set_xlabel(f"Précision, {electrodes} électrodes (%)")
            axis.set_ylabel("Précision, 20 électrodes (%)")
    note = ("Un point par sujet (moyenne des 3 plis ; SPDNet : moyenne des 5 graines). "
            "Tirets : même précision. Lee2019_MI : les 48 sujets du onzième lot.\n"
            "Texte : écart apparié moyen, intervalle à 95 % (loi de Student) et valeur p corrigée par Holm "
            "dans le jeu de données.")
    save(figure, path, "Validation croisée à 3 plis : 20 électrodes sensorimotrices contre toutes", note)


def rotation_by_subject(runs: pd.DataFrame, classifier: str, alignment: str) -> pd.Series:
    """Rotated minus recentred balanced accuracy, mean over the seeds of each subject, on all the trials."""
    column = f"{classifier}_balanced_accuracy"
    complete = runs[runs["first_evaluated_trial"] == 0]
    selected = complete[complete["alignment"] == alignment]
    groups = selected.groupby(["model_training", "test_subject"])
    means = groups[column].mean()
    return means.loc["rotated"] - means.loc["recentred"]


def procrustes_figure(results_directory: Path, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    runs = {}
    for electrodes, name in CAUSAL_RUN_FILES.items():
        runs[electrodes] = pd.read_csv(results_directory / name)
    figure, axes = plt.subplots(len(MODEL_NAMES), len(ALIGNMENTS), figsize=(7.2, 7.2), squeeze=False)
    for row, model in enumerate(("spdnet", "mdm")):
        for column, (name, (alignment, label)) in enumerate(ALIGNMENTS.items()):
            full = 100 * rotation_by_subject(runs[62], model, alignment)
            reduced = 100 * rotation_by_subject(runs[20], model, alignment)
            measure = f"{model}_rotated_minus_recentred_{name}"
            text = comparison_text(comparisons, "Lee2019_MI", measure, 100, 1, " pt")
            axis = axes[row, column]
            paired_scatter(axis, full, reduced, MODEL_COLOURS[model], text)
            axis.axhline(0, color="#bbbbbb", linewidth=0.6)
            axis.axvline(0, color="#bbbbbb", linewidth=0.6)
            model_name = MODEL_NAMES[model]
            axis.set_title(f"{model_name}, alignement {label}", fontsize=9)
            axis.set_xlabel("Procrustes − recentré, 62 électrodes (pt)")
            axis.set_ylabel("Procrustes − recentré, 20 électrodes (pt)")
    note = ("Lee2019_MI, un point par sujet (48 sujets du onzième lot, moyenne des 3 graines) : précision "
            "équilibrée de la session 2 du modèle entre sujets avec rotation de Procrustes,\nmoins celle du "
            "modèle entre sujets recentré. Les modèles apprennent sur les 47 mêmes autres sujets avec 62 et "
            "avec 20 électrodes. Au-dessus de 0 : la rotation aide.")
    save(figure, path, "Rotation de Procrustes entre sujets : 20 électrodes contre 62", note)


def rank_one_figure(rank_one: pd.DataFrame, comparisons: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(MODEL_NAMES), len(MONTAGES), figsize=(7.2, 7.2), squeeze=False)
    for column, (dataset, (subset, electrodes)) in enumerate(MONTAGES.items()):
        for row, (model, model_name) in enumerate(MODEL_NAMES.items()):
            values = {}
            for label in (dataset, subset):
                selected = rank_one[(rank_one["dataset"] == label) & (rank_one["model"] == model)]
                values[label] = selected.set_index("subject")["rank_one_to_gradient_median"]
            text = comparison_text(comparisons, dataset, f"{model}_rank_one_to_gradient_median", 1, 2, "")
            axis = axes[row, column]
            paired_scatter(axis, values[dataset], values[subset], MODEL_COLOURS[model], text)
            axis.set_title(f"{model_name}, {dataset}", fontsize=9)
            axis.set_xlabel(f"Rapport médian, {electrodes} électrodes")
            axis.set_ylabel("Rapport médian, 20 électrodes")
    note = ("Un point par sujet : médiane, sur ses essais où les deux directions basculent, "
            "de la distance de l'axe le plus fort du gradient (rang 1)\n"
            "divisée par la distance du gradient complet. "
            "Sous la diagonale : le rang 1 coûte moins avec 20 électrodes.")
    save(figure, path, "Coût du rang 1 : 20 électrodes contre toutes", note)


def pattern_filter_figure(subjects: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt
    from scipy import stats

    labels = []
    for dataset, (subset, electrodes) in MONTAGES.items():
        labels.append((dataset, f"{dataset}\n{electrodes} électrodes"))
        labels.append((subset, f"{dataset}\n20 électrodes"))
    figure, axes = plt.subplots(len(SHARE_MEASURES), len(MODEL_NAMES), figsize=(9.6, 6.6), squeeze=False)
    rng = np.random.default_rng(0)
    for row, (measure, measure_name) in enumerate(SHARE_MEASURES.items()):
        for column, (model, model_name) in enumerate(MODEL_NAMES.items()):
            axis = axes[row, column]
            for position, (label, _) in enumerate(labels):
                selected = subjects[(subjects["dataset"] == label) & (subjects["model"] == model)]
                pattern = selected[selected["source"] == "pattern"].set_index("subject")[measure]
                filters = selected[selected["source"] == "filter"].set_index("subject")[measure]
                difference = (pattern - filters).dropna()
                if difference.empty:
                    continue
                x = position + rng.uniform(-0.12, 0.12, len(difference))
                axis.scatter(x, difference, s=POINT_SIZE, color=MODEL_COLOURS[model], alpha=0.6,
                             edgecolors="none")
                count = len(difference)
                mean = float(difference.mean())
                error = float(difference.std() / np.sqrt(count))
                factor = float(stats.t.ppf(0.975, count - 1))
                margin = factor * error
                axis.errorbar(position + 0.25, mean, yerr=margin, fmt="o", color=TEXT_PRIMARY, markersize=4,
                              capsize=3)
            axis.axhline(0, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8)
            axis.set_xticks(range(len(labels)))
            axis.set_xticklabels([text for _, text in labels], fontsize=7.5)
            axis.set_title(f"{model_name} : motif − filtre, part sur {measure_name}", fontsize=9)
            axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
            axis.set_axisbelow(True)
    note = ("Un point par sujet : part de l'énergie du motif ṽ moins part de l'énergie du filtre w̃ "
            "(méthode 1). Point noir : moyenne des sujets et intervalle à 95 % (loi de Student).\n"
            "Au-dessus de 0 : le motif est plus concentré que le filtre. Avec 20 électrodes, "
            "les 10 électrodes motrices sont la moitié du montage. Tous les sujets gardés de chaque montage.")
    save(figure, path, "Motif contre filtre : énergie sur les électrodes motrices, par montage", note)


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=Path("results/sweeps"))
    parser.add_argument("--output-directory", type=Path, default=Path("figures"))
    options = parser.parse_args(arguments)
    options.output_directory.mkdir(parents=True, exist_ok=True)
    set_style()
    directory = options.results_directory
    comparisons = pd.read_csv(directory / "sensorimotor20_montage_comparisons.csv")
    rank_one = pd.read_csv(directory / "sensorimotor20_rank_one_subjects.csv")
    subjects = pd.read_csv(directory / "sensorimotor20_electrode_maps_subjects.csv")
    output = options.output_directory
    number = FIRST_NUMBER
    accuracy_figure(directory, comparisons, output / f"{number}-sous-ensemble-20-precision.png")
    number += 1
    procrustes_figure(directory, comparisons, output / f"{number}-sous-ensemble-20-procrustes.png")
    number += 1
    rank_one_figure(rank_one, comparisons, output / f"{number}-sous-ensemble-20-cout-rang-un.png")
    number += 1
    pattern_filter_figure(subjects, output / f"{number}-sous-ensemble-20-motif-filtre.png")


if __name__ == "__main__":
    main()
