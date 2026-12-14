"""Figures 1 to 10 and 15: summary figures from results/sweeps, results/baselines and the notebooks.

Usage: python scripts/figures/make_figures.py [--output-directory DIRECTORY]
"""

import base64
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from command_line import REPOSITORY, parse_output_directory

OUTPUT = parse_output_directory(__doc__)
SWEEPS = REPOSITORY / "results" / "sweeps"
OUTPUT.mkdir(parents=True, exist_ok=True)

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SPDNET = "#257de0"
MDM = "#f47230"
BLUE_RAMP = ("#9cc4f2", "#4a90e6", "#1c5aa6")
AQUA = "#00b894"
AQUA_DARK = "#00695a"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.facecolor": "white",
})


def save(figure, name):
    path = OUTPUT / name
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def french(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def source_note(figure, text, height=-0.02):
    figure.text(0.01, height, text, fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")


# 1. Précision par sujet, MDM et SPDNet -------------------------------------
accuracy = pd.read_csv(SWEEPS / "spdnet_cross_validation_subjects.csv")
figure, axis = plt.subplots(figsize=(7, 3.6))
subjects = accuracy["subject"].to_numpy()
spdnet_mean = 100 * accuracy["spdnet_accuracy_mean"]
spdnet_low = 100 * accuracy["spdnet_accuracy_min"]
spdnet_high = 100 * accuracy["spdnet_accuracy_max"]
mdm_accuracy = 100 * accuracy["mdm_accuracy"]
axis.vlines(subjects + 0.12, spdnet_low, spdnet_high, color=SPDNET, linewidth=2, alpha=0.5)
axis.plot(subjects + 0.12, spdnet_mean, "o", color=SPDNET, markersize=8, label="SPDNet (moyenne sur 5 graines, trait : min-max)")
axis.plot(subjects - 0.12, mdm_accuracy, "s", color=MDM, markersize=7, label="MDM")
axis.axhline(50, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
axis.text(0.55, 51, "hasard", color=TEXT_SECONDARY, fontsize=8, ha="left")
axis.set(xticks=subjects, xlabel="Sujet", ylabel="Précision (%)", ylim=(35, 100),
         title="Classification par sujet : le SPDNet fait au moins aussi bien que le MDM sur les 9 sujets")
axis.legend(loc="lower right", fontsize=8)
source_note(figure, "Validation croisée stratifiée à 3 plis, BNCI2014_001, main gauche / main droite. RESULTS.md section 8.2.")
save(figure, "01-precision-par-sujet.png")


# 2. Directions de contrefactuel pour le MDM --------------------------------
directions = pd.read_csv(SWEEPS / "mdm_directions_summary.csv")
directions = directions[directions["scope"] == "all"].set_index("direction")
order = [
    ("gradient", "Gradient complet (rang 22)"),
    ("gradient_rank1", "Axe principal du gradient (rang 1)"),
    ("dominant", "Axe principal du chemin vers le centre (rang 1)"),
    ("dominant_flipped", "Même axe, sens inverse (rang 1)"),
    ("random", "Axe au hasard (rang 1)"),
]
labels = [label for _, label in order]
flip_rate = [100 * directions.loc[name, "flip_rate"] for name, _ in order]
ratio = [directions.loc[name, "ratio_to_reference_median"] for name, _ in order]
positions = np.arange(len(order))[::-1]
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
left.barh(positions, flip_rate, color=MDM, height=0.6)
for position, value in zip(positions, flip_rate):
    left.text(value + 1.5, position, french(value, 1) + " %", va="center", fontsize=8, color=TEXT_PRIMARY)
left.set(yticks=positions, yticklabels=labels, xlim=(0, 115), xlabel="Essais qui basculent dans le budget (%)",
         title="Taux de basculement")
finite = [value if np.isfinite(value) else 0 for value in ratio]
right.barh(positions, finite, color=MDM, height=0.6)
for position, value in zip(positions, ratio):
    text = french(value, 2) if np.isfinite(value) else "échec (médiane infinie)"
    right.text((value if np.isfinite(value) else 0) + 0.03, position, text, va="center", fontsize=8, color=TEXT_PRIMARY)
right.axvline(1, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
right.text(1.02, positions[0] + 0.45, "chemin vers le centre opposé = 1", fontsize=8, color=TEXT_SECONDARY)
right.set(xlim=(0, 2.1), xlabel="Distance de basculement / distance de référence (médiane)",
          title="Distance (plus petit = plus proche)")
figure.suptitle("MDM, 9 sujets × 10 tirages (3830 essais bien classés) : l'axe principal du gradient est le meilleur rang 1",
                fontsize=11, fontweight="bold", color=TEXT_PRIMARY, y=1.04)
source_note(figure, "Budget : distance AIRM au centre de l'autre classe. Un échec compte comme une distance infinie. RESULTS.md section 8.1.")
save(figure, "02-mdm-directions-rang1.png")


# 3. Marge minimale kappa : atteignable selon le budget ---------------------
budget = pd.read_csv(SWEEPS / "mdm_minimum_margin_budget_summary.csv")
budget = budget[budget["scope"] == "all"]
limit = pd.read_csv(SWEEPS / "mdm_margin_limit_summary.csv")
limit = limit[limit["scope"] == "all"].iloc[0]
kappa_values = (0.1, 0.25, 0.5)
figure, axis = plt.subplots(figsize=(7, 3.8))
budget_positions = [1, 2, 3, 5]
infinite_position = 7
for kappa, colour in zip(kappa_values, BLUE_RAMP):
    rows = budget[np.isclose(budget["minimum_margin"], kappa)].sort_values("budget_multiplier")
    rates = 100 * rows["gradient_flip_rate"].to_numpy()
    infinite_rate = 100 * limit[f"gradient_reach_{kappa}_any_budget"]
    axis.plot(rows["budget_multiplier"], rates, "-o", color=colour, linewidth=2, markersize=7)
    axis.plot([5, infinite_position], [rates[-1], infinite_rate], ":", color=colour, linewidth=2)
    axis.plot(infinite_position, infinite_rate, "D", color=colour, markersize=8)
    axis.text(infinite_position + 0.25, infinite_rate, "κ = " + french(kappa, 2).rstrip("0") + " : " + french(infinite_rate, 1) + " %", va="center",
              fontsize=9, color=TEXT_PRIMARY)
axis.set(xticks=budget_positions + [infinite_position], xticklabels=["×1", "×2", "×3", "×5", "∞\n(limite calculée)"],
         xlim=(0.5, 9.3), ylim=(0, 105), xlabel="Budget (multiple de la distance au centre opposé)",
         ylabel="Essais qui atteignent la marge κ (%)",
         title="MDM, axe du gradient : la marge a un plafond, même avec un budget infini")
source_note(figure, "Points : mesures (3830 essais). Losanges : limite de la marge le long du rayon de rang 1, calculée en forme fermée. RESULTS.md sections 8.10 et 8.12.", height=-0.1)
save(figure, "03-mdm-marge-minimale-kappa.png")


# 4. Distance de Thompson entre les centres, par sujet ----------------------
centres = pd.read_csv(SWEEPS / "mdm_margin_limit_centres.csv")
centres = centres.drop_duplicates(["subject", "split_seed"])
figure, axis = plt.subplots(figsize=(7, 3.6))
generator = np.random.default_rng(0)
for subject, group in centres.groupby("subject"):
    jitter = generator.uniform(-0.15, 0.15, len(group))
    axis.plot(subject + jitter, group["centre_thompson_distance"], "o", color=MDM, markersize=6, alpha=0.8)
for kappa, colour in zip((0.25, 0.5), BLUE_RAMP[1:]):
    axis.axhline(kappa, color=colour, linewidth=1.5, linestyle="--")
    axis.text(9.45, kappa + 0.012, "κ = " + french(kappa, 2).rstrip("0"), color=TEXT_PRIMARY, fontsize=9, ha="right")
axis.set(xticks=range(1, 10), xlabel="Sujet", ylabel="Distance de Thompson entre les centres",
         ylim=(0, None),
         title="Plafond de la marge en rang 1 (MDM) : sujets 2 et 5 sous κ = 0,25")
source_note(figure, "Un point par tirage 80 / 20 (10 par sujet). Aucun contrefactuel de rang 1 ne dépasse cette valeur, quel que soit le budget. RESULTS.md section 8.12.")
save(figure, "04-plafond-thompson-par-sujet.png")


# 5. Entre sujets : alignement ----------------------------------------------
procrustes = pd.read_csv(SWEEPS / "procrustes_alignment_summary.csv")
within = pd.read_csv(SWEEPS / "within_subject_recentred_summary.csv")
variants = [
    (procrustes, "raw_second_session", "Entre sujets, sans alignement"),
    (procrustes, "recentred_unsupervised", "Entre sujets, recentré"),
    (procrustes, "rotated_unsupervised", "Entre sujets, recentré + étiré + tourné"),
    (within, "within_subject", "Par sujet, sans alignement"),
    (within, "within_subject_recentred", "Par sujet, recentré (témoin, même alignement)"),
]
spdnet_values = []
mdm_values = []
for table, variant, _ in variants:
    rows = table[(table["variant"] == variant) & (table["test_subject"] != "all")]
    spdnet_values.append(100 * rows["spdnet_balanced_accuracy"].mean())
    mdm_values.append(100 * rows["mdm_balanced_accuracy"].mean())
positions = np.arange(len(variants))[::-1]
height = 0.36
figure, axis = plt.subplots(figsize=(8, 3.8))
axis.barh(positions + height / 2 + 0.01, spdnet_values, height=height, color=SPDNET, label="SPDNet")
axis.barh(positions - height / 2 - 0.01, mdm_values, height=height, color=MDM, label="MDM")
for position, value in zip(positions, spdnet_values):
    axis.text(value + 0.4, position + height / 2, french(value, 1) + " %", va="center", fontsize=8, color=TEXT_PRIMARY)
for position, value in zip(positions, mdm_values):
    axis.text(value + 0.4, position - height / 2, french(value, 1) + " %", va="center", fontsize=8, color=TEXT_PRIMARY)
axis.axvline(50, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
axis.set(yticks=positions, yticklabels=[label for _, _, label in variants], xlim=(45, 88),
         xlabel="Précision équilibrée sur la session 2 (%), moyenne des 9 sujets",
         title="Entre sujets : l'alignement aide, mais à alignement égal le modèle par sujet reste meilleur ou équivalent")
axis.legend(loc="upper right", fontsize=9)
source_note(
    figure,
    "Procrustes riemannienne (Rodrigues et al., 2019). Test sur la session 2, 3 graines. RESULTS.md section 8.9.\n"
    "Recentrage et étirement avec la moyenne de toute la session 2 (hors ligne). "
    "Version causale : figure 25, section 8.18.",
)
save(figure, "05-entre-sujets-alignement.png")


# 6. Rang 2 contre rang 1 (SPDNet) -------------------------------------------
trials = pd.read_csv(SWEEPS / "spdnet_rank_two_trials.csv.gz")
trials = trials[(trials["status"] == "ok") & trials["rank_two_success"] & trials["first_axis_success"]]
ratio = trials["rank_two_distance"] / trials["first_axis_distance"]
gap = trials["spectral_gap"]
figure, axis = plt.subplots(figsize=(7, 3.8))
axis.plot(gap, ratio, "o", color=SPDNET, markersize=3, alpha=0.25, markeredgewidth=0)
ratio_median = float(np.median(ratio))
axis.axhline(ratio_median, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
axis.text(gap.max(), ratio_median + 0.005, "médiane " + french(ratio_median, 3), color=TEXT_SECONDARY, fontsize=8, ha="right", va="bottom")
axis.axhline(1 / np.sqrt(2), color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
axis.text(gap.max(), 1 / np.sqrt(2) - 0.005, "1/√2 (deux axes égaux)", color=TEXT_SECONDARY, fontsize=8, ha="right", va="top")
axis.set(xlabel="Écart relatif entre les deux plus grandes |valeurs propres| du gradient",
         ylabel="Distance rang 2 / distance rang 1",
         title=f"SPDNet : le rang 2 bascule plus près que le rang 1 ({len(trials)} essais)")
source_note(figure, "9 sujets × 5 tirages × 3 graines. Le rang 2 garde les deux axes les plus forts du gradient (de signes opposés pour 98,5 % des essais). RESULTS.md section 8.5.")
save(figure, "06-spdnet-rang2-contre-rang1.png")


# 7. Figures extraites des notebooks -----------------------------------------
# Each image is found by the nbformat id of its cell, not by the cell position.
extracted = [
    ("05-contrefactuels-mdm-rang1.ipynb", "1cbe1f1e", 1, 0, "07-notebook05-essai-exemple.png"),
    ("05-contrefactuels-mdm-rang1.ipynb", "3ef1f589", 2, 0, "08-notebook05-filtre-et-motif.png"),
    ("05-contrefactuels-mdm-rang1.ipynb", "3ef1f589", 2, 1, "09-notebook05-filtre-et-motif-suite.png"),
    ("09-contrefactuels-rang2.ipynb", "6ffde9a8", 1, 0, "10-notebook09-motifs-rang2.png"),
]
for notebook_name, cell_id, expected_images, image_index, file_name in extracted:
    notebook = json.loads((REPOSITORY / "notebooks" / notebook_name).read_text())
    matching_cells = [cell for cell in notebook["cells"] if cell.get("id") == cell_id]
    if len(matching_cells) != 1:
        raise SystemExit(f"{notebook_name}: no single cell with id {cell_id}")
    outputs = matching_cells[0].get("outputs", [])
    images = [output["data"]["image/png"] for output in outputs if "image/png" in output.get("data", {})]
    if len(images) != expected_images:
        raise SystemExit(f"{notebook_name}, cell {cell_id}: {len(images)} images, expected {expected_images}")
    path = OUTPUT / file_name
    path.write_bytes(base64.b64decode(images[image_index]))
    print(path)


# 15. Notre code contre celui d'Océane et de Dimitri --------------------------
BASELINES = REPOSITORY / "results" / "baselines"
oceane = pd.read_csv(BASELINES / "oceane_mdm.csv").groupby("subject")[["oceane_accuracy", "project_accuracy"]].agg(["mean", "min", "max"]) * 100
dimitri = pd.read_csv(BASELINES / "dimitri_spdnet_summary.csv")
dimitri = dimitri[(dimitri["variant"] == "as-written") & (dimitri["subject"] != "all")].copy()
dimitri["subject"] = dimitri["subject"].astype(int)
dimitri = dimitri.set_index("subject").sort_index()
dimitri_all_runs = pd.read_csv(BASELINES / "dimitri_spdnet_folds.csv.gz")
dimitri_runs = dimitri_all_runs[dimitri_all_runs["variant"] == "as-written"]
per_run = dimitri_runs.groupby(["subject", "seed"])[["best_accuracy", "last_epoch_accuracy"]].mean() * 100
per_run_range = per_run.groupby("subject").agg(["min", "max"])
fresh_runs = dimitri_all_runs[dimitri_all_runs["variant"] == "fresh-network"]
fresh_per_run = fresh_runs.groupby(["subject", "seed"])[["last_epoch_accuracy"]].mean() * 100
fresh_range = fresh_per_run.groupby("subject").agg(["min", "max"])
fresh_mean = fresh_per_run.groupby("subject").mean()["last_epoch_accuracy"]
ours = pd.read_csv(SWEEPS / "spdnet_cross_validation_subjects.csv").set_index("subject")
subjects = np.arange(1, 10)

figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": [1, 1.25]})
left.plot(subjects - 0.1, oceane[("oceane_accuracy", "mean")], "s", color=MDM, markersize=8,
          label="Code d'Océane")
left.plot(subjects + 0.1, oceane[("project_accuracy", "mean")], "o", markerfacecolor="white", markeredgecolor=TEXT_PRIMARY,
          markersize=6, label="Notre code (mêmes prédictions)")
left.vlines(subjects, oceane[("oceane_accuracy", "min")], oceane[("oceane_accuracy", "max")], color=MDM, linewidth=2, alpha=0.4)
left.set_title("MDM, tirage 80 / 20 (Océane)")
left.set_xlabel("Sujet")
left.set_ylabel("Précision (%)")

offsets = {"dimitri_best": -0.3, "dimitri_last": -0.1, "dimitri_fresh": 0.1, "ours": 0.3}
right.vlines(subjects + offsets["dimitri_best"], per_run_range[("best_accuracy", "min")], per_run_range[("best_accuracy", "max")],
             color=AQUA, linewidth=2, alpha=0.4)
right.plot(subjects + offsets["dimitri_best"], 100 * dimitri["best_accuracy"], "o", color=AQUA, markersize=8,
           label="Code de Dimitri, meilleure époque du pli de test")
right.vlines(subjects + offsets["dimitri_last"], per_run_range[("last_epoch_accuracy", "min")], per_run_range[("last_epoch_accuracy", "max")],
             color=AQUA, linewidth=2, alpha=0.4)
right.plot(subjects + offsets["dimitri_last"], 100 * dimitri["last_epoch_accuracy"], "o", markerfacecolor="white", markeredgecolor=AQUA,
           markeredgewidth=1.6, markersize=7, label="Code de Dimitri, dernière époque entraînée")
right.vlines(subjects + offsets["dimitri_fresh"], fresh_range[("last_epoch_accuracy", "min")], fresh_range[("last_epoch_accuracy", "max")],
             color=AQUA_DARK, linewidth=2, alpha=0.4)
right.plot(subjects + offsets["dimitri_fresh"], fresh_mean, "^", color=AQUA_DARK, markersize=7,
           label="Code de Dimitri, réseau neuf, dernière époque")
right.vlines(subjects + offsets["ours"], 100 * ours["spdnet_accuracy_min"], 100 * ours["spdnet_accuracy_max"], color=SPDNET, linewidth=2, alpha=0.4)
right.plot(subjects + offsets["ours"], 100 * ours["spdnet_accuracy_mean"], "o", color=SPDNET, markersize=8,
           label="Notre SPDNet, réseau neuf à chaque pli")
right.set_title("SPDNet, validation croisée à 3 plis (Dimitri)")
right.set_xlabel("Sujet")
for axis in (left, right):
    axis.axhline(50, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.set_xticks(subjects)
    axis.set_ylim(30, 102)
left.text(0.55, 51, "hasard", color=TEXT_SECONDARY, fontsize=8, ha="left")
left.legend(loc="lower right", fontsize=8)
right.legend(loc="lower right", fontsize=8)
figure.suptitle("Le MDM d'Océane est identique au nôtre ; le code de Dimitri tel qu'écrit donne environ 10 points de plus",
                fontsize=11, fontweight="bold", color=TEXT_PRIMARY, y=1.02)
source_note(figure, "BNCI2014_001, main gauche / main droite. Traits : min-max sur les 10 tirages par sujet (MDM, panneau de gauche) et sur les 5 graines (SPDNet, panneau de droite). RESULTS.md section 8.16.")
save(figure, "15-comparaison-dimitri-oceane.png")
