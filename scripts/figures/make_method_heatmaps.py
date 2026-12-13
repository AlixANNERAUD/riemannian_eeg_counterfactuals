"""Figures 17 and 18: covariance change of each counterfactual method, on one trial.

Usage: python scripts/figures/make_method_heatmaps.py [--output-directory DIRECTORY]

For each method, the counterfactual X is taken at the first flip. Row 1: the
change X - C, divided by sqrt(C_ii C_jj) (no unit; the diagonal is the relative
change of variance). Row 2: change of power of each electrode, 10 log10(X_ii / C_ii)
in dB, on the scalp. Row 3: the spatial pattern v = C^1/2 u of rank-one methods.
"""

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from moabb.datasets import BNCI2014_001
from pyriemann.classification import MDM
from pyriemann.geometry.base import sqrtm
from sklearn.preprocessing import LabelEncoder
from command_line import REPOSITORY, parse_output_directory

OUTPUT = parse_output_directory(__doc__)
sys.path.insert(0, str(REPOSITORY))
warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

from utilities.classification.spdnet import build_spdnet, train_spdnet
from utilities.counterfactuals import (
    dominant_rank_one, mdm_margin_gradient, search_target_on_ray, tangent_ray, whitened_log,
)
from utilities.covariances import compute_covariances
from utilities.preprocessing import load_motor_imagery_epochs, split_stratified
from utilities.rank_one_optimization import gradient_axis, optimize_rank_one_direction, rank_one_counterfactual
from utilities.spdnet_counterfactuals import (
    freeze_spdnet_float64, search_target_on_ray_spdnet, spdnet_logits, spdnet_margin_gradient,
)
from utilities.spdnet_rank_one_optimization import (
    optimize_spdnet_rank_one_direction, spdnet_gradient_axis, spdnet_rank_one_counterfactual,
)

SUBJECT_ID = 1
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
SPLIT_SEED = 0
SPDNET_SEED = 42
TRIALS_PER_CLASS = 2
GRID_SIZE = 65
TOLERANCE = 1e-6
OPTIMISATION = dict(max_iterations=100, initial_step=0.1, max_step=0.5, grid_size=GRID_SIZE, tolerance=1e-9)

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
COLOUR_MAP = "RdBu_r"
CLASS_NAMES = {"left_hand": "main gauche", "right_hand": "main droite"}

plt.rcParams.update({
    "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT_PRIMARY, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "figure.facecolor": "white",
})


def french(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


OUTPUT.mkdir(parents=True, exist_ok=True)

# Same data, models and trial as figures 12, 13 and 16 ----------------------
epochs, labels, metadata = load_motor_imagery_epochs(
    BNCI2014_001(), subjects=[SUBJECT_ID], filters=[FILTER_BAND], events=EVENTS)
info = epochs.info.copy()
channel_names = list(epochs.ch_names)
covariances = compute_covariances(epochs.get_data())
del epochs
train_index, test_index = split_stratified(labels, test_size=TEST_SIZE, random_state=SPLIT_SEED)
X_train, X_test = covariances[train_index], covariances[test_index]
y_train, y_test = labels[train_index], labels[test_index]
mdm = MDM(metric="riemann").fit(X_train, y_train)
prediction = mdm.predict(X_test)
correct = np.flatnonzero(prediction == y_test)
chosen = []
for class_name in mdm.classes_:
    chosen.extend([index for index in correct if prediction[index] == class_name][:TRIALS_PER_CLASS])
example = chosen[0]


def centre_of(class_name):
    return mdm.covmeans_[list(mdm.classes_).index(class_name)]


def ray_result(found, C, S):
    if not found["success"]:
        return None
    return {"distance": found["distance"], "X": tangent_ray(C, S, found["distance"]), "pattern": None}


def rank_one_result(C, u, sign, distance, counterfactual):
    if not np.isfinite(distance):
        return None
    pattern = sqrtm(C) @ u
    pattern = pattern * np.sign(pattern[np.argmax(np.abs(pattern))])
    return {"distance": distance, "X": counterfactual(C, u, sign, distance), "pattern": pattern,
            "power_word": "monte" if sign > 0 else "baisse"}


# MDM -----------------------------------------------------------------------
C = X_test[example]
current = prediction[example]
target = [name for name in mdm.classes_ if name != current][0]
S_reference = whitened_log(C, centre_of(target))
budget = float(np.linalg.norm(S_reference))
mdm_methods = {}
mdm_methods["Géodésique d'Océane\n(rang 22)"] = ray_result(
    search_target_on_ray(mdm, C, S_reference, target, budget, grid_size=GRID_SIZE, tolerance=TOLERANCE), C, S_reference)
gradient = mdm_margin_gradient(mdm, C, target)
mdm_methods["Gradient complet\n(rang 22)"] = ray_result(
    search_target_on_ray(mdm, C, gradient, target, budget, grid_size=GRID_SIZE, tolerance=TOLERANCE), C, gradient)
eigenvalue, u_reference, S_reference_one = dominant_rank_one(S_reference)
found = search_target_on_ray(mdm, C, S_reference_one, target, budget, grid_size=GRID_SIZE, tolerance=TOLERANCE)
mdm_methods["Océane tronquée\n(rang 1)"] = rank_one_result(
    C, u_reference, float(np.sign(eigenvalue)), found["distance"] if found["success"] else np.inf, rank_one_counterfactual)
u_gradient, sign = gradient_axis(mdm, C, target)
found = search_target_on_ray(mdm, C, sign * np.outer(u_gradient, u_gradient), target, budget,
                             grid_size=GRID_SIZE, tolerance=TOLERANCE)
mdm_methods["Méthode 1\n(rang 1)"] = rank_one_result(
    C, u_gradient, sign, found["distance"] if found["success"] else np.inf, rank_one_counterfactual)
optimised = optimize_rank_one_direction(mdm, C, target, budget, initial_u=u_gradient, initial_sign=sign, **OPTIMISATION)
mdm_methods["Méthode 2\n(rang 1)"] = rank_one_result(
    C, optimised["u"], sign, optimised["distance"] if optimised["success"] else np.inf, rank_one_counterfactual)
mdm_case = {"C": C, "budget": budget, "methods": mdm_methods, "model": "MDM", "trial": example,
            "current": current, "target": target}

# SPDNet --------------------------------------------------------------------
encoder = LabelEncoder().fit(y_train)
spdnet = build_spdnet(input_dim=X_train.shape[1], n_outputs=2, seed=SPDNET_SEED)
spdnet, _, seconds = train_spdnet(spdnet, X_train, encoder.transform(y_train), seed=SPDNET_SEED, device="cpu")
network = freeze_spdnet_float64(spdnet)
network_prediction = spdnet_logits(network, X_test).argmax(axis=1)
network_correct = np.flatnonzero(network_prediction == encoder.transform(y_test))
network_example = example if example in network_correct else int(network_correct[0])
C = X_test[network_example]
network_target = 1 - int(network_prediction[network_example])
target_name = encoder.classes_[network_target]
S_reference = whitened_log(C, centre_of(target_name))
budget = float(np.linalg.norm(S_reference))
spdnet_methods = {}
spdnet_methods["Géodésique vers le centre\ndu MDM (rang 22)"] = ray_result(
    search_target_on_ray_spdnet(network, C, S_reference, network_target, budget, grid_size=GRID_SIZE,
                                tolerance=TOLERANCE), C, S_reference)
gradient = spdnet_margin_gradient(network, C, network_target)
spdnet_methods["Gradient complet\n(rang 22)"] = ray_result(
    search_target_on_ray_spdnet(network, C, gradient, network_target, budget, grid_size=GRID_SIZE,
                                tolerance=TOLERANCE), C, gradient)
u_gradient, sign = spdnet_gradient_axis(network, C, network_target)
found = search_target_on_ray_spdnet(network, C, sign * np.outer(u_gradient, u_gradient), network_target, budget,
                                    grid_size=GRID_SIZE, tolerance=TOLERANCE)
spdnet_methods["Méthode 1\n(rang 1)"] = rank_one_result(
    C, u_gradient, sign, found["distance"] if found["success"] else np.inf, spdnet_rank_one_counterfactual)
optimised = optimize_spdnet_rank_one_direction(network, C, network_target, budget, initial_u=u_gradient,
                                               initial_sign=sign, **OPTIMISATION)
spdnet_methods["Méthode 2\n(rang 1)"] = rank_one_result(
    C, optimised["u"], sign, optimised["distance"] if optimised["success"] else np.inf, spdnet_rank_one_counterfactual)
spdnet_case = {"C": C, "budget": budget, "methods": spdnet_methods, "model": "SPDNet", "trial": network_example,
               "current": encoder.classes_[network_prediction[network_example]], "target": target_name}


# Figure --------------------------------------------------------------------
def normalised_change(C, X):
    scale = np.sqrt(np.diag(C))
    return (X - C) / np.outer(scale, scale)


def power_change_db(C, X):
    return 10 * np.log10(np.diag(X) / np.diag(C))


def make_figure(case, file_name, note):
    C = case["C"]
    methods = case["methods"]
    names = list(methods)
    present = [result for result in methods.values() if result is not None]
    matrix_bound = max(np.abs(normalised_change(C, result["X"])).max() for result in present)
    power_bound = max(np.abs(power_change_db(C, result["X"])).max() for result in present)
    figure, axes = plt.subplots(3, len(names), figsize=(3.1 * len(names), 8.6),
                                gridspec_kw={"height_ratios": [1.15, 1, 1]})
    ticks = np.arange(len(channel_names))
    for column, name in enumerate(names):
        result = methods[name]
        heat_axis, power_axis, pattern_axis = axes[:, column]
        if result is None:
            for axis in axes[:, column]:
                axis.axis("off")
            heat_axis.set_title(f"{name}\npas de bascule dans le budget", color=TEXT_PRIMARY)
            continue
        image = heat_axis.imshow(normalised_change(C, result["X"]), cmap=COLOUR_MAP, vmin=-matrix_bound, vmax=matrix_bound)
        heat_axis.set_xticks(ticks, channel_names, rotation=90, fontsize=5)
        heat_axis.set_yticks(ticks, channel_names, fontsize=5)
        heat_axis.set_title(f"{name}\nbascule à {french(result['distance'] / case['budget'], 3)} du budget")
        power_image, _ = mne.viz.plot_topomap(
            power_change_db(C, result["X"]), info, axes=power_axis, show=False, cmap=COLOUR_MAP,
            vlim=(-power_bound, power_bound), contours=0, sensors="k,", names=channel_names)
        for text in power_axis.texts:
            text.set_fontsize(5)
        if result["pattern"] is None:
            pattern_axis.axis("off")
            pattern_axis.text(0.5, 0.5, "rang 22 :\npas de motif unique", ha="center", va="center",
                              color=TEXT_SECONDARY, transform=pattern_axis.transAxes)
        else:
            pattern = result["pattern"]
            bound = np.abs(pattern).max()
            pattern_image, _ = mne.viz.plot_topomap(pattern / bound, info, axes=pattern_axis, show=False, cmap=COLOUR_MAP, vlim=(-1, 1),
                                 contours=0, sensors="k,", names=channel_names)
            for text in pattern_axis.texts:
                text.set_fontsize(5)
            factor = np.exp((1 if result["power_word"] == "monte" else -1) * result["distance"])
            pattern_axis.set_title(f"signal de motif v : puissance\n× {french(factor, 2)}",
                                   fontsize=8.5)
    figure.colorbar(image, ax=axes[0, :], shrink=0.8, pad=0.01,
                    label="(X − C)ᵢⱼ / √(Cᵢᵢ Cⱼⱼ)")
    figure.colorbar(power_image, ax=axes[1, :], shrink=0.8, pad=0.01, label="Variation de puissance par électrode (dB)")
    figure.colorbar(pattern_image, ax=axes[2, :], shrink=0.8, pad=0.01, label="Motif v (divisé par son max)")
    axes[1, 0].set_ylabel("Puissance par électrode", fontsize=9)
    figure.suptitle(
        f"{case['model']} : ce que chaque méthode change dans la covariance de l'essai {case['trial']} "
        f"({CLASS_NAMES[case['current']]} → {CLASS_NAMES[case['target']]})",
        fontsize=12, fontweight="bold", color=TEXT_PRIMARY, y=0.995)
    figure.text(0.01, 0.005, note, fontsize=7.5, color=TEXT_SECONDARY, ha="left", va="bottom")
    path = OUTPUT / file_name
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


REFERENCE_PATTERN_NAME = "Méthode 1\n(rang 1)"
reference_pattern = mdm_case["methods"][REFERENCE_PATTERN_NAME]["pattern"]
for aligned_case in (mdm_case, spdnet_case):
    for aligned_result in aligned_case["methods"].values():
        if aligned_result is None or aligned_result["pattern"] is None:
            continue
        if aligned_result["pattern"] @ reference_pattern < 0:
            aligned_result["pattern"] = -aligned_result["pattern"]

common_note = (
    "Sujet 1, tirage 0. Chaque contrefactuel X est pris au premier basculement. Budget : distance AIRM de l'essai "
    "au centre opposé du MDM.\n"
    "Ligne 1 : changement X − C, normalisé par √(Cᵢᵢ Cⱼⱼ). « Rang » = rang du déplacement, X reste SPD de rang 22. "
    "La diagonale est la variation relative de variance.\n"
    "Gradient complet : direction du gradient riemannien (AIRM) suivie le long de la géodésique, comme le FGM riemannien de Dimitri, amplitude cherchée au lieu d'être fixée. "
    "Ligne 2 : 10 log10(Xᵢᵢ / Cᵢᵢ).\n"
    "Ligne 3 : motif v = C^1/2 u. Le signe de v est arbitraire : il est aligné sur le motif de la méthode 1 "
    "du MDM (seule la forme compte). Mêmes échelles de couleur sur une ligne.")
for case, file_name in ((mdm_case, "17-mdm-changements-par-methode.png"),
                        (spdnet_case, "18-spdnet-changements-par-methode.png")):
    for name, result in case["methods"].items():
        print(case["model"], name.replace("\n", " "),
              None if result is None else round(result["distance"] / case["budget"], 4))
    make_figure(case, file_name, common_note)
