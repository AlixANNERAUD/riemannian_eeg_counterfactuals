"""Figures 11 to 14: 2D and 3D projections of the flips (subject 1, split 0, as in notebooks 05, 07 and 09).

Usage: python scripts/figures/make_projections.py [--output-directory DIRECTORY]
"""

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from moabb.datasets import BNCI2014_001
from pyriemann.classification import MDM
from pyriemann.geometry.base import expm, sqrtm
from pyriemann.geometry.mean import mean_riemann
from pyriemann.utils.tangentspace import tangent_space
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from command_line import REPOSITORY, parse_output_directory

OUTPUT = parse_output_directory(__doc__)
sys.path.insert(0, str(REPOSITORY))
warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

from utilities.classification.spdnet import build_spdnet, predict_spdnet, train_spdnet
from utilities.counterfactuals import (
    dominant_rank_one, mdm_margin, mdm_margin_gradient, search_target_on_ray, tangent_ray, whitened_log,
)
from utilities.covariances import compute_covariances
from utilities.preprocessing import load_motor_imagery_epochs, split_stratified
from utilities.spdnet_counterfactuals import (
    freeze_spdnet_float64, spdnet_logits, spdnet_margin_gradient, search_target_on_ray_spdnet,
)

SUBJECT_ID = 1
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
SPLIT_SEED = 0
SPDNET_SEED = 42
TRIALS_PER_CLASS = 2
RANK_ONE_BUDGET_FACTOR = 3
RAY_POINTS = 120
GRID_POINTS = 121

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
RANK_ONE = "#257de0"
REFERENCE = "#f47230"
GRADIENT = "#00b894"
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#ec4647", "#efefef", "#257de0"])
CLASS_NAMES = {"left_hand": "main gauche", "right_hand": "main droite"}
CLASS_MARKERS = {"left_hand": "o", "right_hand": "^"}

plt.rcParams.update({
    "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT_PRIMARY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False, "figure.facecolor": "white",
})


def french(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def save(figure, name):
    path = OUTPUT / name
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def source_note(figure, text, height=-0.02):
    figure.text(0.01, height, text, fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")


def ray_points(C, S, maximum):
    distances = np.linspace(0, maximum, RAY_POINTS)
    return distances, np.stack([tangent_ray(C, S, distance) for distance in distances])


def slice_matrices(C, first, second, a_values, b_values):
    root = sqrtm(C)
    matrices = []
    for b in b_values:
        for a in a_values:
            matrices.append(root @ expm(a * first + b * second) @ root)
    return np.stack(matrices)


OUTPUT.mkdir(parents=True, exist_ok=True)

# Données et modèles, comme aux notebooks 05 et 07 --------------------------
epochs, labels, metadata = load_motor_imagery_epochs(
    BNCI2014_001(), subjects=[SUBJECT_ID], filters=[FILTER_BAND], events=EVENTS)
covariances = compute_covariances(epochs.get_data())
del epochs
train_index, test_index = split_stratified(labels, test_size=TEST_SIZE, random_state=SPLIT_SEED)
X_train, X_test = covariances[train_index], covariances[test_index]
y_train, y_test = labels[train_index], labels[test_index]
mdm = MDM(metric="riemann").fit(X_train, y_train)
prediction = mdm.predict(X_test)
correct = np.flatnonzero(prediction == y_test)
print("MDM accuracy", (prediction == y_test).mean())

chosen = []
for class_name in mdm.classes_:
    chosen.extend([index for index in correct if prediction[index] == class_name][:TRIALS_PER_CLASS])


def target_of(class_name):
    return [name for name in mdm.classes_ if name != class_name][0]


def centre_of(class_name):
    return mdm.covmeans_[list(mdm.classes_).index(class_name)]


# Rayons de chaque essai choisi ---------------------------------------------
rays = {}
for index in chosen:
    C = X_test[index]
    target = target_of(prediction[index])
    S_reference = whitened_log(C, centre_of(target))
    budget = float(np.linalg.norm(S_reference))
    gradient = mdm_margin_gradient(mdm, C, target)
    _, _, S_rank_one = dominant_rank_one(gradient)
    directions = {
        "reference": (S_reference, budget),
        "gradient": (gradient, budget),
        "rank_one": (S_rank_one, RANK_ONE_BUDGET_FACTOR * budget),
    }
    rays[index] = {}
    for name, (S, maximum) in directions.items():
        distances, points = ray_points(C, S, maximum)
        flip = search_target_on_ray(mdm, C, S, target, maximum)
        rays[index][name] = {"distances": distances, "points": points, "flip": flip, "S": S}
    rays[index]["budget"] = budget
    rays[index]["target"] = target

# P1. Plan des distances aux deux centres (exact pour le MDM) ----------------
left_centre = centre_of("left_hand")
right_centre = centre_of("right_hand")
left_position = list(mdm.classes_).index("left_hand")
right_position = list(mdm.classes_).index("right_hand")
test_distances = mdm.transform(X_test)
figure, axis = plt.subplots(figsize=(7, 6.4))
for class_name in mdm.classes_:
    mask = prediction == class_name
    axis.scatter(test_distances[mask, left_position], test_distances[mask, right_position], s=22,
                 marker=CLASS_MARKERS[class_name], color="#b3b3b3", edgecolor="white", linewidth=0.5,
                 label=f"Essais de test prédits {CLASS_NAMES[class_name]}")
styles = {"reference": (REFERENCE, "Vers le centre opposé (tous les axes)"),
          "gradient": (GRADIENT, "Gradient complet (tous les axes)"),
          "rank_one": (RANK_ONE, f"Axe principal du gradient (rang 1), jusqu'à {RANK_ONE_BUDGET_FACTOR}× le budget")}
labelled = set()
for index in chosen:
    start = test_distances[index]
    axis.plot(start[left_position], start[right_position], CLASS_MARKERS[prediction[index]], color=TEXT_PRIMARY, markersize=8)
    for name, (colour, label) in styles.items():
        ray = rays[index][name]
        distances = mdm.transform(ray["points"])
        axis.plot(distances[:, left_position], distances[:, right_position], color=colour, linewidth=2,
                  label=None if name in labelled else label)
        labelled.add(name)
        if ray["flip"]["success"]:
            flipped = mdm.transform(ray["flip"]["covariance"][None])[0]
            axis.plot(flipped[left_position], flipped[right_position], "X", color=colour, markersize=9,
                      markeredgecolor="white", markeredgewidth=0.8)
limits = (0, max(axis.get_xlim()[1], axis.get_ylim()[1]))
axis.plot(limits, limits, color=TEXT_PRIMARY, linewidth=1.2, linestyle="--")
axis.text(limits[1] * 0.62, limits[1] * 0.36, "frontière (tirets)\nd(gauche) = d(droite)", ha="left", va="top",
          fontsize=8, color=TEXT_PRIMARY)
axis.text(limits[1] * 0.25, limits[1] * 0.95, "prédit main gauche", fontsize=9, color=TEXT_SECONDARY)
axis.text(limits[1] * 0.70, limits[1] * 0.25, "prédit main droite", fontsize=9, color=TEXT_SECONDARY)
axis.set(xlim=limits, ylim=limits, aspect="equal",
         xlabel="Distance AIRM au centre « main gauche »", ylabel="Distance AIRM au centre « main droite »",
         title="MDM : trajectoires des contrefactuels, vues dans le plan des deux distances")
axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=8, ncol=1)
source_note(figure, "Sujet 1, tirage 0. Vue exacte pour le MDM : sa décision ne dépend que de ces deux distances. "
            "Croix : premier basculement.\nLe rayon de rang 1 finit parallèle à la frontière : la marge atteint "
            "son plafond (RESULTS.md section 8.12).", height=-0.19)
save(figure, "11-projection-mdm-plan-des-distances.png")


# P2. Coupe exacte autour d'un essai : MDM -----------------------------------
def frobenius_unit(matrix):
    return matrix / np.linalg.norm(matrix)


def slice_figure(index, margin_function, first, second, rays_in_plane, title, file_name, note, extent,
                 axis_labels, marked_points=()):
    a_values = np.linspace(extent[0], extent[1], GRID_POINTS)
    b_values = np.linspace(extent[2], extent[3], GRID_POINTS)
    matrices = slice_matrices(X_test[index], first, second, a_values, b_values)
    margins = margin_function(matrices).reshape(GRID_POINTS, GRID_POINTS)
    bound = np.nanmax(np.abs(margins))
    figure, axis = plt.subplots(figsize=(6.8, 5.6))
    image = axis.contourf(a_values, b_values, margins, levels=31, cmap=DIVERGING,
                          norm=TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound))
    axis.contour(a_values, b_values, margins, levels=[0], colors=TEXT_PRIMARY, linewidths=2)
    colour_bar = figure.colorbar(image, ax=axis, shrink=0.85)
    colour_bar.set_label("Marge vers la classe visée (> 0 : basculé)")
    axis.plot(0, 0, "o", color=TEXT_PRIMARY, markersize=8)
    axis.annotate("essai", (0, 0), textcoords="offset points", xytext=(6, -12), fontsize=9, color=TEXT_PRIMARY)
    for coordinates, distance, label, style in rays_in_plane:
        end = np.array(coordinates) * extent[1] * 2
        axis.plot([0, end[0]], [0, end[1]], style, color=TEXT_PRIMARY, linewidth=1.6, label=label)
        if distance is not None:
            point = np.array(coordinates) * distance
            axis.plot(point[0], point[1], "X", color=TEXT_PRIMARY, markersize=10, markeredgecolor="white")
    for coordinates, label in marked_points:
        axis.plot(*coordinates, "*", color=TEXT_PRIMARY, markersize=16, markeredgecolor="white")
        axis.annotate(label, coordinates, textcoords="offset points", xytext=(8, 6), fontsize=9, color=TEXT_PRIMARY)
    axis.set(xlim=extent[:2], ylim=extent[2:], aspect="equal", title=title,
             xlabel=axis_labels[0], ylabel=axis_labels[1])
    axis.grid(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    source_note(figure, note, height=-0.1)
    save(figure, file_name)
    return axis


example = chosen[0]
example_rays = rays[example]
example_target = example_rays["target"]
target_position = list(mdm.classes_).index(example_target)
first = frobenius_unit(example_rays["rank_one"]["S"])
reference_unit = frobenius_unit(example_rays["reference"]["S"])
second = reference_unit - np.sum(reference_unit * first) * first
second = frobenius_unit(second)
reference_coordinates = (np.sum(reference_unit * first), np.sum(reference_unit * second))


def mdm_margins(matrices):
    distances = mdm.transform(matrices)
    return distances[:, 1 - target_position] - distances[:, target_position]


budget = example_rays["budget"]
extent = (-0.6 * budget, 1.6 * budget, -0.6 * budget, 1.6 * budget)
axis = slice_figure(
    example, mdm_margins, first, second,
    [((1.0, 0.0), example_rays["rank_one"]["flip"]["distance"], "Axe principal du gradient (rang 1)", "-"),
     (reference_coordinates, example_rays["reference"]["flip"]["distance"], "Vers le centre opposé (tous les axes)", "--")],
    f"MDM : coupe exacte autour de l'essai {example} ({CLASS_NAMES[prediction[example]]} → {CLASS_NAMES[example_target]})",
    "12-coupe-mdm-autour-d-un-essai.png",
    "Plan exact passant par l'essai, contenant l'axe de rang 1 (horizontal) et le chemin vers le centre opposé. "
    "Unités : distance AIRM.\nLigne noire : frontière de décision. Croix : premier basculement. "
    "Le centre opposé est sur le chemin pointillé, à la distance du budget.",
    extent,
    ("Axe principal du gradient (distance AIRM)", "Direction perpendiculaire, vers le centre opposé"),
    [(tuple(budget * np.array(reference_coordinates)), "centre " + CLASS_NAMES[example_target])])

# P3. Coupe exacte, SPDNet, plan des deux axes principaux du gradient --------
encoder = LabelEncoder().fit(y_train)
spdnet = build_spdnet(input_dim=X_train.shape[1], n_outputs=2, seed=SPDNET_SEED)
spdnet, _, seconds = train_spdnet(spdnet, X_train, encoder.transform(y_train), seed=SPDNET_SEED, device="cpu")
predict_spdnet(spdnet, X_test, device="cpu")
network = freeze_spdnet_float64(spdnet)
network_prediction = spdnet_logits(network, X_test).argmax(axis=1)
print("SPDNet accuracy", (network_prediction == encoder.transform(y_test)).mean(), "training seconds", seconds)
network_correct = np.flatnonzero(network_prediction == encoder.transform(y_test))
network_example = example if example in network_correct else int(network_correct[0])
network_C = X_test[network_example]
network_target = 1 - int(network_prediction[network_example])
network_gradient = spdnet_margin_gradient(network, network_C, network_target)
eigenvalues, eigenvectors = np.linalg.eigh(network_gradient)
order = np.argsort(np.abs(eigenvalues))[::-1]
lambda_one, lambda_two = eigenvalues[order[0]], eigenvalues[order[1]]
u_one, u_two = eigenvectors[:, order[0]], eigenvectors[:, order[1]]
axis_one = np.sign(lambda_one) * np.outer(u_one, u_one)
axis_two = np.sign(lambda_two) * np.outer(u_two, u_two)
rank_two_coordinates = np.array([abs(lambda_one), abs(lambda_two)]) / np.hypot(lambda_one, lambda_two)
flips = {}
for name, direction in (("one", axis_one), ("two", axis_two),
                        ("rank_two", rank_two_coordinates[0] * axis_one + rank_two_coordinates[1] * axis_two)):
    budget_network = 3 * float(np.linalg.norm(whitened_log(network_C, centre_of(encoder.classes_[network_target]))))
    result = search_target_on_ray_spdnet(network, network_C, direction, network_target, budget_network)
    flips[name] = result["distance"] if result["success"] else None
print("SPDNet flips", flips)


def network_margins(matrices):
    logits = spdnet_logits(network, matrices)
    return logits[:, network_target] - logits[:, 1 - network_target]


def power_word(eigenvalue):
    return "monte" if eigenvalue > 0 else "baisse"


reach = 1.4 * max(distance for distance in flips.values() if distance is not None)
gap = (abs(lambda_one) - abs(lambda_two)) / abs(lambda_one)
slice_figure(
    network_example, network_margins, axis_one, axis_two,
    [((1.0, 0.0), flips["one"], "Axe 1 du gradient seul (rang 1)", "-"),
     ((0.0, 1.0), flips["two"], "Axe 2 du gradient seul (rang 1)", ":"),
     (tuple(rank_two_coordinates), flips["rank_two"], "Les deux axes ensemble (rang 2)", "--")],
    f"SPDNet : coupe exacte dans le plan des deux axes principaux du gradient (essai {network_example})",
    "13-coupe-spdnet-rang2.png",
    f"Horizontal : axe 1 (une puissance {power_word(lambda_one)}). Vertical : axe 2 (une autre puissance {power_word(lambda_two)}). Unités : distance AIRM.\n"
    f"Écart relatif entre les deux valeurs propres : {french(gap, 3)}. Le rang 2 coupe la frontière plus près, "
    "car la marge monte selon les deux axes à la fois.",
    (-0.3 * reach, reach, -0.3 * reach, reach),
    ("Axe 1 du gradient (distance AIRM)", "Axe 2 du gradient (distance AIRM)"))

# P4. Projection 3D approchée : ACP dans l'espace tangent --------------------
reference_mean = mean_riemann(X_train)
pca = PCA(n_components=3).fit(tangent_space(X_train, reference_mean))
explained = pca.explained_variance_ratio_


def project(matrices):
    return pca.transform(tangent_space(matrices, reference_mean))


test_projection = project(X_test)
figure = plt.figure(figsize=(12, 5.6))
for panel, (elevation, azimuth) in enumerate(((20, -60), (20, 30)), start=1):
    axis = figure.add_subplot(1, 2, panel, projection="3d")
    for class_name in mdm.classes_:
        mask = y_test == class_name
        axis.scatter(*test_projection[mask].T, s=14, marker=CLASS_MARKERS[class_name], color="#b3b3b3",
                     label=f"Essais de test, vraie classe {CLASS_NAMES[class_name]}" if panel == 1 else None)
    for class_name in mdm.classes_:
        centre = project(centre_of(class_name)[None])[0]
        axis.scatter(*centre, s=140, marker="*", color=TEXT_PRIMARY,
                     label="Centres de classe du MDM" if panel == 1 and class_name == mdm.classes_[0] else None)
        axis.text(*centre, f"  {CLASS_NAMES[class_name]}", fontsize=8, color=TEXT_PRIMARY)
    for number, index in enumerate(chosen):
        for name in ("reference", "rank_one"):
            ray = rays[index][name]
            colour = REFERENCE if name == "reference" else RANK_ONE
            limit = ray["flip"]["distance"] if ray["flip"]["success"] else ray["distances"][-1]
            kept = ray["distances"] <= limit
            path = project(ray["points"][kept])
            label = None
            if panel == 1 and number == 0:
                label = "Vers le centre opposé, jusqu'au basculement" if name == "reference" else "Axe de rang 1, jusqu'au basculement"
            axis.plot(*path.T, color=colour, linewidth=2, label=label)
            axis.scatter(*path[-1], s=40, marker="X", color=colour)
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_xlabel(f"CP1 ({french(100 * explained[0], 0)} %)", fontsize=8)
    axis.set_ylabel(f"CP2 ({french(100 * explained[1], 0)} %)", fontsize=8)
    axis.set_zlabel(f"CP3 ({french(100 * explained[2], 0)} %)", fontsize=8)
    axis.tick_params(labelsize=7)
figure.suptitle("Projection approchée en 3D : ACP dans l'espace tangent à la moyenne riemannienne (deux angles de vue)",
                fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
figure.legend(loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
source_note(figure, f"Sujet 1, tirage 0, {len(chosen)} essais. Les 3 composantes gardent "
            f"{french(100 * explained.sum(), 0)} % de la variance : les distances sont déformées et la frontière n'est pas représentée.",
            height=-0.08)
save(figure, "14-projection-3d-espace-tangent.png")
