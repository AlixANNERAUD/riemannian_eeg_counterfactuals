"""Figure 16: method 2 (optimised rank-one axis) on the trial of figure 12.

Usage: python scripts/figures/make_method_two.py [--output-directory DIRECTORY]

Panel A: flip distance r*(u) when u turns away from the gradient axis, in the
plane of the descent and in random planes. Panel B: r* along each eigen axis of
the gradient. Panel C: r* after each accepted step of the descent.
"""

import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
from moabb.datasets import BNCI2014_001
from pyriemann.classification import MDM
from command_line import REPOSITORY, parse_output_directory

OUTPUT = parse_output_directory(__doc__)
sys.path.insert(0, str(REPOSITORY))
warnings.filterwarnings("ignore")
mne.set_log_level("WARNING")

from utilities.counterfactuals import mdm_margin_gradient, whitened_log
from utilities.covariances import compute_covariances
from utilities.preprocessing import load_motor_imagery_epochs, split_stratified
from utilities.rank_one_optimization import (
    gradient_axis, optimize_rank_one_direction, prepare_rank_one_problem, rank_one_flip_distance,
)

SUBJECT_ID = 1
FILTER_BAND = (7, 35)
EVENTS = {"left_hand": 1, "right_hand": 2}
TEST_SIZE = 0.2
SPLIT_SEED = 0
TRIALS_PER_CLASS = 2
GRID_SIZE = 65
TOLERANCE = 1e-9
MAX_ITERATIONS = 100
INITIAL_STEP = 0.1
MAX_STEP = 0.5
ANGLE_POINTS = 241
MAXIMUM_ANGLE = 60
RANDOM_PLANES = 4
RANDOM_SEED = 0

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
OPTIMISED = "#257de0"
GRADIENT = "#00b894"
RANDOM = "#b0b0b0"
FAILURE = "#ec4647"
CLASS_NAMES = {"left_hand": "main gauche", "right_hand": "main droite"}

plt.rcParams.update({
    "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": TEXT_PRIMARY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False, "figure.facecolor": "white",
})


def french(value, digits):
    return f"{value:.{digits}f}".replace(".", ",")


def unit(vector):
    return vector / np.linalg.norm(vector)


def orthogonal_unit(vector, axis):
    return unit(vector - (axis @ vector) * axis)


OUTPUT.mkdir(parents=True, exist_ok=True)

# Same data, model and trial as figure 12 -----------------------------------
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

chosen = []
for class_name in mdm.classes_:
    chosen.extend([index for index in correct if prediction[index] == class_name][:TRIALS_PER_CLASS])
example = chosen[0]
C = X_test[example]
current = prediction[example]
target = [name for name in mdm.classes_ if name != current][0]
target_position = list(mdm.classes_).index(target)
budget = float(np.linalg.norm(whitened_log(C, mdm.covmeans_[target_position])))
problem = prepare_rank_one_problem(mdm, C, target)


def flip_distance(u, sign):
    found = rank_one_flip_distance(problem, unit(u), sign, budget, grid_size=GRID_SIZE, tolerance=TOLERANCE)
    return found["distance"]


# Method 1 and method 2 -----------------------------------------------------
u_gradient, sign = gradient_axis(mdm, C, target)
method_one = flip_distance(u_gradient, sign)
optimised = optimize_rank_one_direction(
    mdm, C, target, budget, initial_u=u_gradient, initial_sign=sign, max_iterations=MAX_ITERATIONS,
    initial_step=INITIAL_STEP, max_step=MAX_STEP, grid_size=GRID_SIZE, tolerance=TOLERANCE)
u_optimised = optimised["u"]
method_two = optimised["distance"]
rotation = float(np.degrees(np.arccos(min(1.0, abs(u_optimised @ u_gradient)))))
print("trial", example, current, "->", target, "budget", budget)
print("method 1", method_one, "method 2", method_two, "ratio", method_two / method_one,
      "rotation (degrees)", rotation, "iterations", optimised["iterations"], "stop", optimised["stop_reason"])

# Panel A: turn u away from the gradient axis -------------------------------
angles = np.linspace(-MAXIMUM_ANGLE, MAXIMUM_ANGLE, ANGLE_POINTS)
radians = np.radians(angles)
descent_direction = orthogonal_unit(u_optimised, u_gradient)
generator = np.random.default_rng(RANDOM_SEED)
random_directions = [orthogonal_unit(generator.standard_normal(len(C)), u_gradient) for _ in range(RANDOM_PLANES)]


def profile(direction):
    return np.array([flip_distance(np.cos(angle) * u_gradient + np.sin(angle) * direction, sign) for angle in radians])


descent_profile = profile(descent_direction)
random_profiles = [profile(direction) for direction in random_directions]

# Panel B: each eigen axis of the gradient ---------------------------------
eigenvalues, eigenvectors = np.linalg.eigh(mdm_margin_gradient(mdm, C, target))
order = np.argsort(-np.abs(eigenvalues))
eigen_distances = np.array([flip_distance(eigenvectors[:, k], float(np.sign(eigenvalues[k]))) for k in order])
eigen_magnitudes = np.abs(eigenvalues[order]) / np.abs(eigenvalues[order[0]])

# Figure --------------------------------------------------------------------
figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.3, 1.1, 0.9]})
figure.subplots_adjust(wspace=0.5)
comma = FuncFormatter(lambda value, _: f"{value:g}".replace(".", ","))

axis = axes[0]
for index, values in enumerate(random_profiles):
    axis.plot(angles, values / budget, color=RANDOM, linewidth=1.2,
              label="Plans au hasard contenant l'axe du gradient" if index == 0 else None)
axis.plot(angles, descent_profile / budget, color=OPTIMISED, linewidth=2.2, label="Plan de la descente (méthode 2)")
optimised_angle = float(np.degrees(np.arctan2(u_optimised @ descent_direction, u_optimised @ u_gradient)))
axis.plot(0, method_one / budget, "o", color=GRADIENT, markersize=9, markeredgecolor="white", zorder=5,
          label=f"Méthode 1 : axe du gradient ({french(method_one / budget, 3)})")
axis.plot(optimised_angle, method_two / budget, "*", color=OPTIMISED, markersize=16, markeredgecolor="white",
          zorder=6, label=f"Méthode 2 : axe optimisé ({french(method_two / budget, 3)})")
axis.axhline(1, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
axis.annotate("budget", (angles[0], 1), textcoords="offset points", xytext=(2, 4), fontsize=8, color=TEXT_SECONDARY)
axis.set(xlabel="Rotation de l'axe u depuis l'axe du gradient (degrés)",
         ylabel="Distance de bascule r*(u) / budget", ylim=(0, 1.08),
         title="A. r*(u) quand on fait tourner l'axe")
axis.legend(loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.17))

axis = axes[1]
ranks = np.arange(1, len(order) + 1)
flipped = np.isfinite(eigen_distances)
axis.bar(ranks[flipped], eigen_distances[flipped] / budget, color=GRADIENT, width=0.7, label="bascule dans le budget")
axis.bar(ranks[~flipped], np.full((~flipped).sum(), 1.0), color="none", edgecolor=FAILURE, hatch="//", width=0.7,
         label="pas de bascule dans le budget")
axis.axhline(1, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
axis.set(xlabel="Axe propre k du gradient (classé par |λ_k|)", ylabel="r*(u_k) / budget", ylim=(0, 1.08),
         xticks=[1, 5, 10, 15, 20], title="B. Chaque axe propre du gradient")
magnitude_axis = axis.twinx()
magnitude_axis.plot(ranks, eigen_magnitudes, ".-", color=TEXT_SECONDARY, linewidth=1, markersize=5,
                    label="|λ_k| / |λ_1| (axe de droite)")
magnitude_axis.set_ylim(0, 1.08)
magnitude_axis.spines["right"].set_visible(True)
magnitude_axis.grid(False)
magnitude_axis.set_ylabel("|λ_k| / |λ_1|", color=TEXT_SECONDARY)
handles = axis.get_legend_handles_labels()
magnitude_handles = magnitude_axis.get_legend_handles_labels()
axis.legend(handles[0] + magnitude_handles[0], handles[1] + magnitude_handles[1], loc="upper center", fontsize=8,
            bbox_to_anchor=(0.5, -0.17))

axis = axes[2]
history = np.array(optimised["history"]) / method_one
axis.plot(np.arange(len(history)), history, "o-", color=OPTIMISED, markersize=4)
axis.axhline(1, color=GRADIENT, linestyle="--", linewidth=1)
axis.annotate("méthode 1", (0, 1), textcoords="offset points", xytext=(4, 4), fontsize=8, color=GRADIENT)
axis.set(xlabel="Pas acceptés de la descente", ylabel="r* / distance de la méthode 1",
         title="C. Descente de la méthode 2")
axis.xaxis.set_major_locator(MaxNLocator(integer=True))
for each in list(axes) + [magnitude_axis]:
    each.yaxis.set_major_formatter(comma)

figure.suptitle(
    f"Méthode 2 sur l'essai de la figure 12 (essai {example}, {CLASS_NAMES[current]} → {CLASS_NAMES[target]}) : "
    f"l'axe optimisé est à {french(rotation, 1)}° de l'axe du gradient et bascule {french(100 * (1 - method_two / method_one), 1)} % plus tôt",
    fontsize=12, fontweight="bold", color=TEXT_PRIMARY, y=1.02)
figure.text(
    0.01, -0.33,
    "MDM, sujet 1, tirage 0. r*(u) : première distance AIRM où le rayon C^1/2 exp(s r uuᵀ) C^1/2 bascule, s fixé à "
    "celui de la méthode 1. Budget : distance de l'essai au centre opposé.\n"
    "A : u = cos θ · u_gradient + sin θ · w, w dans le plan de la descente (bleu) ou au hasard (gris). "
    "Courbe interrompue : pas de bascule dans le budget. B : s = signe(λ_k) pour chaque axe. "
    "C : r* après chaque pas accepté (recherche d'Armijo).",
    fontsize=8, color=TEXT_SECONDARY, ha="left", va="top")
path = OUTPUT / "16-methode-2-axe-optimise.png"
figure.savefig(path, bbox_inches="tight", facecolor="white")
print(path)
