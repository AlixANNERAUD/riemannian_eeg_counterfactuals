"""Vector figures of the memo, with English labels, from the committed tables of results/sweeps/.

Usage, from the repository root::

    PYTHONPATH=. python memo/make_figures.py [--results-directory results/sweeps] \
        [--output-directory memo/figures]

The script writes nine PDF files. It reads only committed result tables: it
does not download EEG data and it does not run a notebook. The electrode
positions of the scalp maps come from the ``colin27_1005`` montage of MNE,
as in ``scripts/sweeps/electrode_map_figures.py``.

- ``mdm-directions.pdf``: MDM, flip rate and median flip distance of five
  directions (``mdm_directions_summary.csv``), RESULTS.md section 8.1;
- ``components.pdf``: flip distance of the k strongest components of the
  gradient divided by the flip distance of the full gradient, with the
  first-order estimate from the eigenvalues
  (``<model>_minimal_rank_trials.csv.gz``), RESULTS.md section 8.15;
- ``reference-trial.pdf``: full-rank change and three strongest components
  of one trial (``memo/tables/reference_trial_*.csv``, written by
  ``memo/compute_reference_trial.py``);
- ``rank-two.pdf``: rank-two and full-gradient flip distances divided by the
  optimised rank-one flip distance (``<model>_rank_two_optimisation_trials.csv.gz``),
  RESULTS.md section 8.19;
- ``margin-ceiling.pdf``: MDM, share of trials that reach a minimum margin
  for each budget and for an infinite budget, and Thompson distance between
  the class means of each subject (``mdm_minimum_margin_budget_summary.csv``,
  ``mdm_margin_limit_summary.csv``, ``mdm_margin_limit_centres.csv``),
  RESULTS.md sections 8.10 and 8.12;
- ``scalp-maps.pdf``: mean energy of the normalised pattern, of the
  normalised filter and of random patterns, divided by the energy of a
  uniform distribution, all subjects, three datasets and two models
  (``*_electrode_maps_electrodes.csv``), RESULTS.md sections 8.17 and 8.22;
- ``montage-differences.pdf``: the three paired differences between the
  montages for the accuracy and the rank-one cost
  (``control20_readings.csv``), RESULTS.md section 8.24;
- ``plausibility.pdf``: share of the counterfactuals inside the data and share
  of neighbours of the target class (``explanation_checks_comparisons.csv``),
  RESULTS.md section 8.25;
- ``mixed-directions.pdf``: share of the counterfactuals inside the data for
  the gradient and for the mixed direction
  (``mixed_directions_comparisons.csv``), RESULTS.md section 8.26;
- ``class-pairs.pdf``: maps of the trials and of the two models for one hand
  against the other hand or the feet (``class_power_differences.csv``,
  ``class_pairs_subjects.csv`` and the maps of batches 15 and 17), RESULTS.md
  section 8.27;
- ``simulated-sources.pdf``: maps of the simulated sources and of the two models,
  and the values of each subject (``simulated_sources_maps.csv.gz`` and
  ``simulated_sources_subjects.csv``), RESULTS.md section 8.28.

The French PNG figures in ``figures/`` are not changed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.sweeps.class_pairs_figure import ENGLISH as PAIRS_ENGLISH
from scripts.sweeps.class_pairs_figure import class_pairs_figure
from scripts.sweeps.electrode_map_figures import montage_info
from scripts.sweeps.explanation_checks_figure import ENGLISH, plausibility_figure
from scripts.sweeps.mixed_directions_figure import ENGLISH as MIXED_ENGLISH
from scripts.sweeps.mixed_directions_figure import mixed_directions_figure
from scripts.sweeps.rank_two_optimisation_figure import ratios
from scripts.sweeps.replication_figures import pooled_map
from scripts.sweeps.simulated_sources_figure import ENGLISH as SOURCES_ENGLISH
from scripts.sweeps.simulated_sources_figure import simulated_sources_figure
from utilities.reporting import quantile

# Parameters -------------------------------------------------------------------------------------------
COLUMN_WIDTH = 3.35
PAGE_WIDTH = 7.0
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#5b6472"
GRID = "#e6e6e6"
MDM_COLOUR = "#f47230"
SPDNET_COLOUR = "#2563eb"
KAPPA_COLOURS = ("#9cc4f2", "#4a90e6", "#1c5aa6")
KAPPA_VALUES = (0.1, 0.25, 0.5)
BUDGET_POSITIONS = (1, 2, 3, 5)
INFINITE_BUDGET_POSITION = 7
THOMPSON_KAPPA_VALUES = (0.25, 0.5)
JITTER_WIDTH = 0.15
RANDOM_SEED = 0
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
DIRECTION_ROWS = (
    ("gradient", "Full gradient (rank 22)"),
    ("gradient_rank1", "Gradient axis (rank 1)"),
    ("dominant", "Dominant axis of the geodesic (rank 1)"),
    ("dominant_flipped", "Dominant axis, opposite sign (rank 1)"),
    ("random", "Random axis (rank 1)"),
)
COMPONENT_MODELS = (("mdm", "MDM", MDM_COLOUR), ("spdnet", "SPDNet", SPDNET_COLOUR))
COMPONENT_COUNT = 22
SHOWN_COMPONENT_COUNT = 10
TRIAL_COMPONENT_COUNT = 3
TRIAL_ROWS = (("pattern_energy", "Pattern"), ("filter_energy", "Filter"))
RANK_TWO_MODELS = (("mdm", "MDM"), ("spdnet", "SPDNet"))
RANK_TWO_ROWS = (
    ("gradient_distance", "gradient_success", "Full gradient (rank 22)", "#00b894"),
    ("optimised_distance", None, "Optimised rank 2", SPDNET_COLOUR),
    ("optimised_initial_distance", None, "Gradient rank 2 (start)", MDM_COLOUR),
    ("first_axis_distance", "first_axis_success", "Gradient axis (rank 1)", "#666666"),
)
MAP_DATASETS = (
    ("BNCI2014_001", ""),
    ("Lee2019_MI", "lee2019_mi_"),
    ("Cho2017", "cho2017_"),
)
MAP_MODELS = (("mdm", "MDM"), ("spdnet", "SPDNet"))
MAP_COLUMNS = (
    ("pattern_energy_mean", "Pattern"),
    ("filter_energy_mean", "Filter"),
    ("random_pattern_energy_mean", "Random pattern"),
)
LABELLED_ELECTRODES = ("C3", "C4")
SENSOR_SIZE = 1.2
LABEL_RING_SIZE = 3.5
# Flip rates in this range get two decimals, so that 1 failure in 3,830 trials does not show as 100.0%.
NEAR_COMPLETE_RATE = 99.9
MONTAGE_DATASETS = ("Lee2019_MI", "Cho2017")
MONTAGE_PANELS = (
    ("(a) Difference in accuracy (points)", (
        ("mdm_cross_validation_accuracy", "MDM", 100),
        ("spdnet_cross_validation_accuracy", "SPDNet", 100),
    )),
    ("(b) Difference in rank-one cost", (
        ("mdm_rank_one_to_gradient_median", "MDM", 1),
        ("spdnet_rank_one_to_gradient_median", "SPDNet", 1),
    )),
)
DIFFERENCE_NAMES = (
    ("sensorimotor_minus_all", "sensorimotor minus all electrodes", "#7f7f7f"),
    ("control_minus_all", "control minus all electrodes", "#2c6fbb"),
    ("control_minus_sensorimotor", "control minus sensorimotor", "#c0392b"),
)
READING_NAMES = {
    "dimension": "number of electrodes",
    "position": "position",
    "intermediate": "intermediate",
    "not_shown": "not conclusive",
    "no_sensorimotor_effect": "no effect to separate",
}


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.labelsize": 7,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
    })


def save(figure, path: Path) -> None:
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(path)


def directions_figure(directory: Path, path: Path) -> None:
    table = pd.read_csv(directory / "mdm_directions_summary.csv")
    table = table[table["scope"] == "all"]
    table = table.set_index("direction")
    labels = []
    flip_rates = []
    distance_ratios = []
    for name, label in DIRECTION_ROWS:
        labels.append(label)
        flip_rate = 100 * table.loc[name, "flip_rate"]
        flip_rates.append(flip_rate)
        distance_ratios.append(table.loc[name, "ratio_to_reference_median"])
    count = len(DIRECTION_ROWS)
    positions = np.arange(count)[::-1]
    figure, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 1.9), sharey=True,
                                         gridspec_kw={"wspace": 0.06})
    left.barh(positions, flip_rates, color=MDM_COLOUR, height=0.6)
    for position, value in zip(positions, flip_rates):
        text = f"{value:.1f}%"
        if NEAR_COMPLETE_RATE <= value < 100:
            text = f"{value:.2f}%"
        left.text(value + 1.5, position, text, va="center", fontsize=6.5, color=TEXT_PRIMARY)
    left.set_yticks(positions)
    left.set_yticklabels(labels)
    left.set_xlim(0, 118)
    left.set_xlabel("Trials that flip within the budget (%)")
    left.set_title("(a) Flip rate", loc="left")
    for position, value in zip(positions, distance_ratios):
        finite = bool(np.isfinite(value))
        width = value if finite else 0.0
        right.barh(position, width, color=MDM_COLOUR, height=0.6)
        text = f"{value:.2f}" if finite else "failure (infinite median)"
        right.text(width + 0.03, position, text, va="center", fontsize=6.5, color=TEXT_PRIMARY)
    right.axvline(1, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    right.set_xlim(0, 2.1)
    right.set_xlabel("Flip distance / geodesic flip distance (median)")
    right.set_title("(b) Flip distance (lower is closer)", loc="left")
    save(figure, path)


def component_distances(trials: pd.DataFrame) -> np.ndarray:
    """One row per trial: flip distance of the k strongest components, k = 1 to 22."""
    columns = []
    for count in range(1, COMPONENT_COUNT + 1):
        columns.append(f"gradient_k{count:02d}_distance")
    return trials[columns].to_numpy(dtype=float)


def first_order_factors(trials: pd.DataFrame) -> np.ndarray:
    """First-order estimate of the distance factor: norm of all eigenvalues / norm of the k strongest."""
    factors = []
    for text in trials["gradient_eigenvalues"]:
        eigenvalues = np.array(text.split(), dtype=float)
        squares = np.sort(eigenvalues**2)[::-1]
        kept = np.cumsum(squares)
        total = squares.sum()
        factors.append(np.sqrt(total / kept))
    return np.array(factors)


def components_figure(directory: Path, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, 2.3))
    counts = np.arange(1, SHOWN_COMPONENT_COUNT + 1)
    for model, label, colour in COMPONENT_MODELS:
        trials = pd.read_csv(directory / f"{model}_minimal_rank_trials.csv.gz", low_memory=False)
        trials = trials[trials["minimum_margin"] == 0]
        distances = component_distances(trials)
        full_distances = distances[:, -1:]
        measured = distances / full_distances
        estimated = first_order_factors(trials)
        shown = measured[:, :SHOWN_COMPONENT_COUNT]
        first, median, third = np.quantile(shown, (0.25, 0.5, 0.75), axis=0)
        estimated_median = np.median(estimated[:, :SHOWN_COMPONENT_COUNT], axis=0)
        trial_count = len(trials)
        line_label = f"{label} ({trial_count:,} trials)"
        axis.fill_between(counts, first, third, color=colour, alpha=0.2, linewidth=0)
        axis.plot(counts, median, "-o", color=colour, linewidth=1.4, markersize=3, label=line_label)
        axis.plot(counts, estimated_median, "x", color=TEXT_PRIMARY, markersize=4, markeredgewidth=0.8)
        for count in (1, 2, 3):
            value = median[count - 1]
            text = f"{value:.2f}"
            above = model == "spdnet"
            offset = (4, 3) if above else (-3, -5)
            axis.annotate(text, (count, value), xytext=offset, textcoords="offset points", fontsize=6,
                          color=colour, ha="left" if above else "right", va="bottom" if above else "top")
        print(model, "measured", np.round(median, 3), "estimated", np.round(estimated_median, 3))
    axis.plot([], [], "x", color=TEXT_PRIMARY, markersize=4, label="First-order estimate")
    axis.axhline(1, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    axis.set_xticks(counts)
    axis.set_xlim(0.1, SHOWN_COMPONENT_COUNT + 0.4)
    axis.set_ylim(0.9, 2.15)
    axis.set_xlabel("Number of components k")
    axis.set_ylabel("Flip distance / full gradient")
    axis.legend(loc="upper right")
    save(figure, path)


def rank_two_panel(axis, trials: pd.DataFrame, title: str) -> None:
    labels = []
    for position, (column, success, label, colour) in enumerate(RANK_TWO_ROWS):
        values = ratios(trials, column, success)
        low, first, median, third, high = (quantile(values, fraction) for fraction in QUANTILES)
        infinite = int(np.isinf(values).sum())
        axis.plot([low, high], [position, position], color=colour, linewidth=1.4, solid_capstyle="round",
                  zorder=2)
        box_width = third - first
        axis.barh(position, box_width, left=first, height=0.5, color=colour, alpha=0.35, edgecolor=colour,
                  linewidth=1, zorder=3)
        axis.plot([median, median], [position - 0.25, position + 0.25], color=colour, linewidth=2, zorder=4)
        median_text = f"{median:.3f}"
        axis.text(median, position - 0.3, median_text, color=TEXT_PRIMARY, fontsize=6.5, ha="center",
                  va="bottom")
        row_label = label
        if infinite == 1:
            row_label = f"{label}\n(1 failure)"
        if infinite > 1:
            row_label = f"{label}\n({infinite} failures)"
        labels.append(row_label)
    axis.axvline(1.0, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    axis.set_xlim(0.35, 1.25)
    row_count = len(RANK_TWO_ROWS)
    axis.set_yticks(range(row_count))
    axis.set_yticklabels(labels)
    axis.set_ylim(row_count - 0.5, -0.9)
    count = len(trials)
    panel_title = f"{title} ({count:,} trials)"
    axis.set_title(panel_title, loc="left")
    axis.grid(axis="y", visible=False)


def rank_two_figure(directory: Path, path: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.3), sharex=True,
                                gridspec_kw={"hspace": 0.35})
    for axis, (model, title) in zip(axes, RANK_TWO_MODELS):
        trials = pd.read_csv(directory / f"{model}_rank_two_optimisation_trials.csv.gz")
        rank_two_panel(axis, trials, title)
    axes[1].set_xlabel("Flip distance / optimised rank-one flip distance")
    save(figure, path)


def margin_ceiling_figure(directory: Path, path: Path) -> None:
    budget = pd.read_csv(directory / "mdm_minimum_margin_budget_summary.csv")
    budget = budget[budget["scope"] == "all"]
    limit = pd.read_csv(directory / "mdm_margin_limit_summary.csv")
    limit = limit[limit["scope"] == "all"].iloc[0]
    centres = pd.read_csv(directory / "mdm_margin_limit_centres.csv")
    centres = centres.drop_duplicates(["subject", "split_seed"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.1), gridspec_kw={"wspace": 0.3})
    for kappa, colour in zip(KAPPA_VALUES, KAPPA_COLOURS):
        selected = np.isclose(budget["minimum_margin"], kappa)
        rows = budget[selected].sort_values("budget_multiplier")
        rates = 100 * rows["gradient_flip_rate"].to_numpy()
        infinite_rate = 100 * limit[f"gradient_reach_{kappa}_any_budget"]
        left.plot(rows["budget_multiplier"], rates, "-o", color=colour, linewidth=1.4, markersize=4)
        last_rate = rates[-1]
        left.plot([5, INFINITE_BUDGET_POSITION], [last_rate, infinite_rate], ":", color=colour, linewidth=1.4)
        left.plot(INFINITE_BUDGET_POSITION, infinite_rate, "D", color=colour, markersize=4.5)
        label = f"κ = {kappa:g}: {infinite_rate:.1f}%"
        label_position = INFINITE_BUDGET_POSITION + 0.25
        left.text(label_position, infinite_rate, label, va="center", fontsize=6.5, color=TEXT_PRIMARY)
    ticks = list(BUDGET_POSITIONS)
    ticks.append(INFINITE_BUDGET_POSITION)
    left.set_xticks(ticks)
    left.set_xticklabels(["×1", "×2", "×3", "×5", "∞ (limit)"])
    left.set_xlim(0.5, 10.2)
    left.set_ylim(0, 105)
    left.set_xlabel("Budget (multiple of the distance to the other class mean)")
    left.set_ylabel("Trials that reach margin κ (%)")
    left.set_title("(a) Minimum margin κ, gradient axis", loc="left")
    generator = np.random.default_rng(RANDOM_SEED)
    for subject, group in centres.groupby("subject"):
        jitter = generator.uniform(-JITTER_WIDTH, JITTER_WIDTH, len(group))
        positions = subject + jitter
        right.plot(positions, group["centre_thompson_distance"], "o", color=MDM_COLOUR, markersize=3,
                   alpha=0.8)
    for kappa, colour in zip(THOMPSON_KAPPA_VALUES, KAPPA_COLOURS[1:]):
        right.axhline(kappa, color=colour, linewidth=1, linestyle="--")
        label = f"κ = {kappa:g}"
        label_height = kappa + 0.012
        right.text(9.45, label_height, label, color=TEXT_PRIMARY, fontsize=6.5, ha="right")
    right.set_xticks(range(1, 10))
    right.set_ylim(0, None)
    right.set_xlabel("Subject (BNCI2014_001)")
    right.set_ylabel("Thompson distance between class means")
    right.set_title("(b) Best rank-one margin limit", loc="left")
    save(figure, path)


def reference_trial_figure(tables: Path, path: Path) -> None:
    """Full-rank change of the covariance, then the pattern and the filter of each component.

    The colour of a map gives the direction of the change: red for a source
    that gains power, blue for a source that loses power. Each row has its
    own scale.
    """
    import mne

    components = pd.read_csv(tables / "reference_trial_components.csv")
    change = pd.read_csv(tables / "reference_trial_full_gradient.csv", index_col="electrode")
    channel_names = list(change.index)
    channel_count = len(channel_names)
    info = montage_info(channel_names)
    labelled = np.array([name in LABELLED_ELECTRODES for name in channel_names])
    ring = {"marker": "o", "markerfacecolor": "none", "markeredgecolor": "black", "markeredgewidth": 0.7,
            "markersize": LABEL_RING_SIZE}
    figure = plt.figure(figsize=(PAGE_WIDTH, 2.3))
    matrix_axis = figure.add_axes((0.035, 0.2, 0.2, 0.61))
    change_bound = float(np.abs(change.to_numpy()).max())
    matrix_image = matrix_axis.imshow(change.to_numpy(), cmap="RdBu_r", vmin=-change_bound, vmax=change_bound)
    matrix_axis.set_xticks([])
    matrix_axis.set_yticks(range(channel_count))
    matrix_axis.set_yticklabels(channel_names, fontsize=4)
    matrix_axis.tick_params(length=0, pad=1)
    matrix_axis.grid(False)
    figure.text(0.035, 0.95, "(a) MDM, full gradient", fontsize=7, fontweight="bold", color=TEXT_PRIMARY)
    matrix_bar_axis = figure.add_axes((0.055, 0.14, 0.16, 0.025))
    matrix_bar = figure.colorbar(matrix_image, cax=matrix_bar_axis, orientation="horizontal")
    matrix_bar.set_label("Normalised change", fontsize=6, labelpad=1)
    matrix_bar.ax.tick_params(labelsize=5.5, length=2, pad=1)
    matrix_bar.outline.set_visible(False)
    map_width = 0.105
    map_height = 0.4
    for row, (energy_name, row_label) in enumerate(TRIAL_ROWS):
        bound = channel_count * float(components[energy_name].max())
        bottom = 0.43 - 0.42 * row
        for model_index, (model, model_name) in enumerate(MAP_MODELS):
            model_left = 0.275 + 0.335 * model_index
            if row == 0:
                panel = "(b)" if model == "mdm" else "(c)"
                panel_title = f"{panel} {model_name}, three strongest components"
                figure.text(model_left, 0.95, panel_title, fontsize=7, fontweight="bold", color=TEXT_PRIMARY)
            for number in range(1, TRIAL_COMPONENT_COUNT + 1):
                selected = (components["model"] == model) & (components["component"] == number)
                rows = components[selected]
                assert list(rows["electrode"]) == channel_names, model
                left = model_left + (map_width + 0.002) * (number - 1)
                axis = figure.add_axes((left, bottom, map_width, map_height))
                sign = np.sign(rows["eigenvalue"].iloc[0])
                values = sign * channel_count * rows[energy_name].to_numpy()
                image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False, cmap="RdBu_r",
                                                vlim=(-bound, bound), contours=0, sensors="k.", mask=labelled,
                                                mask_params=ring, extrapolate="local")
                for line in axis.lines:
                    if line.get_marker() == ".":
                        line.set_markersize(SENSOR_SIZE)
                if row == 0:
                    power_factor = rows["power_factor"].iloc[0]
                    title = f"{number}: power × {power_factor:.2f}"
                    title_centre = left + map_width / 2
                    figure.text(title_centre, 0.865, title, fontsize=6, ha="center", color=TEXT_PRIMARY)
        label_height = bottom + map_height / 2
        figure.text(0.265, label_height, row_label, rotation=90, ha="center", va="center", fontsize=6.5,
                    fontweight="bold", color=TEXT_PRIMARY)
        bar_axis = figure.add_axes((0.945, bottom + 0.06, 0.009, map_height - 0.12))
        colour_bar = figure.colorbar(image, cax=bar_axis)
        tick = int(0.8 * bound)
        colour_bar.set_ticks([-tick, 0, tick], labels=[f"{tick} (loss)", "0", f"{tick} (gain)"])
        colour_bar.ax.tick_params(labelsize=5.5, length=2, pad=1)
        colour_bar.outline.set_visible(False)
    save(figure, path)


def scalp_maps_figure(directory: Path, path: Path) -> None:
    import mne

    panels = []
    for dataset, prefix in MAP_DATASETS:
        for model, model_name in MAP_MODELS:
            file = directory / f"{prefix}{model}_electrode_maps_electrodes.csv"
            electrodes = pd.read_csv(file, dtype={"scope": str})
            panels.append((dataset, model_name, electrodes))
    row_count = len(MAP_COLUMNS)
    column_count = len(panels)
    figure, axes = plt.subplots(row_count, column_count, figsize=(PAGE_WIDTH, 3.6), squeeze=False,
                                gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    # The maps are in units of the energy of a uniform distribution.
    panel_maps = []
    bound = 0.0
    for _, _, electrodes in panels:
        maps = []
        for name, _ in MAP_COLUMNS:
            names, energies, _ = pooled_map(electrodes, name)
            uniform_energy = 1 / len(names)
            values = energies / uniform_energy
            maps.append((names, values))
            maximum = float(np.max(values))
            bound = max(bound, maximum)
        panel_maps.append(maps)
    for column, ((dataset, model_name, _), maps) in enumerate(zip(panels, panel_maps)):
        for row, ((names, values), (_, label)) in enumerate(zip(maps, MAP_COLUMNS)):
            axis = axes[row, column]
            info = montage_info(names)
            labelled = np.array([name in LABELLED_ELECTRODES for name in names])
            ring = {"marker": "o", "markerfacecolor": "none", "markeredgecolor": SPDNET_COLOUR,
                    "markeredgewidth": 0.8, "markersize": LABEL_RING_SIZE}
            image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False, cmap="Reds", vlim=(0, bound),
                                            contours=0, sensors="k.", mask=labelled, mask_params=ring,
                                            extrapolate="local")
            for line in axis.lines:
                if line.get_marker() == ".":
                    line.set_markersize(SENSOR_SIZE)
            if row == 0:
                title = f"{model_name}\n{dataset}"
                axis.set_title(title, fontsize=6.5)
            if column == 0:
                axis.text(-0.12, 0.5, label, rotation=90, ha="center", va="center", transform=axis.transAxes,
                          fontsize=6.5, fontweight="bold", color=TEXT_PRIMARY)
    colour_bar = figure.colorbar(image, ax=axes, shrink=0.6, aspect=30, pad=0.015)
    colour_bar.set_label("Energy / uniform energy")
    colour_bar.outline.set_visible(False)
    save(figure, path)


def montage_figure(directory: Path, path: Path) -> None:
    readings = pd.read_csv(directory / "control20_readings.csv")
    panel_count = len(MONTAGE_PANELS)
    figure, axes = plt.subplots(1, panel_count, figsize=(PAGE_WIDTH, 2.3), gridspec_kw={"wspace": 0.6})
    for axis, (panel_title, measures) in zip(axes, MONTAGE_PANELS):
        tick_positions = []
        tick_labels = []
        position = 0
        for dataset in MONTAGE_DATASETS:
            for measure, measure_label, factor in measures:
                selected = readings[(readings["dataset"] == dataset) & (readings["measure"] == measure)]
                if selected.empty:
                    continue
                row = selected.iloc[0]
                for offset, (name, _, colour) in enumerate(DIFFERENCE_NAMES):
                    difference = factor * row[f"{name}_difference"]
                    lower = factor * row[f"{name}_lower_95"]
                    upper = factor * row[f"{name}_upper_95"]
                    height = position - 0.22 * (offset - 1)
                    lower_error = difference - lower
                    upper_error = upper - difference
                    error = [[lower_error], [upper_error]]
                    shown = row[f"{name}_shown_sign"] != 0
                    face = colour if shown else "white"
                    axis.errorbar(difference, height, xerr=error, fmt="o", color=colour, markerfacecolor=face,
                                  markersize=3.5, capsize=1.8, linewidth=1)
                reading = READING_NAMES[row["reading"]]
                tick_positions.append(position)
                tick_label = f"{dataset}, {measure_label}\n({reading})"
                tick_labels.append(tick_label)
                position -= 1
        axis.axvline(0, color=TEXT_SECONDARY, linestyle="--", linewidth=0.8)
        axis.set_yticks(tick_positions)
        axis.set_yticklabels(tick_labels, fontsize=6)
        axis.set_title(panel_title, loc="left", fontsize=6.8)
        axis.grid(axis="y", visible=False)
    handles = []
    for name, label, colour in DIFFERENCE_NAMES:
        handle = plt.Line2D([], [], marker="o", linestyle="", color=colour, label=label)
        handles.append(handle)
    figure.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(figure, path)


def main(arguments=None) -> None:
    repository = Path(__file__).resolve().parents[1]
    default_results = repository / "results" / "sweeps"
    default_tables = repository / "memo" / "tables"
    default_output = repository / "memo" / "figures"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-directory", type=Path, default=default_results)
    parser.add_argument("--tables-directory", type=Path, default=default_tables)
    parser.add_argument("--output-directory", type=Path, default=default_output)
    options = parser.parse_args(arguments)
    directory = options.results_directory
    output = options.output_directory
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    directions_figure(directory, output / "mdm-directions.pdf")
    components_figure(directory, output / "components.pdf")
    reference_trial_figure(options.tables_directory, output / "reference-trial.pdf")
    rank_two_figure(directory, output / "rank-two.pdf")
    margin_ceiling_figure(directory, output / "margin-ceiling.pdf")
    scalp_maps_figure(directory, output / "scalp-maps.pdf")
    montage_figure(directory, output / "montage-differences.pdf")
    comparisons = pd.read_csv(directory / "explanation_checks_comparisons.csv")
    figure = plausibility_figure(comparisons, ENGLISH, (PAGE_WIDTH, 3.9))
    save(figure, output / "plausibility.pdf")
    comparisons = pd.read_csv(directory / "mixed_directions_comparisons.csv")
    figure = mixed_directions_figure(comparisons, MIXED_ENGLISH, (PAGE_WIDTH, 3.4))
    save(figure, output / "mixed-directions.pdf")
    save(class_pairs_figure(directory, PAIRS_ENGLISH, (PAGE_WIDTH, 5.0), 7), output / "class-pairs.pdf")
    figure = simulated_sources_figure(directory, SOURCES_ENGLISH, (PAGE_WIDTH, 3.0), 6.5)
    save(figure, output / "simulated-sources.pdf")


if __name__ == "__main__":
    main()
