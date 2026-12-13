"""Figures that several notebooks draw: matrices, confusion matrix, ratios and scalp maps."""

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from utilities.counterfactuals import pattern_and_filter


def plot_matrix_maps(matrices: dict, channel_names, colorbar_label: str, *, panel_size=(6.5, 6), title=None):
    """Draw several electrode-by-electrode matrices side by side on one colour scale.

    `matrices` maps a panel title to a square matrix. The colour scale is
    symmetric around zero and the same for every panel. Only the last panel
    has a colour bar.
    """
    limit = max(np.abs(matrix).max() for matrix in matrices.values())
    n_panels = len(matrices)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(panel_size[0] * n_panels, panel_size[1]), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for position, (ax, (name, matrix)) in enumerate(zip(axes, matrices.items())):
        sns.heatmap(
            matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, square=True,
            xticklabels=channel_names, yticklabels=channel_names, ax=ax,
            cbar=position == n_panels - 1, cbar_kws={"label": colorbar_label},
        )
        ax.set_title(name, fontsize=10)
        ax.tick_params(axis="x", rotation=90)
    if title is not None:
        fig.suptitle(title)
    return fig, axes


def plot_confusion_matrix(y_true, y_pred, labels, ax=None, title=None):
    """Draw the confusion matrix (row: true class, column: predicted class) with its counts."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4), constrained_layout=True)
    display = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, ax=ax, colorbar=False, cmap="Blues"
    )
    ax.grid(False)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    if title is not None:
        ax.set_title(title)
    return display


def plot_diagonal_scatter(data, x, y, ax, *, hue=None, upper=None, **scatter_arguments):
    """Scatter plot with the dashed line y = x. A point under the line has a smaller y than x."""
    sns.scatterplot(data=data, x=x, y=y, hue=hue, ax=ax, **scatter_arguments)
    if upper is None:
        upper = data[[x, y]].max().max() * 1.05
    ax.plot([0, upper], [0, upper], "k--", linewidth=0.8)


def plot_ratio_boxplot(ratios: dict, ax, ylabel: str, title: str):
    """Box plot of ratios on a logarithmic axis, with the line ratio = 1.

    `ratios` maps a name to a `pandas.Series`. Missing values are dropped and
    the number of ratios that remain is written under each name.
    """
    frames = []
    for name, series in ratios.items():
        kept = series.dropna()
        label = f"{name}\nn={len(kept)}"
        frames.append(pd.DataFrame({"method": label, "ratio": kept.to_numpy()}))
    frame = pd.concat(frames, ignore_index=True)
    sns.boxplot(data=frame, x="method", y="ratio", ax=ax)
    ax.set_yscale("log")
    ax.axhline(1, color="black", linestyle="--", linewidth=0.8)
    ax.set(xlabel="", ylabel=ylabel, title=title)


def plot_weight_distribution(weights, groups, channel_names, ax, *, ylabel: str, title: str):
    """Bar plot of the weight of each electrode, per group of trials.

    `weights` has one row per trial and one column per electrode. `groups[i]`
    is the group of trial `i`. A bar is the mean over the trials of a group and
    a line goes from the 25th to the 75th percentile.
    """
    frame = pd.DataFrame(weights, columns=channel_names)
    frame["groupe"] = np.asarray(groups)
    long_frame = frame.melt(id_vars="groupe", var_name="electrode", value_name="weight")
    sns.barplot(
        data=long_frame, x="electrode", y="weight", hue="groupe",
        errorbar=("pi", 50), capsize=0.04, ax=ax,
    )
    ax.tick_params(axis="x", rotation=90)
    ax.set(ylabel=ylabel, title=title)


def plot_scalp_maps(maps: dict, info, *, title=None, panel_size: float = 3.2):
    """Draw scalp maps of electrode weights, one panel per entry of `maps`.

    `maps` maps a panel title to one weight per electrode, in the order of
    `info.ch_names`. `info` is the `mne.Info` of the recording, with the
    electrode positions. All panels share the colour scale, from zero to the
    largest weight.
    """
    upper = max(np.max(values) for values in maps.values())
    n_panels = len(maps)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(panel_size * n_panels, panel_size + 0.4), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, (name, values) in zip(axes, maps.items()):
        mne.viz.plot_topomap(
            np.asarray(values), info, axes=ax, show=False, cmap="Reds", vlim=(0, upper),
            names=info.ch_names, sensors=True,
        )
        ax.set_title(name, fontsize=10)
    if title is not None:
        fig.suptitle(title)
    return fig, axes


def plot_traces(times, traces: dict, *, ylabel: str, xlabel: str = "Temps (s)", ncols: int = 1,
                panel_size=(12, 1.8), title=None):
    """Draw one signal per panel, with a shared time axis.

    `traces` maps a panel title to a signal with one value per entry of
    `times`. The panels fill a grid of `ncols` columns, row after row.
    """
    n_panels = len(traces)
    n_rows = -(-n_panels // ncols)
    fig, axes = plt.subplots(
        n_rows, ncols, figsize=(panel_size[0], panel_size[1] * n_rows), sharex=True,
        constrained_layout=True, squeeze=False,
    )
    for ax, (name, signal) in zip(axes.flat, traces.items()):
        sns.lineplot(x=times, y=signal, ax=ax, linewidth=0.8, estimator=None)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    if title is not None:
        fig.suptitle(title)
    return fig, axes


def plot_pattern_filter_bars(C, axes: dict, channel_names, *, figsize=(13, 7)):
    """Bar plots of the pattern `v` and of the filter `w` of several axes, for one trial.

    `axes` maps a name to a unit axis `u` (whitened coordinates of the trial
    `C`). The top panel shows the pattern `v = C^1/2 u`. The bottom panel shows
    the filter `w = C^-1/2 u`. Each profile is normalised: its sum is 1.
    """
    rows = []
    for axis_name, u in axes.items():
        pattern, filter_vector = pattern_and_filter(C, u)
        pattern_profile = pattern**2 / np.sum(pattern**2)
        filter_profile = filter_vector**2 / np.sum(filter_vector**2)
        for electrode, pattern_weight, filter_weight in zip(channel_names, pattern_profile, filter_profile):
            rows.append({"electrode": electrode, "axe": axis_name, "vecteur": "motif v", "weight": pattern_weight})
            rows.append({"electrode": electrode, "axe": axis_name, "vecteur": "filtre w", "weight": filter_weight})
    frame = pd.DataFrame(rows)
    fig, panels = plt.subplots(2, 1, figsize=figsize, constrained_layout=True, sharex=True)
    for ax, vector_name in zip(panels, ("motif v", "filtre w")):
        subset = frame.loc[frame["vecteur"] == vector_name]
        sns.barplot(data=subset, x="electrode", y="weight", hue="axe", errorbar=None, ax=ax)
        ax.set(ylabel="Poids normalisé", title=vector_name)
    panels[1].tick_params(axis="x", rotation=90)
    return fig
