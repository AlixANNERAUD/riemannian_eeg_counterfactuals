"""Job 6: signed axes and rank-two counterfactual of the SPDNet margin gradient.

Same grid, network and budget as job 3 (`spdnet_directions`): the SPDNet is
trained on the CPU, frozen in float64, and each test trial that the frozen
network classifies correctly is moved toward the other class. Budget: 1x the
AIRM distance to the opposite MDM centre.

Let G be the SPDNet margin gradient in the whitened coordinates of the trial,
and (lambda_1, u_1), (lambda_2, u_2) its two eigenpairs of largest
``|lambda|`` (``|lambda_1| >= |lambda_2|``), with their signs. Flip distance
(grid of 65 points, then bisection to 1e-6) of four directions:

- ``gradient``: G (all axes, as in job 3);
- ``first_axis``: lambda_1 u_1 u_1ᵀ (the ``gradient_rank1`` direction of job 3);
- ``second_axis``: lambda_2 u_2 u_2ᵀ;
- ``rank_two``: lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ, the part of G in the
  plane of the two axes, with the signs and the weights of G. It is the
  steepest direction of this plane for the margin, to first order.

Columns ``<direction>_slope``: first-order slope of the margin along the
direction, <G, D> / ||D||: |lambda_1|, |lambda_2|, sqrt(lambda_1^2 + lambda_2^2)
and ||G||.

For every trial, the MDM margin gradient toward the same target class gives
the signed eigenvalue ``mdm_eigenvalue`` and the axis ``mdm_axis`` of its
strongest eigenpair. ``cosine_first_axis`` and ``cosine_second_axis`` are
``|cos|`` between u_1, u_2 and the MDM axis. ``matching_axis`` (1 or 2) is the
SPDNet axis with the larger ``|cos|``, and ``matching_axis_same_sign`` tells
whether its eigenvalue has the sign of ``mdm_eigenvalue``. Job 3 reports these
cosines only for the trials that the MDM also classifies correctly
(``mdm_correct``); this job computes them for all trials and keeps the flag.

The axes ``first_axis``, ``second_axis`` and ``mdm_axis`` are written as 22
space-separated numbers. The sign of an axis vector is arbitrary (u and -u give
the same direction u uᵀ).
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.spdnet_directions import prepare_spdnet_task

RANK_TWO_DIRECTIONS = ("gradient", "first_axis", "second_axis", "rank_two")


def format_vector(vector) -> str:
    """Vector as space-separated numbers with 10 significant digits."""
    return " ".join(f"{value:.10g}" for value in np.asarray(vector, dtype=float))


def signed_axes(gradient) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and eigenvectors of a symmetric matrix, sorted by decreasing ``|eigenvalue|``."""
    eigenvalues, vectors = np.linalg.eigh(gradient)
    order = np.argsort(np.abs(eigenvalues))[::-1]
    return eigenvalues[order], vectors[:, order]


def rank_two_directions(gradient) -> tuple[dict, dict]:
    """The four directions of the job and the axes of the gradient."""
    eigenvalues, vectors = signed_axes(gradient)
    first = eigenvalues[0] * np.outer(vectors[:, 0], vectors[:, 0])
    second = eigenvalues[1] * np.outer(vectors[:, 1], vectors[:, 1])
    directions = {"gradient": gradient, "first_axis": first, "second_axis": second, "rank_two": first + second}
    axes = {"eigenvalues": eigenvalues, "first_axis": vectors[:, 0], "second_axis": vectors[:, 1]}
    return directions, axes


def axis_match(first_axis, second_axis, eigenvalues, mdm_axis, mdm_eigenvalue) -> dict:
    """Which SPDNet axis matches the MDM axis, and does it have the sign of the MDM eigenvalue."""
    first = float(abs(first_axis @ mdm_axis))
    second = float(abs(second_axis @ mdm_axis))
    matching = 1 if first >= second else 2
    matching_sign = float(np.sign(eigenvalues[matching - 1]))
    return {
        "cosine_first_axis": first,
        "cosine_second_axis": second,
        "cosine_plane": float(np.hypot(first, second)),
        "matching_axis": matching,
        "matching_axis_sign": matching_sign,
        "matching_axis_same_sign": bool(matching_sign == np.sign(mdm_eigenvalue)),
        "first_axis_same_sign": bool(np.sign(eigenvalues[0]) == np.sign(mdm_eigenvalue)),
    }


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from utilities.counterfactuals import dominant_rank_one, mdm_margin_gradient, whitened_log
    from utilities.spdnet_counterfactuals import (
        search_target_on_ray_spdnet, spdnet_margin, spdnet_margin_gradient,
    )

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, mdm, encoder = task["model"], task["mdm"], task["encoder"]
    X_test, y_test, y_test_int = task["X_test"], task["y_test"], task["y_test_int"]
    predictions = task["float64_predictions"]
    search = dict(grid_size=common.GRID_SIZE, tolerance=common.DISTANCE_TOLERANCE)

    rows = []
    for index in np.flatnonzero(predictions == y_test_int):
        C, target = X_test[index], 1 - int(predictions[index])
        row = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
               "initial_class": int(predictions[index]), "target_class": target,
               "mdm_correct": bool(task["mdm_predictions"][index] == y_test[index]),
               "status": "ok", "error": ""}
        for name in RANK_TWO_DIRECTIONS:
            row[f"{name}_success"], row[f"{name}_distance"] = False, np.nan
        try:
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))
            gradient = spdnet_margin_gradient(model, C, target)
            directions, axes = rank_two_directions(gradient)
            eigenvalues = axes["eigenvalues"]
            mdm_eigenvalue, mdm_axis, _ = dominant_rank_one(mdm_margin_gradient(mdm, C, encoder.classes_[target]))
            row.update(
                budget=budget, initial_margin=spdnet_margin(model, C, target),
                first_eigenvalue=float(eigenvalues[0]), second_eigenvalue=float(eigenvalues[1]),
                third_eigenvalue=float(eigenvalues[2]) if len(eigenvalues) > 2 else np.nan,
                spectral_gap=float((abs(eigenvalues[0]) - abs(eigenvalues[1])) / abs(eigenvalues[0])),
                opposite_signs=bool(np.sign(eigenvalues[0]) != np.sign(eigenvalues[1])),
                rank_two_share=float(np.hypot(eigenvalues[0], eigenvalues[1]) / np.linalg.norm(gradient)),
                gradient_slope=float(np.linalg.norm(gradient)),
                first_axis_slope=float(abs(eigenvalues[0])),
                second_axis_slope=float(abs(eigenvalues[1])),
                rank_two_slope=float(np.hypot(eigenvalues[0], eigenvalues[1])),
                mdm_eigenvalue=float(mdm_eigenvalue),
                **axis_match(axes["first_axis"], axes["second_axis"], eigenvalues, mdm_axis, mdm_eigenvalue),
                first_axis=format_vector(axes["first_axis"]),
                second_axis=format_vector(axes["second_axis"]),
                mdm_axis=format_vector(mdm_axis),
            )
            for name, direction in directions.items():
                result = search_target_on_ray_spdnet(model, C, direction, target, budget, **search)
                row[f"{name}_success"] = result["success"]
                row[f"{name}_distance"] = result["distance"] if result["success"] else np.nan
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
        row.update(task["task_columns"])
        rows.append(row)
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-rank-two", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
