"""Job 20: electrode maps of the MDM counterfactuals for one subject and one 80/20 split.

Same MDM, splits, trials and budget as job 1 (`mdm_directions`): one MDM per
subject and split, every correctly classified test trial, budget = AIRM
distance to the opposite class centre, minimum margin 0. Three directions,
each searched with `search_target_on_ray` and the settings of job 1, so the
flip distances are the distances of job 1:

- ``reference``: the geodesic toward the opposite class centre (full rank);
- ``gradient``: the margin gradient (full rank);
- ``gradient_rank1``: the strongest axis of the gradient (rank one, method 1).

One row per trial and direction. `scripts.sweeps.electrode_map_rows` lists
the columns of the electrode maps (Riemannian share of each electrode, power
change in dB, normalised pattern and filter, pattern of a random axis).

Other columns: ``trial_index``, ``subject_trial_index``, ``initial_class``,
``target_class``, ``target_name`` (class labels of the dataset), ``status``,
``error`` and ``test_accuracy``.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common


def channel_names(data, n_channels: int) -> list[str]:
    """Electrode names of the covariance file (``E01``, ... if the file has none)."""
    if "channel_names" in data:
        return [str(name) for name in data["channel_names"]]
    return [f"E{index + 1:02d}" for index in range(n_channels)]


def compute(data, subject: int, split_seed: int) -> list[dict]:
    from scripts.sweeps.electrode_map_rows import gradient_directions, random_axis, trial_rows
    from utilities.counterfactuals import (
        _target_index, mdm_margin_gradient, search_target_on_ray, whitened_log,
    )

    model, X_test, y_test, test_index, accuracy = common.fit_subject_mdm(data, subject, split_seed)
    names = channel_names(data, X_test.shape[1])

    rows = []
    for C, target, trial in common.correct_mdm_trials(model, X_test, y_test, test_index):
        trial["target_name"] = target
        try:
            reference = whitened_log(C, model.covmeans_[_target_index(model, target)])
            budget = float(np.linalg.norm(reference, "fro"))

            def search(S):
                return search_target_on_ray(model, C, S, target, budget, grid_size=common.GRID_SIZE,
                                            tolerance=common.DISTANCE_TOLERANCE)

            directions = gradient_directions(mdm_margin_gradient(model, C, target), reference)
            axis = random_axis(common.RANDOM_DIRECTION_SEED, trial["trial_index"], len(C))
            for row in trial_rows(C, directions, search, budget, names, axis):
                rows.append({**trial, **row, "status": "ok", "error": ""})
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            rows.append({**trial, "status": "error", "error": f"{type(error).__name__}: {error}"})
    for row in rows:
        row["test_accuracy"] = accuracy
    return rows


def main(arguments=None) -> None:
    common.run_task("mdm-electrode-maps", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
