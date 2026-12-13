"""Job 21: electrode maps of the SPDNet counterfactuals for one subject, one split and one network seed.

Same networks, trials and budget as job 3 (`spdnet_directions`): the SPDNet
is trained on the CPU and frozen in float64, every test trial that the
frozen network classifies correctly is moved toward the other class, budget
= AIRM distance to the opposite MDM centre, minimum margin 0. Two
directions, each searched with `search_target_on_ray_spdnet` and the
settings of job 3, so the flip distances are the distances of job 3:

- ``gradient``: the margin gradient (full rank);
- ``gradient_rank1``: the strongest axis of the gradient (rank one, method 1).

One row per trial and direction. `scripts.sweeps.electrode_map_rows` lists
the columns of the electrode maps.

Other columns: ``trial_index``, ``subject_trial_index``, ``initial_class``
and ``target_class`` (integer codes of the network, 0 = ``left_hand``),
``target_name`` (class label), ``mdm_correct``, ``status``, ``error`` and
the task columns of job 3.
"""

from __future__ import annotations

import numpy as np

from scripts.sweeps import common
from scripts.sweeps.mdm_electrode_maps import channel_names
from scripts.sweeps.spdnet_directions import prepare_spdnet_task


def compute(data, subject: int, split_seed: int, network_seed: int) -> list[dict]:
    from scripts.sweeps.electrode_map_rows import gradient_directions, random_axis, trial_rows
    from utilities.counterfactuals import whitened_log
    from utilities.covariances import validate_covariances
    from utilities.spdnet_counterfactuals import search_target_on_ray_spdnet, spdnet_logits, spdnet_margin_gradient

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, encoder = task["model"], task["encoder"]
    y_test, y_test_int = task["y_test"], task["y_test_int"]
    # Same matrices and predictions as `compare_spdnet_directions` (job 3).
    X_test = validate_covariances(task["X_test"])
    predictions = spdnet_logits(model, X_test).argmax(axis=1)
    names = channel_names(data, X_test.shape[1])

    rows = []
    for index in np.flatnonzero(predictions == y_test_int):
        C, target = X_test[index], 1 - int(predictions[index])
        trial = {"trial_index": int(index), "subject_trial_index": int(task["test_index"][index]),
                 "initial_class": int(predictions[index]), "target_class": target,
                 "target_name": str(encoder.classes_[target]),
                 "mdm_correct": bool(task["mdm_predictions"][index] == y_test[index])}
        try:
            budget = float(np.linalg.norm(whitened_log(C, task["centres"][target])))

            def search(S):
                return search_target_on_ray_spdnet(model, C, S, target, budget, grid_size=common.GRID_SIZE,
                                                   tolerance=common.DISTANCE_TOLERANCE)

            directions = gradient_directions(spdnet_margin_gradient(model, C, target))
            axis = random_axis(common.RANDOM_DIRECTION_SEED, int(index), len(C))
            for row in trial_rows(C, directions, search, budget, names, axis):
                rows.append({**trial, **row, "status": "ok", "error": ""})
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, RuntimeError) as error:
            rows.append({**trial, "status": "error", "error": f"{type(error).__name__}: {error}"})
    for row in rows:
        row.update(task["task_columns"])
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-electrode-maps", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
