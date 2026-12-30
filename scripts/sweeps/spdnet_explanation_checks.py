"""Batch 15: explanation checks of the SPDNet counterfactuals for one subject, split and network seed.

Same networks and trials as job 21 (`spdnet_electrode_maps`): the SPDNet is
trained on the CPU and frozen in float64, every test trial that the frozen
network classifies correctly. M_t and delta(C, M_t) come from the MDM of the
same split. `scripts.sweeps.explanation_check_rows` lists the directions,
stops and rows. The split row also has the task columns of job 3.
"""

from __future__ import annotations

from scripts.sweeps import common
from scripts.sweeps.spdnet_directions import prepare_spdnet_task


def compute(data, subject: int, split_seed: int, network_seed: int, mixed: bool = False) -> list[dict]:
    from scripts.sweeps.explanation_check_rows import task_rows
    from scripts.sweeps.mdm_electrode_maps import channel_names
    from scripts.sweeps.spdnet_minimal_rank import margin_functions
    from utilities.covariances import validate_covariances

    task = prepare_spdnet_task(data, subject, split_seed, network_seed)
    model, network, encoder = task["model"], task["network"], task["encoder"]
    covariances, labels = common.subject_trials(data, subject)
    train_index = task["train_index"]
    # Same matrices and predictions as `compare_spdnet_directions` (job 3).
    X_test = validate_covariances(task["X_test"])
    predictions = encoder.classes_[task["float64_predictions"]]
    classes = [str(name) for name in encoder.classes_]
    centres = {name: task["centres"][code] for code, name in enumerate(classes)}

    def functions(target):
        margins, gradient, _ = margin_functions(model, network, classes.index(target))
        return margins, gradient

    rows = task_rows(subject, covariances[train_index], labels[train_index], X_test, task["y_test"],
                     predictions, task["test_index"], centres, functions,
                     channel_names(data, X_test.shape[1]), mixed)
    rows[-1].update(task["task_columns"])
    return rows


def main(arguments=None) -> None:
    common.run_task("spdnet-explanation-checks", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
