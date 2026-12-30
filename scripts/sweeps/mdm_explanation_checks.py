"""Batch 15: explanation checks of the MDM counterfactuals for one subject and one 80/20 split.

Same MDM, splits and trials as job 20 (`mdm_electrode_maps`): one MDM per
subject and split, every correctly classified test trial.
`scripts.sweeps.explanation_check_rows` lists the directions, stops and rows.
The protocol and the criteria are in results/sweeps/README.md, section 25.
"""

from __future__ import annotations

from scripts.sweeps import common


def compute(data, subject: int, split_seed: int, mixed: bool = False) -> list[dict]:
    from pyriemann.classification import MDM

    from scripts.sweeps.explanation_check_rows import task_rows
    from scripts.sweeps.mdm_electrode_maps import channel_names
    from scripts.sweeps.mdm_minimal_rank import margin_functions
    from utilities.counterfactuals import centres_by_label

    covariances, labels, train_index, test_index = common.split_subject(data, subject, split_seed)
    names = channel_names(data, covariances.shape[1])
    X_train, X_test = covariances[train_index], covariances[test_index]
    y_train, y_test = labels[train_index], labels[test_index]
    model = MDM(metric="riemann").fit(X_train, y_train)

    def functions(target):
        margins, gradient, _ = margin_functions(model, target)
        return margins, gradient

    return task_rows(subject, X_train, y_train, X_test, y_test, model.predict(X_test), test_index,
                     centres_by_label(model), functions, names, mixed)


def main(arguments=None) -> None:
    common.run_task("mdm-explanation-checks", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
