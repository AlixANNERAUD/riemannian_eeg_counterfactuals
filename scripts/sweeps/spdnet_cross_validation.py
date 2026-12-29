"""Job 2: SPDNet and MDM on one fold of the 3-fold cross-validation, for one network seed.

Protocol of notebook 06, section 2: `split_stratified_folds` (3 folds,
``random_state=42``), a new network for each fold (`build_spdnet` and
`train_spdnet` with the same seed, 90 epochs, learning rate 1e-3, batches of
8, StepLR(20, 0.9)), scores of the final epoch. The MDM is fitted on the same
fold. Training runs on the CPU.
"""

from __future__ import annotations

from scripts.sweeps import common


def train_network(X_train, y_train_int, n_outputs: int, network_seed: int) -> tuple:
    """Train a new SPDNet of notebook 06 on the CPU. Returns the network, the losses and the seconds."""
    from utilities.classification.spdnet import build_spdnet, train_spdnet

    network = build_spdnet(input_dim=X_train.shape[1], n_outputs=n_outputs, seed=network_seed)
    return train_spdnet(
        network, X_train, y_train_int, epochs=common.EPOCHS, learning_rate=common.LEARNING_RATE,
        batch_size=common.BATCH_SIZE, lr_step=common.LR_STEP, lr_gamma=common.LR_GAMMA,
        seed=network_seed, device="cpu",
    )


def train_and_predict(X_train, y_train, X_test, network_seed: int):
    """Train the SPDNet of notebook 06 on the CPU and predict class labels."""
    from sklearn.preprocessing import LabelEncoder

    from utilities.classification.spdnet import predict_spdnet

    encoder = LabelEncoder().fit(y_train)
    n_outputs = len(encoder.classes_)
    model, losses, seconds = train_network(X_train, encoder.transform(y_train), n_outputs, network_seed)
    predictions = encoder.inverse_transform(predict_spdnet(model, X_test, device="cpu"))
    return predictions, losses, seconds


def compute(data, subject: int, fold: int, network_seed: int) -> list[dict]:
    from utilities.classification.mdm import evaluate_mdm
    from utilities.classification.metrics import classification_metrics
    from utilities.preprocessing import split_stratified_folds

    covariances, labels = common.subject_trials(data, subject)
    folds = split_stratified_folds(labels, n_splits=common.FOLDS, random_state=common.FOLD_SEED)
    train_index, test_index = folds[fold]
    X_train, y_train = covariances[train_index], labels[train_index]
    X_test, y_test = covariances[test_index], labels[test_index]

    spdnet_predictions, losses, seconds = train_and_predict(X_train, y_train, X_test, network_seed)
    spdnet_metrics = classification_metrics(y_test, spdnet_predictions)
    _, mdm_predictions, _ = evaluate_mdm(X_train, y_train, X_test)
    mdm_metrics = classification_metrics(y_test, mdm_predictions)
    return [{
        "train_trials": len(train_index),
        "test_trials": len(test_index),
        "spdnet_accuracy": spdnet_metrics["accuracy"],
        "spdnet_balanced_accuracy": spdnet_metrics["balanced_accuracy"],
        "mdm_accuracy": mdm_metrics["accuracy"],
        "mdm_balanced_accuracy": mdm_metrics["balanced_accuracy"],
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "training_seconds": seconds,
    }]


def main(arguments=None) -> None:
    common.run_task("spdnet-cross-validation", __doc__.splitlines()[0], compute, arguments)


if __name__ == "__main__":
    main()
