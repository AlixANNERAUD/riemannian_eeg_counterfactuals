"""Accuracy of the within-subject SPDNet protocol of Dimitri, run with his own code.

The code is the one of the repository ``spdnet-adversarial-attacks`` (``SPDNet/model.py``,
``utils.py``) and the call of the cell "All subject tests" of ``train.ipynb``:

    model = SPDNetModel(n_classes=2, bimap_dims=[22, 16], channels=[1, 1])
    train(model, get_loader_subjects(subject), epochs=90, folds=3, adversarial=False, lr=0.001)

The script imports his modules from a clone of his repository. It does not change them and
it does not write bytecode there. His protocol is kept as written:

- ``StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`` over the trials of one
  subject, both sessions mixed;
- one network for the three folds, trained again from the weights of the previous fold
  (``train`` builds only the optimiser and the scheduler again);
- the accuracy of a fold is the best accuracy of the test fold over the epochs;
- training of a fold stops 21 epochs after the last improvement of the test accuracy.

Changes needed to run his code (the same five for every subject):

1. ``include_covariances=True``. His notebook builds the model without it, but his
   ``get_loader_subjects`` returns the raw signals (288, 22, 1001), so the model fails with a
   shape error in ``BiMap``. His own cell for the cross-subject models passes ``True``.
2. A seed (``torch.manual_seed``). His code has none, so every run gives other numbers.
3. A recorder around ``accuracy_score`` and ``RiemannianAdam`` in ``SPDNet.model``. ``train``
   returns only the best accuracy of each fold. The recorder keeps the test accuracy of every
   epoch, so that the accuracy of the last epoch can be reported next to the best one.
4. The working directory is a scratch directory, because ``train`` writes ``models/`` and
   ``data/`` in it.
5. A gradient that is defined for repeated eigenvalues. ``BatchNormSPD`` starts with the
   identity matrix as weight and takes its matrix square root with ``geoopt.linalg.sym_sqrtm``.
   The automatic gradient of the eigendecomposition divides by the difference of two
   eigenvalues. The eigenvalues of the identity are exactly equal, so with PyTorch 2.14.1
   (the version tested here) the gradient of the weight is ``nan`` at the first step, and the
   weight is ``nan`` after it. This is probably not specific to this machine (CPU, aarch64).
   The identity weight was added in his commit 09981f8, after the date of his saved outputs,
   so his published version may never have trained in its final form.
   ``symmetric_function`` below computes the same gradient with the derivative of the function
   on the repeated eigenvalues. When the eigenvalues differ, it gives the same gradient as the
   automatic one (relative difference below 1e-13). Where rounding makes two eigenvalues
   slightly different, the automatic gradient is finite but noisy, and the effect of this
   difference on the training is not measured.

Two options go beyond his protocol, to measure what each of his choices changes. Both are off by
default, and the default run is his protocol:

- ``--no-early-stopping`` trains every fold for the full number of epochs. A copy of his
  ``model.py`` is made in the working directory, with the one line
  ``if e - last_best_epoch > 20: break`` disabled. Without it, the last epoch is epoch 90.
- ``--fresh-network`` initialises the network again at the start of folds 2 and 3.

Dependencies: ``geoopt`` (not in the project environment), ``torch``, ``moabb``.
Run one subject per process to limit the memory:

    python -m scripts.baselines.dimitri_spdnet --subject 1 --seed 0 \\
        --working-directory ~/.cache/riemannian-eeg-counterfactuals-scratch-baselines/work \\
        --output ~/.cache/riemannian-eeg-counterfactuals-scratch-baselines/outputs/as-written_seed0_subject1.csv

The name of the output file must be ``<variant>_seed<seed>_subject<subject>.csv``, with the
variant ``as-written`` (no option), ``full-epochs`` (``--no-early-stopping``) or
``fresh-network`` (``--no-early-stopping --fresh-network``). ``summarise_dimitri.py`` reads the
variant, the seed and the subject from this name.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from pathlib import Path



def symmetric_function(function, derivative):
    """Matrix function of a symmetric matrix, with a gradient that is valid for equal eigenvalues."""
    import torch

    class SymmetricFunction(torch.autograd.Function):
        @staticmethod
        def forward(context, matrix):
            eigenvalues, eigenvectors = torch.linalg.eigh(matrix, "U")
            context.save_for_backward(eigenvalues, eigenvectors)
            return eigenvectors @ torch.diag_embed(function(eigenvalues)) @ eigenvectors.transpose(-1, -2)

        @staticmethod
        def backward(context, gradient):
            eigenvalues, eigenvectors = context.saved_tensors
            gradient = (gradient + gradient.transpose(-1, -2)) / 2
            values = function(eigenvalues)
            difference = eigenvalues.unsqueeze(-1) - eigenvalues.unsqueeze(-2)
            quotient = (values.unsqueeze(-1) - values.unsqueeze(-2)) / torch.where(
                difference.abs() > 1e-12, difference, torch.ones_like(difference)
            )
            middle = derivative(0.5 * (eigenvalues.unsqueeze(-1) + eigenvalues.unsqueeze(-2)))
            divided_difference = torch.where(difference.abs() > 1e-12, quotient, middle)
            rotated = eigenvectors.transpose(-1, -2) @ gradient @ eigenvectors
            return eigenvectors @ (rotated * divided_difference) @ eigenvectors.transpose(-1, -2)

    return SymmetricFunction.apply


def prepare_full_epoch_copy(source, destination):
    """Copy ``SPDNet/`` and ``utils.py``, and disable the early stopping of ``train``."""
    import shutil

    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source / "SPDNet", destination / "SPDNet", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(source / "utils.py", destination / "utils.py")
    path = destination / "SPDNet" / "model.py"
    text = path.read_text()
    line = "if e - last_best_epoch > 20:"
    if text.count(line) != 1:
        raise RuntimeError("the early stopping line of SPDNet/model.py was not found exactly once")
    path.write_text(text.replace(line, "if False:  # early stopping disabled"))
    return destination


FIELDS = [
    "subject", "seed", "fold", "epochs_trained", "best_epoch", "best_accuracy",
    "last_epoch_accuracy", "reported_best_accuracy", "test_trials", "epoch_accuracies",
]


def main(arguments=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dimitri-path", default="~/Git/INSA/spdnet-adversarial-attacks")
    parser.add_argument("--working-directory", required=True)
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--fresh-network", action="store_true")
    parser.add_argument("--output", required=True)
    options = parser.parse_args(arguments)

    sys.dont_write_bytecode = True
    warnings.filterwarnings("ignore")
    working_directory = Path(options.working_directory).expanduser()
    working_directory.mkdir(parents=True, exist_ok=True)
    code_directory = Path(options.dimitri_path).expanduser()
    if options.no_early_stopping:
        code_directory = prepare_full_epoch_copy(code_directory, working_directory / "code-without-early-stopping")
    sys.path.insert(0, str(code_directory))
    os.chdir(working_directory)

    import torch
    from moabb.datasets import BNCI2014_001

    import SPDNet.model as spdnet_model
    from utils import get_tensor_subjects

    # Change 3: record the test accuracy of every epoch and the start of every fold.
    folds = []
    original_accuracy_score = spdnet_model.accuracy_score
    original_optimiser = spdnet_model.RiemannianAdam

    def recording_accuracy_score(y_true, y_predicted, *args, **kwargs):
        score = original_accuracy_score(y_true, y_predicted, *args, **kwargs)
        folds[-1]["accuracies"].append(float(score))
        folds[-1]["test_trials"] = len(y_true)
        return score

    def recording_optimiser(*args, **kwargs):
        if options.fresh_network and folds:
            fresh = spdnet_model.SPDNetModel(
                n_classes=2, bimap_dims=[22, 16], channels=[1, 1], include_covariances=True
            )
            model.load_state_dict(fresh.state_dict())
        folds.append({"accuracies": [], "test_trials": 0})
        return original_optimiser(*args, **kwargs)

    spdnet_model.accuracy_score = recording_accuracy_score
    spdnet_model.RiemannianAdam = recording_optimiser

    # Change 5: ``SPDNet.functional`` calls these two functions of ``geoopt.linalg``.
    import geoopt.linalg

    geoopt.linalg.sym_sqrtm = symmetric_function(torch.sqrt, lambda x: 0.5 / torch.sqrt(x))
    geoopt.linalg.sym_inv_sqrtm1 = symmetric_function(torch.rsqrt, lambda x: -0.5 * x.pow(-1.5))

    torch.manual_seed(options.seed)  # Change 2.
    X, y = get_tensor_subjects([options.subject], dataset=BNCI2014_001, device="cpu")
    dataset = torch.utils.data.TensorDataset(X, y)
    # Same loader as his ``get_loader_subjects``: ``train`` reads only ``loader.dataset``.
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    # Change 1: ``include_covariances=True``.
    model = spdnet_model.SPDNetModel(n_classes=2, bimap_dims=[22, 16], channels=[1, 1], include_covariances=True)
    _, _, best_accuracies = spdnet_model.train(
        model, loader, epochs=options.epochs, folds=3, name=f"spdnet_intra_{options.subject}",
        adversarial=False, lr=0.001, debug=False,
    )

    rows = []
    for index, fold in enumerate(folds):
        accuracies = fold["accuracies"]
        best = max(accuracies)
        rows.append({
            "subject": options.subject,
            "seed": options.seed,
            "fold": index + 1,
            "epochs_trained": len(accuracies),
            "best_epoch": accuracies.index(best) + 1,
            "best_accuracy": best,
            "last_epoch_accuracy": accuracies[-1],
            "reported_best_accuracy": float(best_accuracies[index]),
            "test_trials": fold["test_trials"],
            "epoch_accuracies": ";".join(f"{value:.6f}" for value in accuracies),
        })
        print(f"subject {options.subject} seed {options.seed} fold {index + 1}: best {best:.4f} "
              f"(epoch {rows[-1]['best_epoch']}), last {accuracies[-1]:.4f} (epoch {len(accuracies)})", flush=True)

    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"written {output}")


if __name__ == "__main__":
    main()
