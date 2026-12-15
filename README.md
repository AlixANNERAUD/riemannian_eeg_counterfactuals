# Riemannian EEG counterfactuals

Research code for exploring counterfactual explanations of Riemannian classifiers applied to EEG covariance matrices. The scientific scope and method are still being refined.

## Environment setup

This project uses Python 3.13 and [`uv`](https://docs.astral.sh/uv/). The shared dependencies include MOABB, pyRiemann, NumPy, SciPy, scikit-learn, Matplotlib, and JupyterLab. PyTorch and SPD Learn are installed through one of three mutually exclusive extras.

Install `uv` if needed, then clone the repository and choose the extra for the machine:

```bash
git clone <repository-url>
cd riemannian-eeg-counterfactuals

# CPU-only machine (e.g. the Intel laptop)
uv sync --extra cpu

# NVIDIA GPU machine (CUDA 12.6 PyTorch wheels)
uv sync --extra cuda

# Apple Silicon Mac, running natively on macOS (default PyPI wheels with Metal/MPS)
uv sync --extra mps
```

Running `uv sync` with another extra switches the environment to that PyTorch build. Do not enable several extras at once. The `mps` extra installs PyTorch and SPD Learn only on macOS; on Linux (including a Linux VM on a Mac) it installs neither, so use `cpu` there. The CUDA runtime is provided by the PyTorch wheel; the NVIDIA machine still needs a sufficiently recent NVIDIA driver. The CUDA 12.6 extra is selected for the RTX 2060 / driver 550 setup currently available for this project. The training helpers select CUDA automatically when it is available and otherwise use the CPU; MPS is used only when `device="mps"` is passed explicitly. SPDNet relies on eigenvalue decompositions that PyTorch may not implement on MPS, so start Jupyter with `PYTORCH_ENABLE_MPS_FALLBACK=1` to let those operations fall back to the CPU.

Check the active installation with:

```bash
uv run python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"
```

Start JupyterLab inside the managed environment with:

```bash
uv run jupyter lab
```

To run the notebooks on a more powerful machine (for example the GPU desktop) while editing them elsewhere, start a Jupyter server on that machine, reachable only through the NetBird network:

```bash
scripts/start-jupyter-netbird.sh            # CUDA build, port 8888
scripts/start-jupyter-netbird.sh --extra cpu --port 8899
```

The server listens on the machine's NetBird IP only (never on `0.0.0.0`) and keeps Jupyter's token authentication. From another NetBird peer, connect the notebook to the printed URL (VS Code: *Select Kernel → Existing Jupyter Server*). The kernel then reads the files of the remote machine: run `git pull` there after changing `utilities/`. Restrict access to this port with a NetBird access policy if other peers share the network.

The dependency lockfile is `uv.lock`. After changing dependencies, run `uv lock`, then commit both `pyproject.toml` and `uv.lock`.

## Dataset

The initial dataset target is **BNCI2014_001** through MOABB, pending confirmation of the experiment protocol. Installing dependencies does not download the dataset; MOABB downloads it when a dataset-fetching notebook or script requests it.

## Protocol and credits

The baseline follows two earlier works on the same data:

- **Océane Mille**, `Counterfactual_SPD` (`counterfactual_MDM.py`): 7–35 Hz `FilterBankMotorImagery` preprocessing, pyRiemann `Covariances()` (sample covariance), the pyRiemann `MDM()` classifier, the within-subject protocol (stratified 80/20 split mixing both sessions, `random_state = 0, 1, …`) and the reference counterfactual (bisection along the geodesic toward the opposite class mean).
- **Dimitri**, `spdnet-adversarial-attacks`: the within-subject SPDNet (`SPDNetModel(bimap_dims=[22, 16], channels=[1, 1])` in `SPDNet/model.py`, `BatchNormSPD` in `SPDNet/nn.py`, settings of `train.ipynb`: 90 epochs, learning rate 1e-3, batches of 8, StepLR(20, 0.9)), its stratified 3-fold cross-validation (`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`) and the FGM/PGD attacks that inspire the gradient directions of notebook 07.

Deliberate differences: no extra softmax before the cross-entropy loss, no early stopping or epoch selection on the test fold, and a freshly initialised network for each fold (the reference code keeps training the same network from one fold to the next). Within-subject scores are reported with the 3-fold cross-validation; the reference model explained by the counterfactual notebooks is subject 1 with split seed 0 of the 80/20 split.

`docs/related-work.md` lists related external work: EEG foundation models, their evaluations on motor imagery, and Riemannian and self-supervised EEG networks.

## Notebooks

`RESULTS.md` summarizes the results of all notebooks (in French).

- `notebooks/01-exploration-bnci2014-001.ipynb` introduces the dataset: how MOABB stores the recordings, the 22 electrodes, the left/right-hand motor-imagery trials returned by `load_motor_imagery_epochs`, and the stratified 80/20 split used by the other notebooks.
- `notebooks/02-covariances-estimateur.ipynb` summarizes each trial by its sample covariance matrix, justifies this estimator (the choice of both reference works, which leaves the measured matrix unchanged) with an SPD and conditioning check, and shows that the covariances shift from one recording day to the other.
- `notebooks/03-visualisation-riemannienne.ipynb` compares an AIRM-distance MDS view with a Riemannian t-SNE embedding in the space of 2×2 SPD matrices. Its map is exploratory and does not assign the reduced coordinates to EEG sensors.
- `notebooks/04-classification-mdm.ipynb` presents the MDM classifier (minimum AIRM distance to the class means) and evaluates it within subject (ten 80/20 splits and 3-fold cross-validation, for subject 1 and all nine subjects) and across subjects (reproducible subject-group hold-out).
- `notebooks/05-contrefactuels-mdm-rang1.ipynb` explores binary counterfactuals of the reference MDM: the geodesic path toward the opposite class centre, its dominant rank-one tangent component, and a fixed-ray search at equal AIRM budget. Each rank-one change is shown on the electrodes as a spatial filter and pattern. It also tests larger budgets, recentring each session with its training trials only (repeated over ten splits), and compares the dominant rank-one direction with its opposite sign, random rank-one directions and the Riemannian gradient of the MDM margin. It reports failures and sensor-coordinate covariance changes, not global minimality or physiological causality. This notebook does not require the PyTorch/SPDLearn extras.
- `notebooks/06-classification-spdnet.ipynb` presents the SPDNet architecture, evaluates it with the same within-subject (3-fold cross-validation on all nine subjects) and cross-subject protocols, and compares it with the MDM.
- `notebooks/07-contrefactuels-spdnet-rang1.ipynb` applies the same rank-one protocol to the frozen reference SPDNet of notebook 06 (margin gradient by autograd in the trial's whitened coordinates, checked against finite differences; fixed rays at the MDM budget; an iterative variant; comparison of the SPDNet and MDM rank-one axes). Helpers live in `utilities/spdnet_counterfactuals.py`. It needs the PyTorch extra.
- `notebooks/08-contrefactuels-rang1-optimises.ipynb` asks whether the MDM gradient axis of notebook 05 is the best rank-one counterfactual. It compares the gradient-axis distance with the `margin / 2` lower bound that holds for any counterfactual of the MDM, then optimises the rank-one axis on the unit sphere (Riemannian gradient descent, flip-distance gradient from the implicit function theorem, checked against finite differences) with the same model, trials and budget as notebook 05. Each result is checked with the pyRiemann MDM. It also tests a second starting axis and a minimum margin. Helpers live in `utilities/rank_one_optimization.py`. This notebook does not require the PyTorch/SPDLearn extras.
- `notebooks/09-contrefactuels-rang2.ipynb` brings the rank-two counterfactual of the cluster sweeps into a notebook. The rank-two direction is the part of the margin gradient in the plane of its two strongest axes, with the signs of the gradient: one virtual signal gains power and another loses power. For the reference MDM and the reference SPDNet (same trials and budget as notebooks 05 and 07) it compares the flip distance of the full gradient, the strongest axis, the second axis alone and the rank-two direction, and compares the notebook with the same task in the sweep tables (`results/sweeps/`) and with the pooled sweep values. It also shows the signs of the two SPDNet axes against the sign of the MDM axis and reads the two axes and the MDM axis on the electrodes as filters and patterns. Every counterfactual gets independent checks: positive definiteness, rank of the change and AIRM distance computed with `distance_riemann`. The prediction check follows the same code path as the search and cannot fail. The independent prediction check is the original float32 network, which gives the target class for only about half of the counterfactuals (the final margin is about 1e-6) for all four directions. Helpers live in `utilities/rank_two.py`. It needs the PyTorch extra.
- MOABB loading and the stratified, cross-validation, session and subject-group splits live in `utilities/preprocessing.py`; covariance estimation and SPD checks in `utilities/covariances.py`; MDM, SPDNet and metric helpers in the `utilities/classification/` package (`mdm.py`, `spdnet.py`, `metrics.py`). Shared SPD visualization routines live in `utilities/riemannian_visualization.py`.
- Fixed-ray MDM counterfactual helpers live in `utilities/counterfactuals.py`. Synthetic checks (no EEG download) run with `uv run python -m unittest discover -s tests -v`.

## Figures

`scripts/figures/` holds the scripts that make the PNG figures of the supervisor report. The PNG files are in `figures/`. See `scripts/figures/README.md` for the list of figures and the command that regenerates them.

## Sweeps on a cluster

The notebooks report one subject and one split. `scripts/sweeps/` runs the same protocols on all 9 subjects, several splits and several network seeds on a Slurm cluster (the CRIANN cluster used for `results/sweeps/`): the MDM direction comparison of notebook 05 with the `|margin| / 2` floor, the SPDNet 3-fold cross-validation of notebook 06 with 5 network seeds, the SPDNet rank-one counterfactuals of notebook 07, and a leave-one-subject-out SPDNet. A second batch adds the leave-one-subject-out evaluation with Riemannian recentring of each subject, the signed axes and a rank-two counterfactual of the SPDNet gradient, the rank-one axis optimisation of notebook 08 for the SPDNet (`utilities/spdnet_rank_one_optimization.py`), and the MDM counterfactuals with a minimum margin. Each entry point computes one task and writes one CSV file; `scripts/sweeps/merge_results.py` merges them into the tables of `results/sweeps/` and writes `manifest.json` (tasks, rows and code commit of each job). `results/sweeps/README.md` gives the commands, the settings and the key numbers.

The notebooks use a 7-35 Hz motor-imagery filter. Dataset access occurs only when an explicit MOABB loading cell is run; it may download BNCI2014_001 if it is not already cached. Notebooks 06, 07 and 09 require one of the optional extras shown above for PyTorch/SPDLearn.
