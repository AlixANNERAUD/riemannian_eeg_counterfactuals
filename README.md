# Riemannian EEG counterfactuals

Research code for exploring counterfactual explanations of Riemannian classifiers applied to EEG covariance matrices. The classifiers are the minimum distance to mean classifier (MDM) and SPDNet. The main question: which small change of the covariance of a trial, of rank one, changes the decision of the classifier?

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

## Data

The main dataset is **BNCI2014_001**. Lee2019_MI and Cho2017 are replications on the cluster. MOABB downloads a dataset when a notebook or a script loads it for the first time. Installing the dependencies downloads nothing. All the experiments use left-hand and right-hand motor imagery and a 7-35 Hz filter.

## Protocol and credits

The baseline follows two earlier works on the same data:

- **Océane Mille**, `Counterfactual_SPD` (`counterfactual_MDM.py`): 7–35 Hz `FilterBankMotorImagery` preprocessing, pyRiemann `Covariances()` (sample covariance), the pyRiemann `MDM()` classifier, the within-subject protocol (stratified 80/20 split mixing both sessions, `random_state = 0, 1, …`) and the reference counterfactual (bisection along the geodesic toward the opposite class mean).
- **Dimitri**, `spdnet-adversarial-attacks`: the within-subject SPDNet (`SPDNetModel(bimap_dims=[22, 16], channels=[1, 1])` in `SPDNet/model.py`, `BatchNormSPD` in `SPDNet/nn.py`, settings of `train.ipynb`: 90 epochs, learning rate 1e-3, batches of 8, StepLR(20, 0.9)), its stratified 3-fold cross-validation (`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`) and the FGM/PGD attacks that inspire the gradient directions of notebook 07.

Deliberate differences: no extra softmax before the cross-entropy loss, no early stopping or epoch selection on the test fold, and a freshly initialised network for each fold (the reference code keeps training the same network from one fold to the next). Within-subject scores are reported with the 3-fold cross-validation; the reference model explained by the counterfactual notebooks is subject 1 with split seed 0 of the 80/20 split.

`docs/related-work.md` lists related external work: EEG foundation models, their evaluations on motor imagery, and Riemannian and self-supervised EEG networks.

## Documentation

| Document | Content |
|---|---|
| `RESULTS.md` | Results and their interpretation (in French) |
| `results/sweeps/README.md` | Protocol, criteria, tables and commands of the computations on the cluster |
| `memo/` | Project memo (Typst); `memo/README.md` gives the build command |
| `docs/related-work.md` | Work that the project continues and related external work |
| `scripts/figures/README.md` | Figures of the supervisor report and their commands |

## Notebooks

| Notebook | Content |
|---|---|
| `01-exploration-bnci2014-001` | Recordings, electrodes, trials and the 80/20 split |
| `02-covariances-estimateur` | Sample covariance of a trial, SPD checks, shift between the two sessions |
| `03-visualisation-riemannienne` | Two exploratory maps of the covariances: multidimensional scaling and Riemannian t-SNE |
| `04-classification-mdm` | MDM within subject and across subjects |
| `05-contrefactuels-mdm-rang1` | Rank-one counterfactuals of the MDM: reference geodesic, gradient axis, random axes, larger budgets |
| `06-classification-spdnet` | SPDNet with the protocols of notebook 04 |
| `07-contrefactuels-spdnet-rang1` | Rank-one counterfactuals of the SPDNet, with the budget of the MDM |
| `08-contrefactuels-rang1-optimises` | Optimised rank-one axis of the MDM and lower bound of the distance |
| `09-contrefactuels-rang2` | Rank-two counterfactuals of both models |

Notebooks 06, 07 and 09 need an extra with PyTorch and SPD Learn.

## Code

- `utilities/`: the library of the notebooks and the scripts.
  - `preprocessing.py`, `subject_data.py`: loading with MOABB, splits.
  - `covariances.py`: covariances and SPD checks.
  - `classification/`: MDM, SPDNet and metrics.
  - `counterfactuals.py`, `spdnet_counterfactuals.py`: margins, gradients and searches along a ray.
  - `rank_one_*.py`, `rank_two*.py`, `minimal_rank.py` and their `spdnet_*` versions: optimised axes, margin limit, rank two and combinations of components.
  - `plotting.py`, `riemannian_visualization.py`, `reporting.py`, `notebook_setup.py`: figures and text of the notebooks.
- `scripts/sweeps/`: the same protocols on all the subjects, several splits and several network seeds, on a Slurm cluster. One task writes one CSV file. `merge_results.py` merges these files into the tables of `results/sweeps/`.
- `scripts/figures/`: figures 01 to 18 of `figures/`. The figure modules of `scripts/sweeps/` make the others.
- `scripts/baselines/`: comparison with the code of the earlier works.
- `tests/`: checks on synthetic data, without a download. Run them with `uv run python -m unittest discover -s tests`.
