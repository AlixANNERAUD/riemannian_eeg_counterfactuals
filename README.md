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

The dependency lockfile is `uv.lock`. After changing dependencies, run `uv lock`, then commit both `pyproject.toml` and `uv.lock`.

## Dataset

The initial dataset target is **BNCI2014_001** through MOABB, pending confirmation of the experiment protocol. Installing dependencies does not download the dataset; MOABB downloads it when a dataset-fetching notebook or script requests it.

## Notebooks

- `notebooks/01-exploration-bnci2014-001.ipynb` introduces the dataset: how MOABB stores the recordings, the 22 electrodes, the left/right-hand motor-imagery trials returned by `load_motor_imagery_epochs`, and the train/test split by recording session used by the other notebooks.
- `notebooks/02-covariances-estimateur.ipynb` summarizes each trial by its spatial covariance matrix and compares the SCM, Ledoit-Wolf and OAS estimators on the training session to choose one. It also shows that the covariances shift from one recording day to the other.
- `notebooks/03-visualisation-riemannienne.ipynb` compares an AIRM-distance MDS view with a Riemannian t-SNE embedding in the space of 2×2 SPD matrices. Its map is exploratory and does not assign the reduced coordinates to EEG sensors.
- `notebooks/04-classification-mdm.ipynb` presents the pyRiemann MDM classifier (minimum AIRM distance to the class means) and evaluates it within subject (subject 1, trained on MOABB's official training session and tested on its evaluation session) and across subjects (reproducible subject-group hold-out).
- `notebooks/05-contrefactuels-mdm-rang1.ipynb` explores binary MDM counterfactuals on the subject/session split of notebook 04: a path toward the opposite class centre, its dominant rank-one tangent component, and a fixed-ray search at equal AIRM budget. It reports failures and sensor-coordinate covariance changes, not global minimality or physiological causality. Set `ALLOW_DATA_ACCESS = True` explicitly to enable its MOABB loading cell. This notebook does not require the PyTorch/SPDLearn extras.
- `notebooks/06-classification-spdnet.ipynb` presents the SPDNet architecture, evaluates it under the same within-subject and cross-subject protocols, and compares it with the MDM.
- `notebooks/07-contrefactuels-spdnet-rang1.ipynb` applies the same rank-one protocol to the frozen SPDNet of notebook 06 (margin gradient by autograd in the trial's whitened coordinates, checked against finite differences; fixed rays at the MDM budget; an iterative variant; comparison of the SPDNet and MDM rank-one axes). Helpers live in `utilities/spdnet_counterfactuals.py`. It needs the PyTorch extra and `ALLOW_DATA_ACCESS = True`.
- Notebook 05 also evaluates every initially correct test trial with the model frozen, keeping failed rays. Each rank-one change is shown on the electrodes as a spatial filter (the signal whose power is multiplied by e^{±r}) and its pattern (how that signal appears on the scalp). Two checks qualify the results: most rank-one failures succeed with a larger budget, and recentring each session (transductively, using all trials of the test session without labels) reverses the left/right asymmetry of both the classifier and the rank-one counterfactuals. Section 4 compares, under the same protocol and budget, the dominant rank-one direction with its opposite sign, random rank-one directions, the closed-form Riemannian gradient of the MDM margin and that gradient's dominant rank-one component, both on all trials (failures counted as infinite distance) and on a common subset of trials.
- MOABB loading and the session/subject-group splits live in `utilities/preprocessing.py`; covariance estimation and SPD checks in `utilities/covariances.py`; MDM, SPDNet and metric helpers in the `utilities/classification/` package (`mdm.py`, `spdnet.py`, `metrics.py`). Shared SPD visualization routines live in `utilities/riemannian_visualization.py`.
- Fixed-ray MDM counterfactual helpers live in `utilities/counterfactuals.py`. Synthetic checks (no EEG download) run with `uv run python -m unittest discover -s tests -v`.

The notebooks use a 7–35 Hz motor-imagery filter. Dataset access occurs only when an explicit MOABB loading cell is run; it may download BNCI2014_001 if it is not already cached. Notebooks 06 and 07 require one of the optional extras shown above for PyTorch/SPDLearn.
