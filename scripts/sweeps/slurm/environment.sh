# Environment of the sweep jobs. Source it from the repository root.
# The variables can be set before sourcing to change the paths.

export SWEEP_DATA="${SWEEP_DATA:-$PWD/sweep-data}"
export SWEEP_RESULTS="${SWEEP_RESULTS:-$PWD/sweep-results}"
export SWEEP_LOGS="${SWEEP_LOGS:-$PWD/sweep-logs}"
export SWEEP_COVARIANCES="${SWEEP_COVARIANCES:-$SWEEP_DATA/covariances.npz}"
export SWEEP_PYTHON="${SWEEP_PYTHON:-$PWD/.venv/bin/python}"

# MOABB stores the datasets here. The second variable stops MNE from writing
# the path into ~/.mne/mne-python.json.
export MNE_DATA="${MNE_DATA:-$SWEEP_DATA/mne_data}"
export MNE_DATASETS_BNCI_PATH="${MNE_DATASETS_BNCI_PATH:-$MNE_DATA}"
# MOABB 1.7 first tries a copy of some datasets on NEMAR ("auto"). Download
# from the original servers only, as the earlier batches did.
export MOABB_DOWNLOAD_PROVIDER="${MOABB_DOWNLOAD_PROVIDER:-upstream}"

# One BLAS and OpenMP thread per allocated core. On the login node (no Slurm
# allocation), OpenBLAS fails to start its default 64 threads, so use 1.
threads="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset threads
