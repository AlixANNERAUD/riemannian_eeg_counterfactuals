#!/bin/bash
# Compute the covariances of the 9 subjects of BNCI2014_001 into one file.
# Download the dataset first on the login node:
#   source scripts/sweeps/slurm/environment.sh
#   "$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --download-only
# Submit from the repository root:
#   mkdir -p sweep-logs && sbatch scripts/sweeps/slurm/prepare_covariances.sbatch
#SBATCH --job-name=prepare-covariances
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=sweep-logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sweeps/slurm/environment.sh
"$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --output "$SWEEP_COVARIANCES"
