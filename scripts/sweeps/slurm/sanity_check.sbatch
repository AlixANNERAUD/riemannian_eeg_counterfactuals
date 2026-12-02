#!/bin/bash
# Short first run: the tasks that the notebooks already computed.
#   mdm-directions 0           subject 1, split 0 (notebook 05, section 4)
#   spdnet-cross-validation 0, 5, 10
#                              subject 1, folds 0-2, network seed 42 (notebook 06, section 2)
#   spdnet-directions 0        subject 1, split 0, network seed 42 (notebook 07)
# Submit from the repository root, after prepare_covariances.sbatch:
#   mkdir -p sweep-logs && sbatch scripts/sweeps/slurm/sanity_check.sbatch
#SBATCH --job-name=sweep-sanity-check
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=00:30:00
#SBATCH --output=sweep-logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sweeps/slurm/environment.sh

run() {
    local job="$1" index="$2" module
    module="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks module "$job")"
    mkdir -p "$SWEEP_LOGS/$job"
    srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
        --output="$SWEEP_LOGS/$job/task-$index.log" \
        "$SWEEP_PYTHON" -m "$module" --task-index "$index"
}

run mdm-directions 0 &
run spdnet-cross-validation 0 &
run spdnet-cross-validation 5 &
run spdnet-cross-validation 10 &
run spdnet-directions 0 &
status=0
for process in $(jobs -p); do
    wait "$process" || status=$?
done
exit "$status"
