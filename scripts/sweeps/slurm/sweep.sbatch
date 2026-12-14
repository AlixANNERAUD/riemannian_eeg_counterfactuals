#!/bin/bash
# Run the tasks of one sweep job in parallel inside one allocation.
#
# Usage, from the repository root:
#   mkdir -p sweep-logs
#   sbatch [options] scripts/sweeps/slurm/sweep.sbatch JOB [TASK_INDEX ...]
#
# JOB is a key of scripts/sweeps/tasks.py (mdm-directions,
# spdnet-cross-validation, spdnet-directions, leave-one-subject-out). Without
# task indices, the script runs every task that has no result file yet, so a
# second submission computes only the failed or missing tasks.
#
# The QOS of the ar_fin partition allows one running job per user, so a job
# array would run its tasks one after the other. This script instead starts
# one job step per task (srun --exact), at most SLURM_NTASKS at the same time,
# each with SLURM_CPUS_PER_TASK cores.
#SBATCH --job-name=sweep
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=02:00:00
#SBATCH --output=sweep-logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sweeps/slurm/environment.sh

job="$1"
shift
module="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks module "$job")"
if [ "$#" -gt 0 ]; then
    indices=("$@")
else
    # Capture first, so that `set -e` stops the job if the Python call fails.
    pending="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks pending "$job" --results-directory "$SWEEP_RESULTS")"
    mapfile -t indices <<< "$pending"
    if [ -z "$pending" ]; then
        indices=()
    fi
fi
mkdir -p "$SWEEP_LOGS/$job"
echo "$(date '+%F %T') $job: ${#indices[@]} tasks, $SLURM_NTASKS at a time, $SLURM_CPUS_PER_TASK cores each"

status=0
printf '%s\n' "${indices[@]}" | xargs -r -P "$SLURM_NTASKS" -I '{}' \
    srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --output="$SWEEP_LOGS/$job/task-{}.log" \
    "$SWEEP_PYTHON" -m "$module" --job "$job" --task-index '{}' || status=$?

remaining_tasks="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks pending "$job" --results-directory "$SWEEP_RESULTS")"
remaining="$(printf '%s' "$remaining_tasks" | grep -c . || true)"
echo "$(date '+%F %T') $job: finished with status $status, $remaining tasks without result"
exit "$status"
