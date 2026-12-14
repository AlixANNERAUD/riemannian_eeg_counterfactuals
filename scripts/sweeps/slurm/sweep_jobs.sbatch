#!/bin/bash
# Run the pending tasks of several sweep jobs in parallel inside one allocation.
#
# Usage, from the repository root:
#   mkdir -p sweep-logs
#   sbatch [options] scripts/sweeps/slurm/sweep_jobs.sbatch JOB [JOB ...]
#
# Each JOB is a key of scripts/sweeps/tasks.py. The script lists the tasks of
# every JOB that have no result file yet, in the order of the arguments, and
# starts one job step per task (srun --exact), at most SLURM_NTASKS at the
# same time, each with SLURM_CPUS_PER_TASK cores. Put the jobs with the
# longest tasks first. A second submission computes only the tasks that are
# still missing, so the same command can be chained with
# --dependency=afterany until every result file exists.
#
# The QOS of the ar_fin partition allows one running job per user, with at
# most 2 nodes and 384 cores. The default below uses all of them.
#SBATCH --job-name=sweep-jobs
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --nodes=2
#SBATCH --ntasks=192
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=03:00:00
#SBATCH --output=sweep-logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sweeps/slurm/environment.sh

if [ "$#" -eq 0 ]; then
    echo "usage: sbatch scripts/sweeps/slurm/sweep_jobs.sbatch JOB [JOB ...]" >&2
    exit 2
fi

# One line per pending task: "<module> <job> <index>".
lines=()
for job in "$@"; do
    module="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks module "$job")"
    pending="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks pending "$job" --results-directory "$SWEEP_RESULTS")"
    count=0
    if [ -n "$pending" ]; then
        while read -r index; do
            lines+=("$module $job $index")
            count=$((count + 1))
        done <<< "$pending"
    fi
    mkdir -p "$SWEEP_LOGS/$job"
    echo "$(date '+%F %T') $job: $count pending tasks"
done
echo "$(date '+%F %T') ${#lines[@]} tasks, $SLURM_NTASKS at a time, $SLURM_CPUS_PER_TASK cores each"

status=0
if [ "${#lines[@]}" -gt 0 ]; then
    printf '%s\n' "${lines[@]}" | xargs -r -P "$SLURM_NTASKS" -L 1 bash -c '
        srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
            --output="$SWEEP_LOGS/$1/task-$2.log" \
            "$SWEEP_PYTHON" -m "$0" --job "$1" --task-index "$2"' || status=$?
fi

for job in "$@"; do
    remaining_tasks="$("$SWEEP_PYTHON" -m scripts.sweeps.tasks pending "$job" --results-directory "$SWEEP_RESULTS")"
    remaining="$(printf '%s' "$remaining_tasks" | grep -c . || true)"
    echo "$(date '+%F %T') $job: $remaining tasks without result"
done
echo "$(date '+%F %T') finished with status $status"
exit "$status"
