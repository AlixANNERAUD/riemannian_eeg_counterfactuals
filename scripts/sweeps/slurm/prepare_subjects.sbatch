#!/bin/bash
# Download a large dataset and compute its covariances one subject at a time,
# then merge them into one file. The compute nodes of Arctic can reach the
# download server of Lee2019_MI, so each job step downloads its own subject.
#
# Usage, from the repository root:
#   mkdir -p sweep-logs
#   sbatch scripts/sweeps/slurm/prepare_subjects.sbatch DATASET SUBJECT_DIRECTORY OUTPUT SUBJECT [SUBJECT ...]
#
# For each subject without SUBJECT_DIRECTORY/subject-XX.npz, a job step
# downloads the raw files of the subject, writes the subject file and deletes
# the raw files (--delete-raw), so that at most SLURM_NTASKS subjects of raw
# files are on the disk (Lee2019_MI: about 1.2 GB per subject). When every
# subject has a file, the subject files are merged into OUTPUT. A second
# submission processes only the missing subjects.
#SBATCH --job-name=prepare-subjects
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000M
#SBATCH --time=03:00:00
#SBATCH --output=sweep-logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sweeps/slurm/environment.sh

if [ "$#" -lt 4 ]; then
    echo "usage: sbatch prepare_subjects.sbatch DATASET SUBJECT_DIRECTORY OUTPUT SUBJECT [SUBJECT ...]" >&2
    exit 2
fi
export PREPARE_DATASET="$1" PREPARE_DIRECTORY="$2"
output="$3"
shift 3
mkdir -p "$SWEEP_LOGS/prepare-subjects" "$PREPARE_DIRECTORY"
echo "$(date '+%F %T') $# subjects, $SLURM_NTASKS at a time, $SLURM_CPUS_PER_TASK cores each"

status=0
printf '%s\n' "$@" | xargs -r -P "$SLURM_NTASKS" -I '{}' bash -c '
    name="$(printf "subject-%02d" "$0")"
    [ -e "$PREPARE_DIRECTORY/$name.npz" ] && exit 0
    srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
        --output="$SWEEP_LOGS/prepare-subjects/$name.log" \
        "$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --dataset "$PREPARE_DATASET" \
        --subjects "$0" --subject-directory "$PREPARE_DIRECTORY" --delete-raw' '{}' || status=$?

missing=0
for subject in "$@"; do
    name="$(printf 'subject-%02d' "$subject")"
    [ -e "$PREPARE_DIRECTORY/$name.npz" ] || missing=$((missing + 1))
done
echo "$(date '+%F %T') $missing subjects without a file"
if [ "$missing" -eq 0 ]; then
    "$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --dataset "$PREPARE_DATASET" \
        --merge-subject-files "$PREPARE_DIRECTORY" --output "$output" --subjects "$@"
fi
exit "$status"
