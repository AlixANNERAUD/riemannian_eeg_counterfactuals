# Sweep results

The notebooks report subject 1 and one split. These tables repeat their protocols on the 9 subjects of BNCI2014_001 (left hand vs right hand, 22 electrodes, 7-35 Hz, 288 trials per subject), with several splits and several network seeds. The code is in `scripts/sweeps/`. Each task reuses the helpers of `utilities/` with the settings of the notebooks.

## How the tables were produced

Cluster: CRIANN "Arctic", partition `ar_fin` (CPU nodes with 192 cores), account `m25206`. The QOS of this partition allows one running job per user, of at most 2 nodes and 384 cores. So each batch is one job that starts one job step per task (`srun --exact`). Every SPDNet trains on the CPU, with PyTorch 2.14.1+cpu, `OMP_NUM_THREADS=2` and `torch.set_num_threads(2)`. Run `uv sync --extra cpu` first, and run every command from the repository root on the cluster.

Batch 1 prepares the covariances and runs one job per sweep with `sweep.sbatch`, with 32 tasks of 2 cores at a time (27 tasks for the leave-one-subject-out job):

```bash
source scripts/sweeps/slurm/environment.sh
"$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --download-only   # login node: download only
mkdir -p sweep-logs
sbatch scripts/sweeps/slurm/prepare_covariances.sbatch                  # covariances of the 9 subjects
sbatch scripts/sweeps/slurm/sanity_check.sbatch                         # the notebook cases
sbatch --job-name=mdm-directions --time=01:00:00 scripts/sweeps/slurm/sweep.sbatch mdm-directions
sbatch --job-name=spdnet-cross-validation --time=00:45:00 scripts/sweeps/slurm/sweep.sbatch spdnet-cross-validation
sbatch --job-name=spdnet-directions --time=01:00:00 scripts/sweeps/slurm/sweep.sbatch spdnet-directions
sbatch --job-name=leave-one-subject-out --ntasks=27 --time=01:00:00 scripts/sweeps/slurm/sweep.sbatch leave-one-subject-out
```

The later batches use `sweep_jobs.sbatch`, which runs the pending tasks of several jobs in one allocation: 192 tasks of 2 cores on 2 nodes, or one node with 27 tasks of 2 cores (`--nodes=1 --ntasks=27`, batches 7, 9 and 10). Most batches chain a resume job, which computes the tasks without a result file:

```bash
sbatch --job-name=sweeps-batch-<n> --time=<limit> scripts/sweeps/slurm/sweep_jobs.sbatch <jobs of the batch>
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-<n>-resume --time=<limit> \
    scripts/sweeps/slurm/sweep_jobs.sbatch <jobs of the batch>
```

The time limits of the batches were between 00:40:00 and 03:00:00. `sweep.sbatch` also computes only the tasks without a result file, so the same command computes the failed tasks again.

From batch 7, a batch can run in its own directory, with its own `sweep-results` and `sweep-logs`, so that two batches can run at the same time. The code is a copy of the repository (`git archive`). The directory uses the Python environment and the covariance files of the shared directory, through symbolic links or these variables:

```bash
export SWEEP_PYTHON=<shared directory>/.venv/bin/python
export SWEEP_COVARIANCES=<shared directory>/sweep-data/covariances.npz
```

The raw results (one CSV file per task) are merged with the command below. For a batch after the first, `sweep-results` is a directory of symbolic links to the result directories of all the earlier jobs and of the new jobs.

```bash
python -m scripts.sweeps.merge_results --results-directory sweep-results --output-directory results/sweeps
```

| Batch | Sections | Jobs | Commit of the run | Date (2026) | Slurm job | Tasks | Wall-clock time | Remark |
|---|---|---|---|---|---|---|---|---|
| 1 | 1-4 | `mdm-directions`, `spdnet-cross-validation`, `spdnet-directions`, `leave-one-subject-out` | not recorded | 2 December | 3417281 (covariances), 3417282 (sanity check), 3417286 to 3417289 (sweeps) | 387 | about 12 min | |
| 2 | 5-8 | `spdnet-axis-optimisation`, `leave-one-subject-out-recentred`, `mdm-minimum-margin`, `spdnet-rank-two` | `a3b8d55` | 3 December | 3417950, resume 3417951 | 747 | 6 min 22 s | |
| 3 | 9-13 | `procrustes-alignment`, `unbalanced-recentring`, `cross-subject-axes-spdnet`, `cross-subject-axes-mdm`, `mdm-minimum-margin-budget`; then the control `within-subject-recentred` (section 10) | `2b9fce6`; job 13 again `e347295`; control `eb26163` | 3 December | 3418074, resume 3418075; job 13 again 3418114; control 3418157 | 1170; 27; 27 | 8 min 20 s; 2 min 41 s; 36 s | Job 13 computed again, see below. |
| 4 | 14-16 | `spdnet-margin-limit`, `procrustes-alignment-riemann`, `mdm-margin-limit` | `8893769` (merge `da486af`) | 3 December | 3418206, resume 3418207 | 252 | 6 min 12 s | |
| 5 | 17 | `spdnet-minimal-rank`, `mdm-minimal-rank` | `b20806d` | 7 December | 3448539, resume 3448540 | 450 | 9 min 2 s (2.5 to 4 min per task) | Smoke job 3448532, see below. |
| 6 | 18 | `spdnet-electrode-maps`, `mdm-electrode-maps` | `3ad93cf` | 13 December | 3479055, resume 3479056 | 225 | 53 s | A first run was superseded, see below. |
| 7 | 19 | `causal-alignment` | `d50ec01` | 13 December | 3479053 | 27 | 6 min 35 s | One node. |
| 8 | 20 | `spdnet-rank-two-optimisation`, `mdm-rank-two-optimisation` | `8c66768` | 14 December | 3501699, resume 3501700 | 225 | 4 min (median 35 s per MDM task, 2.5 min per SPDNet task) | Commit after the rebase and smoke job 3500632, see below. |
| 9 | 19 (sliding window) | `causal-alignment-window` | `5424802` | 14 December | 3499979 | 27 | 7 min 12 s | One node. Repeats every row of batch 7. |
| 10 | 19 (late fixed block) | `causal-alignment-late-block` | `6db3035` | 14 December | 3509341 | 27 | 7 min 26 s | One node. Repeats every row of batches 7 and 9. |
| 11 | 21 | `lee2019-mi-causal-alignment`, `lee2019-mi-spdnet-cross-validation` | `86f21a3` (preparation `24ddc39`) | 14 December | preparation 3509497 and 3509505, diagnosis 3509584, merge of the subject files 3509615, sweep 3509616, resume 3509618 | 1440 | 1 h 21 min (median 17 min per causal alignment task, at most 45 min; 20 s per cross-validation task) | Each `rotated` task logs "Convergence not reached" once (144 tasks), as in batch 7. |
| 12 | 22 | `lee2019-mi-spdnet-electrode-maps`, `lee2019-mi-mdm-electrode-maps`, `cho2017-spdnet-electrode-maps`, `cho2017-mdm-electrode-maps` | `f3ceade` (Lee2019_MI and preparation of Cho2017), `2941e16` (Cho2017) | 14 December | 3510783 (Lee2019_MI), preparation 3510785, 3510931 (Cho2017), resume 3510932 | 1200 + 1300 = 2500 | 22 min 12 s; 11 min 44 s (preparation 3 min 10 s) | Median 310 s and 142 s per SPDNet task, 31 s and 14 s per MDM task. |
| 13 | 23 | the 9 jobs of section 23 | `0b4eca1` (preparation `4281c78`) | 15 December | preparation 3521252, sweep 3521267, resume 3521268 | 6550 | 1 h 34 min 20 s (preparation 2 min 46 s) | No task log has an error. |
| 14 | 24 | the 7 jobs of section 24 | `86f361e` (preparation `c8ab740`) | 15 December | preparation 3521976, sweep 3522015, resume 3522016 | 4920 | 48 min 22 s (preparation 2 min 22 s) | No task log has an error. |
| 15 | 25 | the 13 jobs of section 25 | `6cd7af8`; 856 tasks again with `413dbc0` | 29 December | preparation 3538232, sweep 3538233, resume 3538234, tasks computed again 3541826, merge 3541827 | 4265; 856 | 2 h 9 min 29 s (preparation 19 min 24 s); 47 min 5 s | 856 tasks computed again after the numerical limit rule of section 25. |
| 16 | 26 | the 8 jobs of section 26 | `18d52d4` (BNCI2014_001), `b0694b3` (Lee2019_MI, Cho2017); summary `c63951e` | 29 and 30 December | prototype 3544897, BNCI2014_001 3545665, sweep 3545695, resume 3545696, merge 3545697 | 225 + 3560 = 3785 | 1 min 32 s; 2 h 31 min 1 s (median 25 min and 11 min per SPDNet task on Lee2019_MI and Cho2017) | No task log has an error. |
| 17 | 27 | the 4 jobs of section 27 | `598e3ca` | 30 December | preparation 3550925, sweep 3550926, merge 3550927 | 450 | 2 min 33 s (preparation 49 s) | No task log has an error. |
| 18 | 28 | `simulated-sources` | `e0fbb83` | 31 December | calibration 3553469 and 3553472 (again for the table: 3553567), sweep 3553487, merge 3553488 | 900 | 7 min 2 s (preparation and first calibration 2 min 55 s) | No task log has an error. |

All the tasks of each batch completed without errors, and each resume job found no pending task.

### Special preparations

**Lee2019_MI (batch 11).** The sweep code has a dataset parameter (`scripts/sweeps/datasets.py`): a job of `tasks.py` can name its dataset, and a task of another dataset reuses the module of a BNCI2014_001 job with `--job`. The dataset takes about 66 GB (108 files of about 610 MB), more than the free space of the home quota (34 GB). The compute nodes can reach its download server. So each job step downloads one subject, writes its covariances to `sweep-data/lee2019-mi-subjects/subject-XX.npz` and deletes the raw files of the subject. At most 10 subjects of raw files (about 12 GB) are on the disk at the same time. The preparation stopped for subjects 27, 30, 50 and 51 (section 21). The preparation code of commit `24ddc39` was copied to the cluster before the commit. The later commits change only the log messages of the preparation. The merged file of the 48 subjects has 592 MB. The covariance file and the subject files are on the cluster in `<batch 11 directory>/sweep-data/`.

```bash
sbatch --job-name=prepare-lee2019-mi --ntasks=10 --time=01:30:00 scripts/sweeps/slurm/prepare_subjects.sbatch \
    Lee2019_MI sweep-data/lee2019-mi-subjects sweep-data/lee2019-mi-covariances.npz $(seq 1 54)
# After the exclusions of section 21: merge of the subject files of the 48 subjects of the task grids.
sbatch --job-name=merge-lee2019-mi-subjects --ntasks=1 --time=00:20:00 scripts/sweeps/slurm/prepare_subjects.sbatch \
    Lee2019_MI sweep-data/lee2019-mi-subjects sweep-data/lee2019-mi-covariances.npz <48 subjects>
sbatch --dependency=afterok:<merge job> --job-name=sweep-lee2019-mi --time=03:00:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch lee2019-mi-causal-alignment lee2019-mi-spdnet-cross-validation
```

**Cho2017 (batch 12).** The compute nodes can reach its download server (about 200 MB per subject), so its covariances are prepared as those of Lee2019_MI. A first preparation job (3510782) stopped at once, because the directory of `MNE_DATA` did not exist in the new directory. No subject is excluded (section 22).

```bash
sbatch --job-name=prepare-cho2017 --ntasks=10 --time=01:30:00 scripts/sweeps/slurm/prepare_subjects.sbatch \
    Cho2017 sweep-data/cho2017-subjects sweep-data/cho2017-covariances-all.npz $(seq 1 52)
# No subject is excluded (section 22): the file of the 52 subjects is the covariance file of the jobs.
mv sweep-data/cho2017-covariances-all.npz sweep-data/cho2017-covariances.npz
sbatch --job-name=sweep-lee2019-mi-electrode-maps --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    lee2019-mi-spdnet-electrode-maps lee2019-mi-mdm-electrode-maps
sbatch --job-name=sweep-cho2017-electrode-maps --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    cho2017-spdnet-electrode-maps cho2017-mdm-electrode-maps
```

The two commits of batch 12 have the same code for the modules of jobs 20 and 21, the task grids and the preparation. `2941e16` adds the merge code and records the empty exclusion list of Cho2017.

**Montages of 20 electrodes (batches 13 and 14).** The covariances of the 20 electrodes are submatrices of the covariance files of batches 11 and 12, so no subject is downloaded again, except subject 1 of each dataset for the check of section 23. Subjects 27, 30, 50 and 51 of Lee2019_MI come from the raw files of batch 11. A first preparation job of batch 13 (3521195) stopped during the download of Lee2019_MI subject 1 (`ChunkedEncodingError`, incomplete read), and the same job again completed. The commits after `4281c78` up to `0b4eca1` add the subject reports, a comment on the exclusions in `datasets.py` and section 23 of this file, and do not change the code. For batch 14, the commits after `c8ab740` up to `86f361e` record the exclusion, the merge code, the tests and section 24, and do not change the preparation code. One job step (script in the batch directory, not in the repository) runs these commands for batch 13:

```bash
python -m scripts.sweeps.select_channels --dataset Lee2019_MI-sensorimotor20 \
    --input <batch 11>/sweep-data/lee2019-mi-covariances.npz \
    <batch 11>/sweep-data/lee2019-mi-subjects/subject-12.npz <batch 11>/sweep-data/lee2019-mi-subjects/subject-48.npz \
    --subject-directory sweep-data/lee2019-mi-sensorimotor20-subjects
python -m scripts.sweeps.select_channels --dataset Cho2017-sensorimotor20 \
    --input <batch 12>/sweep-data/cho2017-covariances.npz \
    --subject-directory sweep-data/cho2017-sensorimotor20-subjects
# Subjects 27, 30, 50 and 51: computed from the raw files of batch 11.
MNE_DATA=<batch 11>/sweep-data/mne_data python -m scripts.sweeps.prepare_covariances \
    --dataset Lee2019_MI-sensorimotor20 --subjects 27 30 50 51 \
    --subject-directory sweep-data/lee2019-mi-sensorimotor20-subjects
# Check: subject 1 computed again from the epochs, then compared with its submatrices.
python -m scripts.sweeps.prepare_covariances --dataset Cho2017-sensorimotor20 --subjects 1 \
    --subject-directory sweep-data/check-cho2017 --delete-raw
python -m scripts.sweeps.select_channels --compare sweep-data/cho2017-sensorimotor20-subjects/subject-01.npz \
    sweep-data/check-cho2017/subject-01.npz
# (the same two commands for Lee2019_MI-sensorimotor20)
python -m scripts.sweeps.select_channels --dataset Lee2019_MI-sensorimotor20 \
    --subject-directory sweep-data/lee2019-mi-sensorimotor20-subjects \
    --report lee2019_mi_sensorimotor20_subjects.csv
python -m scripts.sweeps.select_channels --dataset Cho2017-sensorimotor20 \
    --subject-directory sweep-data/cho2017-sensorimotor20-subjects --report cho2017_sensorimotor20_subjects.csv
```

Then the covariance files of the three datasets of the jobs, the reference file of Cho2017 with all the electrodes (for the job `cho2017-spdnet-cross-validation`) and the jobs. The covariance files are merged on the login node (54, 48 and 52 subjects).

```bash
for dataset in Lee2019_MI-sensorimotor20 Lee2019_MI-sensorimotor20-batch-11-subjects; do
    python -m scripts.sweeps.prepare_covariances --dataset "$dataset" \
        --merge-subject-files sweep-data/lee2019-mi-sensorimotor20-subjects
done
python -m scripts.sweeps.prepare_covariances --dataset Cho2017-sensorimotor20 \
    --merge-subject-files sweep-data/cho2017-sensorimotor20-subjects
ln -s <batch 12>/sweep-data/cho2017-covariances.npz sweep-data/cho2017-covariances.npz
sbatch --job-name=sweeps-batch-13 --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    <the 9 jobs of batch 13>
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-13-resume --time=03:00:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch <the 9 jobs of batch 13>
```

Batch 14 runs `python -m scripts.sweeps.control_montage` and the commands of batch 13 with the datasets `Lee2019_MI-control20` and `Cho2017-control20`, without the check of subject 1. Then (covariance files of 53, 48 and 52 subjects):

```bash
for dataset in Lee2019_MI-control20 Lee2019_MI-control20-batch-11-subjects; do
    python -m scripts.sweeps.prepare_covariances --dataset "$dataset" \
        --merge-subject-files sweep-data/lee2019-mi-control20-subjects
done
python -m scripts.sweeps.prepare_covariances --dataset Cho2017-control20 \
    --merge-subject-files sweep-data/cho2017-control20-subjects
sbatch --job-name=sweeps-batch-14 --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch <the 7 jobs of batch 14>
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-14-resume --time=03:00:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch <the 7 jobs of batch 14>
```

### Superseded and test runs

- Batch 3: job 13 (`cross-subject-axes-spdnet`) was computed again with commit `e347295`, which also writes the patterns of the positive and negative axes (one node, 27 tasks). The first results are kept on the cluster in `sweep-results-superseded-cross-subject-axes-spdnet-2b9fce6`. The merged tables use the second run only.
- Batch 5: before the run, Slurm job 3448532 computed 4 tasks with the same commit (MDM subjects 1 and 9, SPDNet subject 1 with kappa 0 and 0.1) in `sweep-results-smoke-batch-5`, to measure the time and check the step size. The merge does not use these 4 files.
- Batch 6: a first run with commit `0a126d0` (Slurm jobs 3479048 and 3479049) did not write the whitened axes. Its results are kept on the cluster in `sweep-results-superseded-electrode-maps-0a126d0`, and the merge does not use them. The two runs give the same summary, electrode and pattern tables.
- Batch 8: before the run, Slurm job 3500632 computed 4 tasks (MDM and SPDNet, subjects 1 and 9, split 0, network seed 42) in `sweep-results-smoke-batch-8`, with an earlier version of the code (commit `838abbb`, not in the history of the branch, without the absolute columns of the derivative checks). The merge does not use these 4 files.

### Commits after a rebase

- Batch 8: `8c66768` is `c32e558` in the history of the branch, with the same job code (the rebase adds the batch 9 entries to `tasks.py` and `merge_results.py`).
- Batch 11: `24ddc39` and `86f21a3` are `49c7770` and `9b54fdf` in the history of the branch, with the batch 10 code added: the job `causal-alignment-late-block` in `tasks.py` and `merge_results.py`, and the start of a fixed block in `causal_alignment.py` (column `block_start`). The start is 0 for every alignment of the Lee2019_MI job, so the rebased code gives the same rows with one more column, `block_start` = 0. The task rows keep the commit of the run, `86f21a3`.

### Reproduction of the committed tables

The re-merge of batch 1 gives the same files. Each later merge gives byte-identical files for the earlier tables and identical earlier entries of `manifest.json` (a new job adds an entry), with these exceptions:

- `mdm_minimum_margin_summary.csv`: the committed version has 17 significant digits instead of the 8 of `merge_results` (same values to 1e-7 relative), and it was kept. This applies to every merge of all jobs from batch 3.
- Merge of batch 3: `unbalanced_recentring_summary.csv` changes (the standard deviation of the MDM, section 9).
- Batches 9 and 10: the merge used only the jobs `causal-alignment`, `causal-alignment-window` (and `causal-alignment-late-block` for batch 10), with the jobs `procrustes-alignment` and `within-subject-recentred` that the batch 7 merge reads. The committed `causal_alignment_*` tables (and, for batch 10, `causal_alignment_window_*`) computed again this way are byte-identical. The merge of all jobs was not run again, so the entries of the two new jobs in `manifest.json` come from these merges.
- Batch 8: the merge used the jobs of batches 1 to 7 and the new jobs (batch 9 ran at the same time). After the rebase of batch 8 on batch 9, the merge of all jobs of batches 1 to 9 with the final code gives byte-identical files for every committed table and for `manifest.json`.
- Batch 11: Slurm job 3509518 (generalised code, without the Lee2019_MI results) gave the same 83 tables of batches 1 to 9. Slurm job 3509619 (code of the run, without batch 10) gave the same tables of batches 1 to 9. Slurm job 3509749 (rebased code with the non-inferiority test of section 21, commit `cb5c743`, and the batch 10 job) gave the same 90 tables of batches 1 to 10. The committed batch 11 tables and `manifest.json` come from job 3509749.
- Batch 12: Slurm job 3510933 (commit `2941e16`) gave the same 98 tables of batches 1 to 11 that the merge writes.
- Batch 13: Slurm job 3521270 (commit `0b4eca1`) gave the same 122 tables of batches 1 to 12 that the merge writes.
- Batch 14: Slurm job 3522017 (commit `86f361e`, 15 min 22 s) gave the same tables of batches 1 to 13 that the merge writes.

The batch 2 jobs train the networks of batch 1 again with the same seeds and threads, and they give the same results: the `raw_all` rows of section 5 are equal to job 4, and the first-axis distance of section 6 is equal to job 3 on all 6032 trials (the `|cos|` on the 4894 trials where job 3 defines it).

Provenance: each result row of batch 2 has the columns `job` and `commit`. The code on the cluster is a copy without the git history, so the commit comes from the file `sweep-commit` at the repository root (see `code_commit` in `scripts/sweeps/common.py`). `merge_results` writes `manifest.json`: for each job, the tasks with a result, the number of rows, the commits found in the rows (`not recorded` for batch 1) and the merged tables. Large trial tables of batch 2 are gzip files (`*.csv.gz`); pandas reads them directly.

### Tables and figures outside the merge

The merge writes neither the two subject reports of each montage of batches 13 and 14 nor the trial count table of Lee2019_MI. The trial count table comes from the covariance file of batch 11:

```bash
python -m scripts.sweeps.lee2019_mi_summary --covariances sweep-data/lee2019-mi-covariances.npz \
    --output results/sweeps/lee2019_mi_trial_counts.csv
```

The figures are made on a local machine from the merged tables:

```bash
python -m scripts.sweeps.electrode_map_figures --results-directory results/sweeps --output-directory figures   # figures/19-*.png to 24-*.png
python -m scripts.sweeps.causal_alignment_figure             # figures/25-alignement-causal-entre-sujets.png
python -m scripts.sweeps.rank_two_optimisation_figure        # figures/26-rang-deux-optimise.png
python -m scripts.sweeps.causal_alignment_window_figure      # figures/27-fenetre-glissante-alignement-causal.png
python -m scripts.sweeps.causal_alignment_late_block_figure  # figures/28-bloc-fixe-tardif-alignement-causal.png
python -m scripts.sweeps.lee2019_mi_figure                   # figures/29-replication-lee2019-mi.png
python -m scripts.sweeps.replication_figures                 # figures/30-*.png to figures/32-*.png
python -m scripts.sweeps.sensorimotor20_figures              # figures/33-*.png to figures/36-*.png
python -m scripts.sweeps.control20_figures                   # figures/37-*.png to figures/40-*.png
python -m scripts.sweeps.explanation_checks_figure           # figures/41-plausibilite-contrefactuels.png
```

### Seeds, splits and conventions

Seeds and splits (`scripts/sweeps/tasks.py`):

| Job | Grid | Tasks |
|---|---|---|
| `mdm-directions` | 9 subjects x 80/20 splits `random_state` 0-9 | 90 |
| `spdnet-cross-validation` | 9 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 135 |
| `spdnet-directions` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `leave-one-subject-out` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `leave-one-subject-out-recentred` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `spdnet-rank-two` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `spdnet-axis-optimisation` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `mdm-minimum-margin` | 9 subjects x 80/20 splits 0-9 x kappa 0, 0.05, 0.1, 0.25, 0.5 | 450 |
| `unbalanced-recentring` | 9 left-out subjects x network seeds 42, 0, 1 (5 shares x 10 draws inside each task) | 27 |
| `procrustes-alignment` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `mdm-minimum-margin-budget` | 9 subjects x 80/20 splits 0-9 x kappa 0.1, 0.25, 0.5 x budget multipliers 1, 2, 3, 5 | 1080 |
| `cross-subject-axes-mdm` | 9 left-out subjects | 9 |
| `cross-subject-axes-spdnet` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `within-subject-recentred` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `mdm-margin-limit` | 9 subjects x 80/20 splits 0-9 | 90 |
| `procrustes-alignment-riemann` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `spdnet-margin-limit` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `mdm-minimal-rank` | kappa 0, 0.1 x 9 subjects x 80/20 splits 0-9 | 180 |
| `spdnet-minimal-rank` | kappa 0, 0.1 x 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 270 |
| `mdm-electrode-maps` | 9 subjects x 80/20 splits 0-9 | 90 |
| `spdnet-electrode-maps` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `causal-alignment` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `causal-alignment-window` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `causal-alignment-late-block` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |
| `mdm-rank-two-optimisation` | 9 subjects x 80/20 splits 0-9 | 90 |
| `spdnet-rank-two-optimisation` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `lee2019-mi-spdnet-cross-validation` | Lee2019_MI: 48 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 720 |
| `lee2019-mi-causal-alignment` | Lee2019_MI: 5 models x 48 left-out subjects x network seeds 42, 0, 1 | 720 |
| `lee2019-mi-mdm-electrode-maps` | Lee2019_MI: 48 subjects x 80/20 splits 0-9 | 480 |
| `lee2019-mi-spdnet-electrode-maps` | Lee2019_MI: 48 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 720 |
| `cho2017-mdm-electrode-maps` | Cho2017: 52 subjects x 80/20 splits 0-9 | 520 |
| `cho2017-spdnet-electrode-maps` | Cho2017: 52 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 780 |
| `lee2019-mi-sensorimotor20-spdnet-cross-validation` | Lee2019_MI, 20 electrodes: 54 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 810 |
| `lee2019-mi-sensorimotor20-causal-alignment` | Lee2019_MI, 20 electrodes: 5 models x 54 left-out subjects x network seeds 42, 0, 1 | 810 |
| `lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment` | Lee2019_MI, 20 electrodes: 5 models x 48 left-out subjects of batch 11 x network seeds 42, 0, 1 | 720 |
| `lee2019-mi-sensorimotor20-mdm-electrode-maps` | Lee2019_MI, 20 electrodes: 54 subjects x 80/20 splits 0-9 | 540 |
| `lee2019-mi-sensorimotor20-spdnet-electrode-maps` | Lee2019_MI, 20 electrodes: 54 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 810 |
| `cho2017-spdnet-cross-validation` | Cho2017, 64 electrodes: 52 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 780 |
| `cho2017-sensorimotor20-spdnet-cross-validation` | Cho2017, 20 electrodes: 52 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 780 |
| `cho2017-sensorimotor20-mdm-electrode-maps` | Cho2017, 20 electrodes: 52 subjects x 80/20 splits 0-9 | 520 |
| `cho2017-sensorimotor20-spdnet-electrode-maps` | Cho2017, 20 electrodes: 52 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 780 |

The network seed goes to both `build_spdnet` and `train_spdnet`, as in notebooks 06 and 07. Seed 42 is the seed of the notebooks. The random rank-one directions use seed 0 in every task, as in the notebooks.

Conventions: a failed search counts as an infinite distance and is never dropped, so a median is `inf` when more than half of the trials fail. For the 20 random directions, the flip rate is the mean fraction of directions that flip the model, and the distance of a trial is the median distance of its successful directions. Standard deviations use `ddof=1`.

## Sanity checks

The first task of each job reproduces the notebooks exactly.

| Case | Notebook | Sweep |
|---|---|---|
| Notebook 05, subject 1, split 0 (49 trials) | gradient rank 1: 100 %, median 0.696 of the reference; dominant: 81.6 %, 1.041 | same values |
| Notebook 06, subject 1, folds, seed 42 | 84.4, 86.5, 88.5 % | 84.4, 86.5, 88.5 % |
| Notebook 06, 9 subjects, seed 42 | SPDNet 77.7 %, MDM 74.0 %, same per-subject values | same values |
| Notebook 07, subject 1, split 0, seed 42 | 52 / 52 flips, median 0.270 of the budget, median `\|cos\|` 0.78 (47 trials, quartiles 0.77-0.80) | 52 / 52, 0.270, 0.78 (47 trials, 0.77-0.80) |

## 1. MDM direction comparison (`mdm_directions_*.csv`)

Protocol of notebook 05, section 4: `compare_rank_one_directions` on every correctly classified test trial, same budget for all directions (AIRM distance to the opposite class centre).

- `mdm_directions_trials.csv`: one row per trial (3830 trials). Added columns: `initial_margin` (`mdm_margin` toward the target class, negative for every trial), `margin_floor` = `|initial_margin| / 2`, `gradient_norm` (Frobenius norm of `mdm_margin_gradient`), `gradient_rank1_slope` (largest absolute eigenvalue of the gradient), `subject_trial_index` (position among the 288 trials of the subject).
- `mdm_directions_summary.csv`: one row per scope (`all` or one subject) and direction. `flip_rate` is pooled over trials; `flip_rate_split_mean` and `flip_rate_split_std` are over the splits. `ratio_to_reference_*` is the distance divided by the reference distance, `ratio_to_floor_*` the distance divided by `margin_floor`.

All subjects and splits (3830 trials):

| Direction | Flips | Flips, mean ± std over 90 splits | Median distance / reference (q1-q3) | Median distance / floor |
|---|---|---|---|---|
| reference | 100 % | 100 % | 1 | 17.2 |
| dominant | 61.8 % | 57.8 ± 23.4 % | 1.43 (1.03-inf) | 51.0 |
| dominant flipped | 3.3 % | 3.8 ± 4.9 % | inf | inf |
| gradient (full rank) | 99.97 % (1 failure) | 99.97 % | 0.352 (0.229-0.501) | 6.48 |
| gradient rank 1 | 97.7 % | 97.5 ± 7.0 % | 0.596 (0.405-0.829) | 11.0 (7.5-19.2) |
| random rank 1 | 8.6 % | 9.2 ± 6.5 % | inf | inf |

- The gradient axis flips 97.7 % of the trials (89 failures, 45 of them for subject 9) and it has the highest flip rate and the shortest median distance of the rank-one directions on every subject. The dominant axis of the reference path flips only 61.8 % of the trials, from 26.5 % (subject 5) to 92.3 % (subject 8). For subject 1, its 10 splits give 79.9 ± 3.5 %, as in notebook 05.
- The median `|cos|` between the dominant axis and the gradient axis is 0.15 over all trials (0.64 for subject 1, split 0).

Floor `|margin| / 2`. In the table, a failure counts as an infinite distance, also for the ratio to the floor. The gradient rank-one counterfactual is never closer than 5.5 times the floor (median 11.0, or 10.1 on the successful trials only). The full-rank gradient is never closer than 3.2 times the floor (median 6.5). So the floor cannot show that the gradient axis is nearly optimal. The reason is the slope of the margin. The floor assumes that the margin can increase by 2 per unit of distance, which needs the two class centres in opposite directions from the trial. The measured slope along the gradient, `gradient_norm`, has a median of 0.31 (5 %-95 %: 0.12-0.50), because the two centres are seen in similar directions. Along the gradient ray, the margin is almost linear: the flip distance is `|margin| / gradient_norm` within 0.2 % (median, 5 %-95 %: 0 to 1.4 %). The same holds for the gradient axis with its own slope (median ratio 0.99). The floor ratio therefore depends mostly on `2 / gradient_norm`: about 7.5 for subjects 1, 3, 8 and 9, 14 to 38 for subjects 2, 4, 5, 6 and 7, whose class centres are closer together. To first order, no direction has a larger slope than the gradient, and no rank-one direction has a larger slope than the gradient axis. This first-order argument is not a lower bound on the distance.

## 2. SPDNet cross-validation (`spdnet_cross_validation_*.csv`)

Protocol of notebook 06, section 2: 3 folds (`split_stratified_folds`, `random_state=42`), a new network for each fold, scores of the final epoch. The MDM uses the same folds.

- `spdnet_cross_validation_folds.csv`: one row per subject, fold and network seed.
- `spdnet_cross_validation_subjects.csv`: one row per subject. Accuracies are means of the 3 folds; `spdnet_accuracy_mean`, `_std`, `_min`, `_max` are over the 5 seeds; `seeds_spdnet_at_least_mdm` counts the seeds where the SPDNet is at least as good as the MDM.

| Subject | MDM | SPDNet, mean ± std over 5 seeds | SPDNet min-max | Seeds with SPDNet >= MDM |
|---|---|---|---|---|
| 1 | 83.0 % | 86.1 ± 1.6 % | 83.3-87.2 % | 5 / 5 |
| 2 | 53.8 % | 60.4 ± 2.3 % | 57.3-63.2 % | 5 / 5 |
| 3 | 93.4 % | 96.9 ± 1.0 % | 95.5-97.9 % | 5 / 5 |
| 4 | 72.6 % | 76.0 ± 3.5 % | 71.2-80.6 % | 4 / 5 |
| 5 | 55.6 % | 63.1 ± 3.5 % | 58.0-67.4 % | 5 / 5 |
| 6 | 66.0 % | 72.7 ± 1.6 % | 71.2-74.7 % | 5 / 5 |
| 7 | 68.8 % | 82.1 ± 3.8 % | 75.7-85.4 % | 5 / 5 |
| 8 | 95.1 % | 96.4 ± 0.9 % | 95.1-97.2 % | 5 / 5 |
| 9 | 77.4 % | 83.1 ± 0.7 % | 82.3-84.0 % | 5 / 5 |
| Mean | 74.0 % | 79.7 % | | |

The SPDNet is at least as good as the MDM on all 9 subjects on average over the seeds. Over the individual seeds, this holds for seeds 42, 1, 2 and 3. Seed 0 loses on subject 4 (71.2 % vs 72.6 %). The mean over the 9 subjects goes from 77.7 % (seed 42) to 81.2 % (seed 2), so the seed of notebook 06 is the least favourable of the five. One SPDNet training takes about 9 s on 2 cores.

## 3. SPDNet rank-one counterfactuals (`spdnet_directions_*.csv`)

Protocol of notebook 07, sections 1, 3 and 5: SPDNet trained on the CPU, frozen in float64, `compare_spdnet_directions` with budget 1x the distance to the opposite MDM centre.

- `spdnet_directions_trials.csv`: one row per trial correctly classified by the SPDNet (6032 trials). Added columns, for the trials that the MDM also classifies correctly (`mdm_correct`, 4894 trials): `cosine_first_axis` (`|cos|` between the strongest SPDNet gradient axis and the MDM gradient axis), `cosine_second_axis` (same with the second SPDNet axis), `cosine_plane` (norm of the projection of the MDM axis on the plane of the two SPDNet axes).
- `spdnet_directions_summary.csv`: one row per scope and direction. `budget_fraction_*` is the distance divided by the budget. The `cosine_*` columns do not depend on the direction.
- `spdnet_directions_tasks.csv`: one row per task (subject, split, network seed).
- `mdm_gradient_axis_same_splits.csv`: the MDM gradient axis of job 1 on the same splits (0-4), for comparison.

| | SPDNet gradient axis | MDM gradient axis, same splits |
|---|---|---|
| Trials | 6032 | 1887 |
| Flips | 100 % | 97.8 % |
| Median distance / budget (q1-q3) | 0.204 (0.112-0.317) | 0.319 (0.172-0.507) |

The two columns use different trials: the trials that each model classifies correctly. For both models the budget is the AIRM distance to the opposite MDM centre. On the 4894 trials that both models classify correctly, the SPDNet median is 0.226, so the paired comparison is 0.226 against 0.319. On the 1138 trials where only the SPDNet is correct, the median is 0.131, because the budget is then the distance to the closer MDM centre.

The SPDNet gradient axis flips every trial of every task, at a median of 20 % of the budget (per-subject medians 14-32 %). The median per network seed is 0.21 (seed 42), 0.20 (seed 0) and 0.21 (seed 1). The flipped axis never flips, and the random directions flip 9.8 % of the time. Mean test accuracy over the 135 tasks: SPDNet 77.0 %, MDM 72.3 %.

`|cos|` with the MDM axis (4894 trials):

| Axis of the SPDNet gradient | Median `\|cos\|` (q1-q3) |
|---|---|
| strongest axis | 0.068 (0.025-0.847) |
| second axis | 0.462 (0.034-0.823) |
| plane of the two axes | 0.839 (0.712-0.899) |

The median `|cos|` of 0.78 of notebook 07 does not hold for the strongest axis. The distribution is bimodal, with modes near 0.8 and near 0.03, and its median (0.068, pooled over trials) is a poor summary: 55 % of the trials are below 0.5 and 45 % above, so a small shift of trials would move the median a lot. A robust summary is:

- the MDM axis is close to the plane of the two strongest SPDNet axes: `|cos|` with the plane 0.839 in median, above 0.5 on 93.5 % of the trials;
- the better of the two SPDNet axes matches the MDM axis well: median of `max(cosine_first_axis, cosine_second_axis)` 0.835, above 0.5 on 93.5 % of the trials;
- the strongest SPDNet axis is the better match on 46 % of the trials only.

Which axis matches depends partly on the subject and partly on the network:

- subjects 3, 5, 6 and 8: the strongest axis does not match (per-seed medians 0.03-0.07) for all three seeds;
- subjects 7 and 9: the strongest axis matches for all three seeds;
- subjects 1, 2 and 4: the result changes with the seed. For subject 1, split 0, the MDM axis matches the strongest axis with seed 42 (0.78, the notebook case) and the second axis with seeds 0 and 1 (0.75 and 0.79);
- in 90 of the 135 tasks, at least 90 % of the trials match the same axis (in 68 tasks, all the trials).

The order of the two axes is not a near tie. The median `|cos|` of the strongest axis stays between 0.06 and 0.07 for relative gaps between the two eigenvalue magnitudes of 0-0.05, 0.05-0.1, 0.1-0.2 and 0.2-0.5. Section 6 shows a strong association with the sign of the eigenvalue.

This supports a rank-two description of the SPDNet gradient (roadmap issue, point 2), and it shows that the axis comparison of notebook 07 (one split, one seed) does not generalise.

## 4. Leave one subject out (`leave_one_subject_out*.csv`)

Each model trains on all the trials of 8 subjects (2304 trials) and is tested on all the trials of the left-out subject (288 trials). The left-out subject is never used for training. Network and settings of notebook 06, section 3.

- `leave_one_subject_out_runs.csv`: one row per left-out subject and network seed.
- `leave_one_subject_out.csv`: mean over the 3 seeds for each left-out subject, then the mean over the subjects (`all`). `*_right_hand_share` is the fraction of "right hand" predictions (0.5 for an unbiased model).

| Left-out subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet | 77.9 % | 53.4 % | 73.7 % | 58.9 % | 52.2 % | 60.3 % | 59.0 % | 82.2 % | 64.9 % | 64.7 % |
| MDM | 57.3 % | 49.3 % | 69.4 % | 67.7 % | 50.0 % | 50.0 % | 60.8 % | 61.5 % | 51.0 % | 57.4 % |

The standard deviation of the 9-subject mean over the 3 seeds is 1.0 point. Both models are often biased toward one class on a new subject: for example, the MDM answers "right hand" for 100 % of the trials of subject 6 and 99 % of subject 9, and the SPDNet answers "right hand" for 3 % of the trials of subject 5.

Section 5 tests the hypothesis of a covariance shift between subjects with Riemannian recentring.

## 5. Leave one subject out with recentring (`leave_one_subject_out_recentred*.csv`)

Hypothesis: on an unseen subject the models predict one class only because the covariances of each subject are shifted. Recentring (Zanini et al., 2018) whitens a set of trials by its own Riemannian mean M (C -> M^-1/2 C M^-1/2), so that the mean of the set becomes the identity. No label is used to compute a mean. Each training subject is whitened by the mean of all its 288 trials. Same networks, seeds and settings as section 4. Two test variants:

- unsupervised: the left-out subject is whitened by the mean of all its 288 trials, then all its trials are classified. The mean uses the test trials themselves (without their labels);
- calibration: the left-out subject is whitened by the mean of its first session (`0train`, 144 trials), then only its second session (`1test`, 144 trials) is classified. The baseline is the model of section 4 on the same second session.

- `leave_one_subject_out_recentred_runs.csv`: one row per left-out subject, network seed and variant (`raw_all` = section 4, `raw_second_session`, `recentred_unsupervised`, `recentred_calibration`).
- `leave_one_subject_out_recentred.csv`: mean over the 3 seeds per variant and left-out subject, then `all` (mean over the subjects).

Accuracy (mean over 3 seeds). Each test set has 50 % right-hand trials, so the balanced accuracy is equal to the accuracy.

| Left-out subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet, no recentring | 77.9 % | 53.4 % | 73.7 % | 58.9 % | 52.2 % | 60.3 % | 59.0 % | 82.2 % | 64.9 % | 64.7 % |
| SPDNet, unsupervised | 79.7 % | 50.0 % | 89.0 % | 72.8 % | 62.0 % | 65.2 % | 61.9 % | 86.8 % | 71.3 % | 71.0 % |
| MDM, no recentring | 57.3 % | 49.3 % | 69.4 % | 67.7 % | 50.0 % | 50.0 % | 60.8 % | 61.5 % | 51.0 % | 57.4 % |
| MDM, unsupervised | 69.1 % | 52.1 % | 78.5 % | 71.2 % | 64.6 % | 70.1 % | 62.5 % | 84.0 % | 76.7 % | 69.9 % |
| SPDNet, second session, no recentring | 78.7 % | 53.7 % | 79.4 % | 56.9 % | 52.8 % | 59.7 % | 63.9 % | 84.7 % | 64.1 % | 66.0 % |
| SPDNet, calibration | 77.5 % | 49.8 % | 71.5 % | 67.4 % | 65.0 % | 63.9 % | 63.7 % | 86.6 % | 67.6 % | 68.1 % |
| MDM, second session, no recentring | 56.2 % | 49.3 % | 78.5 % | 66.7 % | 50.0 % | 50.0 % | 67.4 % | 68.8 % | 51.4 % | 59.8 % |
| MDM, calibration | 64.6 % | 52.1 % | 70.1 % | 70.1 % | 64.6 % | 64.6 % | 56.9 % | 71.5 % | 78.5 % | 65.9 % |

Bias toward one class: mean over the 27 runs of `|right_hand_share - 0.5|` (0 = no bias, 0.5 = one class only).

| Variant | SPDNet | MDM | Largest, SPDNet | Largest, MDM |
|---|---|---|---|---|
| No recentring, all trials | 0.236 | 0.398 | 0.483 | 0.5 |
| No recentring, second session | 0.227 | 0.359 | 0.5 | 0.5 |
| Unsupervised recentring | 0.032 | 0.019 | 0.080 | 0.069 |
| Calibration recentring | 0.184 | 0.194 | 0.389 | 0.403 |

- Unsupervised recentring removes the bias: the right-hand share of every run is between 0.43 and 0.58. The mean accuracy goes from 64.7 % to 71.0 % for the SPDNet (better on 8 of 9 subjects, worse on subject 2: 53.4 % to 50.0 %) and from 57.4 % to 69.9 % for the MDM (better on all 9 subjects). The standard deviation of the SPDNet mean over the 3 seeds is 0.5 point. This is consistent with a shift between subjects as the main cause of the bias of section 4. Part of the reduction can be mechanical, because the test mean comes from a test set with exactly 50 % of each class. The calibration variant also tests on balanced sets (72 trials per class), but its bias stays at 0.18-0.19: balance alone does not remove the bias. Section 9 tests this with unbalanced classes: the removal of the bias is at least partly mechanical, but the two effects are not separated. The MDM gains more than the SPDNet, and the gap between the two models goes from 7.3 to 1.1 points.
- Calibration on the first session helps less: SPDNet 66.0 % to 68.1 % (better on 5 of 9 subjects), MDM 59.8 % to 65.9 % (better on 7 of 9). The bias stays large (0.18-0.19). The first-session mean does not remove the shift between the two sessions of the same subject (notebook 02 shows this shift).
- Limitation: the unsupervised variant uses the mean of the test trials, and each test set has exactly 50 % of each class. With unbalanced classes, the mean of the test trials moves toward the larger class, and the gain can be smaller.

## 6. SPDNet signed axes and rank two (`spdnet_rank_two_*`)

Same networks, splits, trials (6032 trials that the frozen SPDNet classifies correctly) and budget as section 3. Let G be the SPDNet margin gradient and (lambda_1, u_1), (lambda_2, u_2) its two eigenpairs of largest `|lambda|`, with their signs. Four directions, same budget, same ray search: `gradient` (G), `first_axis` (lambda_1 u_1 u_1ᵀ, the gradient axis of section 3), `second_axis` (lambda_2 u_2 u_2ᵀ) and `rank_two` (lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ: the part of G in the plane of the two axes, with the signs and the weights of G). For every trial, the MDM margin gradient toward the same class gives the signed eigenvalue and the axis of its strongest eigenpair.

- `spdnet_rank_two_trials.csv.gz`: one row per trial. Signed eigenvalues `first_eigenvalue`, `second_eigenvalue`, `third_eigenvalue`, `mdm_eigenvalue`; `opposite_signs`; `cosine_first_axis`, `cosine_second_axis`, `cosine_plane` (computed for all trials, `mdm_correct` marks the trials that the MDM also classifies correctly); `matching_axis` (1 or 2, the SPDNet axis with the larger `|cos|`), `matching_axis_same_sign`, `first_axis_same_sign`; `<direction>_success`, `<direction>_distance` and `<direction>_slope` (first-order slope of the margin along the direction).
- `spdnet_rank_two_axes.csv.gz`: the axes u_1, u_2 and the MDM axis of each trial (22 numbers each; the sign of an axis vector is arbitrary).
- `spdnet_rank_two_summary.csv`: one row per scope and direction. `ratio_to_first_axis_*` is the distance divided by the first-axis distance of the same trial.
- `spdnet_rank_two_signs.csv`: the trials that both models classify correctly, by matching axis and sign agreement, for all trials and for the trials whose matching `|cos|` is above 0.5.

Signs. The rows below use the 4894 trials that both models classify correctly, unless the row label gives another count:

| | Trials | Share |
|---|---|---|
| The two SPDNet axes have opposite signs (all 6032 trials) | 5943 | 98.5 % |
| The matching SPDNet axis has the sign of the MDM eigenvalue | 4882 | 99.75 % |
| The same, for the 4574 trials with a matching `\|cos\|` above 0.5 | 4574 | 100 % |
| The strongest SPDNet axis has the sign of the MDM eigenvalue | 2252 | 46.0 % |

- The sign predicts which axis matches the MDM axis. This is an association, not a causal test: the two axes have opposite signs on 98.5 % of the trials, so the sign and the matching axis are tied. The SPDNet gradient has two strong axes of opposite signs: one increases the power of a signal, the other decreases the power of another signal. The MDM gradient has one dominant axis, and its sign tells if the MDM counterfactual increases or decreases a power. The SPDNet axis of the same sign is the one that matches (median `|cos|` 0.86 when it is the first axis, 0.81 when it is the second). The 12 exceptions have a matching `|cos|` of about 0.05: no SPDNet axis matches the MDM axis on these trials.
- The order of the two SPDNet axes (which of the two magnitudes is larger) is close to a coin toss: the strongest axis has the MDM sign on 46.0 % of the trials. This order changes with the subject (99.4 % for subject 7, 89.1 % for subject 9, 10.9 % for subject 6) and with the network seed (section 3).
- The two axes have opposite signs on 100 % of the trials of subjects 1 to 8 and 87.6 % of subject 9.

Flip distances (6032 trials, every direction flips every trial):

| Direction | Median distance / budget (q1-q3) | Median distance / first-axis distance (q1-q3) | Median slope |
|---|---|---|---|
| gradient (all axes) | 0.105 (0.057-0.166) | 0.516 (0.483-0.547) | 8.60 |
| first axis | 0.204 (0.112-0.317) | 1 | 4.39 |
| second axis | 0.229 (0.126-0.359) | 1.114 (1.056-1.182) | 4.00 |
| rank two | 0.152 (0.084-0.237) | 0.744 (0.726-0.763) | 6.00 |

- The rank-two direction flips every trial closer than the first axis: ratio 0.70 to 0.82, median 0.744. It is close to the first-order estimate from the slopes (4.39 / 6.00 = 0.73).
- The two axes carry 69 % of the length of the gradient in median (`rank_two_share`), the first axis 52 %. The full gradient remains about two times closer than the first axis.

## 7. SPDNet rank-one axis optimisation (`spdnet_axis_optimisation_*`)

Port of the sphere optimisation of notebook 08 (`utilities/spdnet_rank_one_optimization.py`): the margin is the SPDNet logit difference, its partial derivatives come from PyTorch automatic differentiation, and the descent loop is the one of the MDM (`descend_on_sphere` in `utilities/rank_one_optimization.py`). The unit tests check the derivatives and the gradient of the flip distance against finite differences on a synthetic network. Settings of notebook 08: at most 100 accepted steps, first step 0.1, largest step 0.5, flip distance to 1e-9. Same networks, trials and budget as section 3. Two starts: the strongest gradient axis (`gradient`) and the second axis (`second`), each with its sign. Each optimised axis is checked again with the ray search of notebook 07 (SPD matrix, rank-one change, positive margin, AIRM distance within the budget).

- `spdnet_axis_optimisation_trials.csv.gz`: one row per trial. For each start: `<start>_initial_distance`, `<start>_distance` (after optimisation), `<start>_verified`, `<start>_verified_distance`, `<start>_iterations`, `<start>_stop_reason`, `<start>_cosine` (`|cos|` between the optimised axis and its start), `<start>_final_gradient_norm`. `cosine_gradient_mdm` and `cosine_optimised_mdm` compare the gradient axis and the optimised axis with the MDM axis.
- `spdnet_axis_optimisation_summary.csv`: one row per scope.

| | All 6032 trials |
|---|---|
| Optimised axes that pass the independent check | 100 % (both starts) |
| Optimised / gradient-axis distance, median (q1-q3) | 0.9996 (0.9986-0.9999) |
| Smallest ratio | 0.980 |
| Trials with a gain above 1 % | 0.7 % (none above 5 %) |
| `\|cos\|` between optimised and gradient axis, median (minimum) | 0.9998 (0.989) |
| Accepted steps, median | 45 (28 % stop at 100) |
| Second start, optimised / first start optimised, median | 1.113 (better on 5 of 6032 trials, by at most 0.04 %) |

- The gradient axis of the SPDNet is almost a local optimum of the flip distance: the optimisation gains 0.04 % in median, and the axis turns by less than 9 degrees. For the MDM on subject 1 (notebook 08), the gain was 1.4 %. Stop reasons: 37 % `stationary` (gradient norm below the tolerance 1e-6, median 8e-7), 34 % `no_decrease` (median norm 7.7e-6) and 28 % `max_iterations` at 100 steps (median norm 4.8e-6). The remaining gradient is small and the last steps gain almost nothing, but 63 % of the runs do not meet the tolerance.
- The second axis leads to a different local optimum, 11 % further in median. It is better on only 5 of 6032 trials, by at most 0.04 %. So the result is not "the best rank-one counterfactual", only the best one near the gradient axis.
- The optimisation does not move the axis toward the MDM axis: median `|cos|` with the MDM axis 0.068 before and 0.073 after.
- The rank-two direction of section 6 is 0.745 times the optimised rank-one distance in median (minimum 0.71, maximum 0.82). A rank-two change is therefore clearly closer than any rank-one change found.

## 8. MDM minimum margin kappa (`mdm_minimum_margin_*`)

Same MDM, splits, trials (3830) and budget as section 1. A counterfactual must now reach the margin kappa: d(current centre) - d(target centre) > kappa, for kappa in 0, 0.05, 0.1, 0.25 and 0.5. For each trial: the gradient axis (first point of the ray above kappa) and the axis optimised from it with the settings of notebook 08 (`optimize_rank_one_direction` with `minimum_margin`). The optimisation starts only if the gradient axis reaches kappa inside the budget, so both axes have the same flip rate. Each counterfactual is checked again with the pyRiemann MDM. For kappa = 0, the gradient-axis distances agree with section 1 to 1e-6 on all trials.

Two probabilities at each counterfactual, to compare a probability threshold with a distance threshold:

- `<axis>_probability`: `MDM.predict_proba` of pyRiemann 0.12, a softmax of the negative squared distances. For two classes, p = sigmoid(d_current^2 - d_target^2) = sigmoid(kappa x (d_current + d_target)) at the threshold. It depends on the distances of the trial to the centres;
- `<axis>_probability_linear`: softmax of the negative distances, p = sigmoid(margin). A margin threshold kappa is exactly the probability threshold sigmoid(kappa) with this definition.

- `mdm_minimum_margin_trials.csv.gz`: one row per trial and kappa. Also `initial_margin`, `initial_probability`, `margin_floor` = (kappa - initial_margin) / 2, `<axis>_margin`, `<axis>_distance_current`, `<axis>_distance_target`, `<axis>_verified`, `gradient_distance_at_zero` (gradient-axis distance of the same trial for kappa = 0).
- `mdm_minimum_margin_summary.csv`: one row per scope and kappa.

| kappa | 0 | 0.05 | 0.1 | 0.25 | 0.5 |
|---|---|---|---|---|---|
| Flips inside the budget | 97.7 % | 93.4 % | 81.7 % | 36.5 % | 4.5 % |
| Gradient axis, median distance / budget | 0.323 | 0.467 | 0.623 | inf | inf |
| Optimised axis, median distance / budget | 0.319 | 0.454 | 0.593 | inf | inf |
| Optimised / gradient axis, median (q1-q3), trials where both axes flip | 0.990 (0.968-0.997) | 0.980 (0.955-0.991) | 0.969 (0.942-0.984) | 0.949 (0.914-0.971) | 0.921 (0.899-0.939) |
| Trials where both axes flip | 3741 | 3579 | 3128 | 1398 | 174 |
| Optimisation gain above 5 %, share of these trials | 16 % | 22 % | 31 % | 52 % | 84 % |
| Gradient axis, distance / distance for kappa = 0, median (q1-q3) | 1 | 1.47 (1.18-2.29) | 2.17 (1.39-8.02) | inf (2.76-inf) | inf |
| `predict_proba` at the optimised counterfactual, median (5 %-95 %) | 0.5 | 0.572 (0.556-0.599) | 0.644 (0.612-0.693) | 0.830 (0.763-0.892) | 0.974 (0.953-0.987) |
| sigmoid(kappa) | 0.5 | 0.512 | 0.525 | 0.562 | 0.622 |

- The median `|initial_margin|` of the 3830 correct trials is 0.136 (0.225 for subject 1), not 0.25. Kappa = 0.25 is above `|initial_margin|` for 66 % of the trials, and the budget (distance to the opposite centre) is too short for 63.5 % of them. For kappa = 0.5, only 4.5 % of the trials reach the margin inside the budget. A larger kappa therefore needs a larger budget, and the flip rate at fixed budget mostly measures the budget.
- Even kappa = 0.05 increases the gradient-axis distance by 47 % in median (failures counted as infinite), or 41 % on the trials that flip at both kappa values.
- The optimisation gain grows with kappa: 1 % at kappa 0 (as in notebook 08), 3 % at kappa 0.1, 5 % at kappa 0.25 and 8 % at kappa 0.5 (median, trials where both axes flip). Both axes fail on the same trials, so the ratio uses only the trials where both flip.
- A margin threshold and a `predict_proba` threshold are not equivalent: at the same kappa = 0.25, the probability of the counterfactuals goes from 0.76 to 0.89 (5 %-95 %), because d_current + d_target changes from trial to trial (median 6.35 for kappa = 0.25). With the linear softmax, the threshold sigmoid(kappa) is the same for all trials, but it stays close to 0.5 (0.56 for kappa = 0.25).
- Precision: the search places the counterfactual within 1e-9 of the threshold. For 7 gradient-axis and 8 optimised counterfactuals of 12020 each, the margin computed again by pyRiemann is at most 3e-12 below or equal to kappa, so `<axis>_verified` is false. The flip rates of the table count the counterfactuals found by the search.

## 9. Recentring with unbalanced test classes (`unbalanced_recentring_*`)

Section 5 tests every model on sets with 50 % of each class, and the unsupervised recentring uses the mean of these balanced sets. This job changes the class shares of the test sets. Same models, seeds and settings as section 5: one raw and one recentred model per left-out subject and network seed. The training sets do not depend on the test sets, so each model is trained once and classifies every test set of its task.

Test sets: for each right-hand share 0.1, 0.25, 0.5, 0.75 and 0.9, 10 random draws without replacement, with the generator `default_rng([test_subject, share index, draw])`. The draws are the same for the 3 network seeds. Two test sets per draw:

- all sessions: 160 trials from both sessions (16 right-hand and 144 left-hand trials for the share 0.1);
- second session: 80 trials of the second session (8 and 72 for the share 0.1).

These are the largest sizes that 144 trials per class (72 per class and session) allow for the share 0.9, so all shares have the same number of test trials. Variants: `raw_*` (no recentring), `unsupervised_*` (the test set is whitened by its own Riemannian mean), `calibration_second_session` (the second-session set is whitened by the mean of the complete first session, 144 trials with 50 % of each class).

- `unbalanced_recentring_runs.csv.gz`: one row per left-out subject, network seed, variant, share and draw (6831 rows). `test_right_hand_share` is the true share; `recentring_mean_distance` is the AIRM distance between the whitening mean and the mean of all 288 trials of the subject. Three variants repeat section 5 on the complete test sets (`raw_all_trials`, `unsupervised_all_trials`, `calibration_full_second_session`, `draw` = -1): their values are equal to section 5 for all 27 runs.
- `unbalanced_recentring_summary.csv`: means per variant and share over the subjects, seeds and draws (`all`, 270 runs per cell), and per subject. `<model>_share_error` is the mean of predicted minus true right-hand share. The MDM does not depend on the network seed: the 270 rows of a cell hold 90 distinct MDM results, three times each. `mdm_balanced_accuracy_std` uses the 90 distinct results (`mdm_distinct_runs`); the means do not change.

Second session, 80 test trials, mean over 270 runs (9 subjects x 3 seeds x 10 draws). Balanced accuracy (BA), accuracy (Acc) and predicted right-hand share (Pred):

| True right-hand share | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 |
|---|---|---|---|---|---|
| SPDNet, raw: BA / Acc / Pred | 65.9 / 69.7 / 0.33 | 66.0 / 68.2 / 0.38 | 66.5 / 66.5 / 0.45 | 66.1 / 63.7 / 0.53 | 65.8 / 62.2 / 0.58 |
| SPDNet, unsupervised: BA / Acc / Pred | 68.4 / 55.2 / 0.52 | 70.5 / 65.3 / 0.50 | 73.4 / 73.4 / 0.51 | 71.4 / 67.3 / 0.53 | 69.1 / 58.9 / 0.53 |
| SPDNet, calibration: BA / Acc / Pred | 68.4 / 61.8 / 0.44 | 68.3 / 64.0 / 0.49 | 68.4 / 68.4 / 0.58 | 67.7 / 71.7 / 0.67 | 68.7 / 74.6 / 0.72 |
| MDM, raw: BA / Acc / Pred | 60.1 / 65.5 / 0.35 | 59.7 / 63.1 / 0.38 | 59.6 / 59.6 / 0.43 | 59.9 / 56.3 / 0.48 | 59.6 / 54.1 / 0.51 |
| MDM, unsupervised: BA / Acc / Pred | 69.6 / 58.7 / 0.48 | 70.5 / 66.9 / 0.47 | 71.6 / 71.6 / 0.49 | 70.7 / 65.6 / 0.50 | 68.4 / 56.1 / 0.49 |
| MDM, calibration: BA / Acc / Pred | 66.9 / 64.6 / 0.39 | 65.6 / 64.7 / 0.44 | 66.2 / 66.2 / 0.52 | 65.8 / 66.7 / 0.60 | 65.8 / 67.4 / 0.65 |

Both sessions, 160 test trials, same runs:

| True right-hand share | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 |
|---|---|---|---|---|---|
| SPDNet, raw: BA / Pred | 65.0 / 0.33 | 64.3 / 0.37 | 64.6 / 0.45 | 65.0 / 0.52 | 65.4 / 0.56 |
| SPDNet, unsupervised: BA / Acc / Pred | 67.4 / 55.1 / 0.52 | 68.8 / 63.8 / 0.51 | 70.9 / 70.9 / 0.52 | 70.1 / 66.2 / 0.52 | 68.0 / 57.8 / 0.52 |
| MDM, raw: BA / Pred | 57.3 / 0.35 | 57.7 / 0.37 | 57.3 / 0.41 | 57.2 / 0.45 | 58.0 / 0.47 |
| MDM, unsupervised: BA / Acc / Pred | 67.3 / 57.6 / 0.48 | 68.4 / 64.3 / 0.49 | 69.8 / 69.8 / 0.50 | 69.5 / 65.0 / 0.51 | 68.7 / 57.3 / 0.51 |
| AIRM distance, unbalanced mean to subject mean | 0.345 | 0.251 | 0.137 | 0.247 | 0.343 |

- With unsupervised recentring, the predicted right-hand share stays between 0.47 and 0.53 for every true share from 0.1 to 0.9 (both models, both test sets). Recentring by the mean of the test set makes the predictions balanced, whatever the true classes. The removal of the bias in section 5 is therefore at least partly this mechanical effect: on a balanced test set, balanced predictions are correct. It is not a proof that the shift between subjects is removed.
- The cost appears in the accuracy: the SPDNet goes from 73.4 % (share 0.5) to 55.2 % (share 0.1) and 58.9 % (share 0.9) on the second session. The balanced accuracy drops less (73.4 % to 68.4 % and 69.1 %). The whitening mean of an unbalanced set is further from the mean of the subject: AIRM distance 0.345 for the shares 0.1 and 0.9, 0.137 for the share 0.5 (all sessions, 160 trials).
- Calibration recentring (balanced first-session mean) keeps the information of the classes: its predicted share follows the true share (SPDNet 0.44 to 0.72, MDM 0.39 to 0.65), and its balanced accuracy does not depend on the share (SPDNet 67.7-68.7 %, MDM 65.6-66.9 %). It keeps the bias of section 5 at the share 0.5 (0.58 and 0.52 instead of 0.5).
- Paired by subject, seed, share and draw (270 pairs per share), the balanced accuracy of unsupervised minus calibration recentring on the same second-session sets is, for the SPDNet, +0.0, +2.2, +5.0, +3.7 and +0.4 points for the shares 0.1 to 0.9 (unsupervised better in 50 %, 60 %, 71 %, 63 % and 47 % of the pairs). For the MDM it is +2.7, +4.8, +5.3, +4.9 and +2.6 points. The MDM does not depend on the network seed, so each MDM pair appears 3 times (90 distinct pairs per share). The advantage of the unsupervised mean is largest for balanced sets and small at the shares 0.1 and 0.9.
- Both recentrings keep a higher balanced accuracy than no recentring at every share (paired MDM gain of unsupervised recentring on all sessions: +10.0 to +12.5 points; SPDNet: +2.5 to +6.3 points). This is an association over 9 subjects. The data do not show which part comes from the shift between subjects and which part from the balance of the predictions.

## 10. Riemannian Procrustes analysis (`procrustes_alignment_*`)

Riemannian Procrustes analysis (RPA, Rodrigues et al., 2019) in three steps, for each training subject (a source) and for the left-out subject (the target): recentring (as section 5), stretching (C -> C^p, so that the mean squared AIRM distance to the identity becomes 1), and rotation (C -> R C Rᵀ of each source, R orthogonal, so that the class means of the source come close to the class means of the target). The rotation uses `pyriemann.transfer.TLRotate` (pyRiemann 0.12, default settings: Euclidean distance between class means, equal class weights). pyRiemann 0.12 has no `TLStretch`; its stretching class is `TLScale`. The job computes the recentring and the stretching directly, with the same definitions.

Metric of the rotation. In pyRiemann 0.12, the class means of each domain are Riemannian means (`metric="riemann"`). The loss of `TLRotate` compares each target class mean with the rotated source class mean (section 15 gives the details of the source code). The distance is set by the option `metric` (`"euclid"` or `"riemann"`), and its default is `"euclid"`: the Frobenius distance, which is not the AIRM distance. The documentation of pyRiemann says that this problem was first defined in Eq. (35) of Rodrigues et al., and it does not say which distance this equation uses. This job uses the default. Job 16 (section 15) runs the option `"riemann"`.

Target labels: only the first session of the left-out subject (144 trials) has known labels, and only the rotation uses them. Every variant classifies the second session (144 trials). Sources use all 288 trials of each training subject. Same networks, seeds and settings as section 5.

| Variant | Training set | Second session aligned with |
|---|---|---|
| `raw_second_session` | 8 raw subjects | nothing (section 5) |
| `recentred_calibration` | 8 recentred subjects | first-session mean (section 5) |
| `recentred_unsupervised` | 8 recentred subjects | its own mean |
| `stretched_calibration` | 8 recentred and stretched subjects | first-session mean and dispersion |
| `stretched_unsupervised` | 8 recentred and stretched subjects | its own mean and dispersion |
| `rotated_calibration` | 8 recentred, stretched, rotated subjects | first-session mean and dispersion |
| `rotated_unsupervised` | 8 recentred, stretched, rotated subjects | its own mean and dispersion |
| `within_subject` | the 144 raw first-session trials of the left-out subject | nothing |
| `within_subject_recentred` (control job, below) | the 144 first-session trials, whitened by their own mean | its own mean |
| `within_subject_stretched` (control job, below) | the 144 first-session trials, whitened and stretched with their own mean and dispersion | its own mean and dispersion |

- `procrustes_alignment_runs.csv`: one row per left-out subject, network seed and variant (216 rows). Also the dispersions (`source_dispersion_mean`, `target_first_dispersion`, `target_second_dispersion`), `rotation_distance_mean` (mean of the Frobenius norm of R - I), `rotation_determinant_min` and `session_mean_distance` (AIRM distance between the means of the two sessions). The rows `raw_second_session` and `recentred_calibration` are equal to section 5 for all 27 runs.
- `within_subject_recentred_runs.csv` (81 rows) and `within_subject_recentred_summary.csv`: the control job `within-subject-recentred`, with the variants `within_subject`, `within_subject_recentred` and `within_subject_stretched`. Its `within_subject` rows are equal to the rows of the Procrustes job for all 27 runs (largest difference 0).
- `procrustes_alignment_summary.csv`: mean over the 3 seeds per variant and left-out subject, then `all`. `<model>_bias` is the mean of `|right_hand_share - 0.5|`.

Balanced accuracy of the second session (each test set has 72 trials per class, so the accuracy is the same), mean over 3 seeds:

| Left-out subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Mean | Bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPDNet, raw | 78.7 % | 53.7 % | 79.4 % | 56.9 % | 52.8 % | 59.7 % | 63.9 % | 84.7 % | 64.1 % | 66.0 % | 0.227 |
| SPDNet, recentred, calibration | 77.5 % | 49.8 % | 71.5 % | 67.4 % | 65.0 % | 63.9 % | 63.7 % | 86.6 % | 67.6 % | 68.1 % | 0.184 |
| SPDNet, recentred, unsupervised | 84.0 % | 46.8 % | 92.8 % | 72.5 % | 65.7 % | 64.1 % | 66.2 % | 87.0 % | 72.7 % | 72.4 % | 0.026 |
| SPDNet, stretched, calibration | 72.2 % | 50.9 % | 74.3 % | 64.1 % | 64.8 % | 68.3 % | 62.5 % | 83.8 % | 71.5 % | 68.1 % | 0.171 |
| SPDNet, stretched, unsupervised | 85.6 % | 49.5 % | 95.8 % | 73.1 % | 65.5 % | 66.4 % | 64.8 % | 89.1 % | 74.5 % | 73.8 % | 0.027 |
| SPDNet, rotated, calibration | 81.5 % | 54.2 % | 91.0 % | 57.2 % | 51.9 % | 68.8 % | 74.1 % | 94.9 % | 87.3 % | 73.4 % | 0.148 |
| SPDNet, rotated, unsupervised | 88.9 % | 56.7 % | 97.0 % | 78.9 % | 49.1 % | 71.3 % | 74.8 % | 94.9 % | 89.4 % | 77.9 % | 0.038 |
| SPDNet, within subject | 81.9 % | 53.7 % | 94.0 % | 72.9 % | 62.3 % | 71.5 % | 53.2 % | 95.8 % | 83.6 % | 74.3 % | 0.174 |
| SPDNet, within subject, recentred | 88.9 % | 59.7 % | 97.5 % | 81.2 % | 66.0 % | 71.5 % | 88.0 % | 96.8 % | 85.0 % | **81.6 %** | 0.026 |
| SPDNet, within subject, recentred and stretched | 91.0 % | 61.1 % | 97.2 % | 80.1 % | 63.9 % | 72.0 % | 84.7 % | 96.8 % | 87.0 % | 81.5 % | 0.027 |
| MDM, raw | 56.2 % | 49.3 % | 78.5 % | 66.7 % | 50.0 % | 50.0 % | 67.4 % | 68.8 % | 51.4 % | 59.8 % | 0.359 |
| MDM, recentred, calibration | 64.6 % | 52.1 % | 70.1 % | 70.1 % | 64.6 % | 64.6 % | 56.9 % | 71.5 % | 78.5 % | 65.9 % | 0.194 |
| MDM, recentred, unsupervised | 72.2 % | 52.8 % | 83.3 % | 70.1 % | 60.4 % | 69.4 % | 69.4 % | 86.8 % | 78.5 % | 71.5 % | 0.032 |
| MDM, stretched, calibration | 65.3 % | 51.4 % | 70.8 % | 70.8 % | 64.6 % | 66.7 % | 58.3 % | 73.6 % | 78.5 % | 66.7 % | 0.196 |
| MDM, stretched, unsupervised | 72.9 % | 52.1 % | 84.0 % | 71.5 % | 63.2 % | 68.1 % | 72.2 % | 87.5 % | 79.9 % | 72.4 % | 0.034 |
| MDM, rotated, calibration | 73.6 % | 56.9 % | 81.2 % | 71.5 % | 51.4 % | 73.6 % | 52.1 % | 92.4 % | 89.6 % | 71.4 % | 0.166 |
| MDM, rotated, unsupervised | 90.3 % | 59.0 % | 95.1 % | 79.9 % | 49.3 % | 72.9 % | 72.9 % | 95.1 % | 89.6 % | 78.2 % | 0.023 |
| MDM, within subject | 83.3 % | 55.6 % | 86.1 % | 72.2 % | 53.5 % | 71.5 % | 51.4 % | 93.8 % | 91.0 % | 73.1 % | 0.137 |
| MDM, within subject, recentred | 88.9 % | 57.6 % | 97.2 % | 72.2 % | 49.3 % | 71.5 % | 68.1 % | 95.8 % | 91.0 % | 76.9 % | 0.026 |
| MDM, within subject, recentred and stretched | 88.9 % | 58.3 % | 97.2 % | 72.2 % | 49.3 % | 71.5 % | 68.1 % | 95.8 % | 91.0 % | 76.9 % | 0.027 |

The standard deviation of the SPDNet mean over the 3 seeds is 0.35 point for `rotated_unsupervised` and 1.1 points or less for every variant. The MDM does not depend on the seed: its paired counts below are per subject (9).

- Rotation adds +5 to +7 points on top of recentring. Paired by subject (mean of the 3 seeds), `rotated_unsupervised` minus `recentred_unsupervised` is +5.5 points for the SPDNet and +6.8 points for the MDM, better for 8 of 9 subjects for both models. Subject 5 is the exception (-16.7 and -11.1 points). The SPDNet is also better in 24 of 27 runs. `rotated_calibration` minus `recentred_calibration`: +5.3 points (7 of 9 subjects) for the SPDNet and +5.5 points (7 of 9 subjects) for the MDM. For the unsupervised variants, recentring alone gives more than the rotation that follows it: +6.4 (SPDNet) and +11.7 (MDM) points over `raw_second_session`, against +5.5 and +6.8 points for the rotation.
- Stretching alone changes little: +1.4 points (SPDNet, unsupervised, 22 of 27 runs) and -0.05 point (SPDNet, calibration, 10 better and 13 worse of 27).
- The comparison of the cross-subject variants with the within-subject models is confounded, and the control below corrects it. `rotated_unsupervised` aligns the second session with its own unlabelled mean and dispersion. `within_subject` is trained on the first session and tested on the second session without any alignment, so it keeps the shift between the two sessions (mean AIRM distance 2.30 between the session means) and a bias of 0.17 (SPDNet) and 0.14 (MDM). With this baseline, `rotated_unsupervised` looks better than `within_subject` (first rows of the table in the next subsection). This is not a fair comparison.
- Alignment of the second session by its own statistics is better than by the first-session statistics for every step (for example recentred: SPDNet +4.3 points, better in 18 and worse in 4 of 27 runs). The AIRM distance between the means of the two sessions is 2.30 in mean (1.45-3.61): the first-session mean does not remove the shift between the sessions (as in section 5). The unsupervised variants use the mean of a balanced test set, so section 9 applies: part of their gain can be the mechanical balance of the predictions, and their bias is 0.02-0.04 while the calibration variants keep 0.15-0.20.
- The rotation uses labels of the first session. The alignment of `rotated_unsupervised` assumes that the class structure of the first session (after its own alignment) holds in the second session after its own alignment. The result is consistent with this assumption, but the job does not test it directly.
- Every rotation matrix of TLRotate is orthogonal to 1e-15. The file stores only the smallest determinant of each run (`rotation_determinant_min`), and it is -1 in all 216 rows: at least one rotation per run has determinant -1, so it is formally a reflection. A reflection is harmless: C -> R C Rᵀ is an AIRM isometry for every orthogonal R. `rotation_distance_mean` is 6.67 in mean (about the value of a random orthogonal matrix of size 22, sqrt(44) = 6.63), so the rotations are large.

### Control: within-subject models with the same alignment (`within_subject_recentred_*`)

Job `within-subject-recentred`. It trains the within-subject models of job 10 again, with the same networks, seeds and settings (3 network seeds), and gives them the alignment of the cross-subject variants:

- `within_subject_recentred`: the first session is whitened by its own Riemannian mean. The second session is whitened by its own mean (no label);
- `within_subject_stretched`: the same, and each session is also stretched with its own dispersion (the alignment of `stretched_unsupervised`).

No label of the second session is used to align it. The second session is the same balanced test set as before, so the caveat of section 9 applies to the cross-subject and the within-subject variants in the same way.

Unit of comparison: the subject. The 3 network seeds of a subject classify the same 144 test trials, so the 27 runs are not independent. A subject counts once, with the mean of its 3 seeds (the MDM does not depend on the seed). The interval is a bootstrap percentile interval of the mean difference over the 9 subjects (10000 resamples, seed 0). The script is `scripts/sweeps/subject_comparison.py`. Differences are in points of balanced accuracy.

| A minus B | Model | A | B | Mean difference (95 % interval) | Subjects with A better | Mean difference without subject 7 | Runs with A better |
|---|---|---|---|---|---|---|---|
| `rotated_unsupervised` minus `within_subject` (baseline without alignment) | SPDNet | 77.9 % | 74.3 % | +3.5 (-2.0 to +9.3) | 6 of 9 | +1.3 | 19 of 27 |
| `rotated_unsupervised` minus `within_subject` (baseline without alignment) | MDM | 78.2 % | 73.1 % | +5.1 (+0.9 to +10.0) | 7 of 9 | +3.0 | 7 of 9 |
| `rotated_unsupervised` minus `within_subject_recentred` | SPDNet | 77.9 % | 81.6 % | -3.7 (-8.3 to +0.0) | 1 of 9 | -2.5 | 5 of 27 |
| `rotated_unsupervised` minus `within_subject_recentred` | MDM | 78.2 % | 76.9 % | +1.4 (-0.3 to +3.5) | 5 of 9 | +1.0 | 5 of 9 |
| `rotated_unsupervised` minus `within_subject_stretched` | SPDNet | 77.9 % | 81.5 % | -3.7 (-7.3 to -0.7) | 1 of 9 | -2.9 | 7 of 27 |
| `rotated_unsupervised` minus `within_subject_stretched` | MDM | 78.2 % | 76.9 % | +1.3 (-0.4 to +3.4) | 5 of 9 | +0.9 | 5 of 9 |
| `rotated_calibration` minus `within_subject` | SPDNet | 73.4 % | 74.3 % | -0.9 (-6.7 to +5.8) | 3 of 9 | -3.6 | 10 of 27 |
| `rotated_calibration` minus `within_subject` | MDM | 71.4 % | 73.1 % | -1.8 (-4.2 to +0.2) | 3 of 9 | -2.1 | 3 of 9 |

Within-subject models without and with the alignment, subject-level: `within_subject_recentred` minus `within_subject` is +7.3 points for the SPDNet (2.5 to 14.7, better for 8 of 9 subjects) and +3.7 points for the MDM (0.1 to 7.9, better for 5 of 9 subjects). The bias goes from 0.17 and 0.14 to 0.03.

- Without alignment of the baseline, the best cross-subject variant is not clearly better than the within-subject model. The mean gain of `rotated_unsupervised` over `within_subject` is +3.5 points (SPDNet) and +5.1 points (MDM), but the interval of the SPDNet includes 0 and the gain is positive for 6 and 7 of 9 subjects. Subject 7 has the largest gain (+21.5 points), because its within-subject model is near chance (53.2 % and 51.4 %). Without subject 7, the gain is +1.3 points (SPDNet) and +3.0 points (MDM). Subject 5 is worse in the rotated variant (-13.2 and -4.2 points).
- With the same alignment, the advantage disappears. The SPDNet within-subject model aligned by its own statistics is better than `rotated_unsupervised` (-3.7 points for the cross-subject variant, which is better for 1 of 9 subjects). For the MDM, the two are not different (+1.4 points for the cross-subject variant, interval -0.3 to +3.5, better for 5 of 9 subjects). The cross-subject variant with only recentring is worse than the within-subject model with the same recentring: -9.2 points (SPDNet, better for 0 of 9 subjects) and -5.4 points (MDM, better for 2 of 9 subjects).
- `rotated_unsupervised` is the maximum of the 8 variants of the first table, chosen on the 9 test subjects. The selection favours it, and the comparison does not correct for it. The test sets are balanced, which helps the unsupervised mean (section 9): all aligned variants use it, so the comparison between them is fair, and it does not show what happens with unbalanced classes.
- `rotated_calibration` (aligned with the first session only, no use of the second session) is not better than `within_subject`: SPDNet 73.4 % against 74.3 % (better for 3 of 9 subjects, better in 10 of 27 runs), MDM 71.4 % against 73.1 % (better for 3 of 9 subjects). The mean differences are -0.9 and -1.8 points, and their intervals include 0.

Conclusion of the control: the data do not show that a model trained on other subjects beats a model trained on the subject itself. When the second session is aligned by its own unlabelled statistics, the within-subject model with 144 labelled trials is not different from the best aligned cross-subject model for the MDM, and it is better for the SPDNet. What the data support: rotation improves the cross-subject models by about 5 to 7 points, and the alignment of the test session matters for both kinds of model.

## 11. MDM minimum margin with larger budgets (`mdm_minimum_margin_budget_*`)

Same MDM, splits, trials (3830), axes, checks and probabilities as section 8, for kappa 0.1, 0.25 and 0.5, with the search budget multiplied by 1, 2, 3 or 5. The `budget` column stays the 1x budget (AIRM distance to the opposite centre), so `distance / budget` above 1 means a counterfactual further than the opposite centre. The search grid keeps the step of the 1x budget (64 x multiplier + 1 points), so the 1x grid is a subset of every larger grid. The 1x rows are equal to section 8 on all 11490 trials and kappa values (same failures, distance difference 0). For every larger budget, the gradient-axis distance of a trial that flips with the 1x budget is the same as with the 1x budget (difference 0).

- `mdm_minimum_margin_budget_trials.csv.gz`: one row per trial, kappa and multiplier (45960 rows: 3830 trials x 3 values of kappa x 4 multipliers), with the columns of section 8, `search_budget`, `grid_size`, and `<axis>_distance_at_one` (distance with the 1x budget).
- `mdm_minimum_margin_budget_summary.csv`: one row per scope, kappa and multiplier. `*_flipped` quantiles use only the counterfactuals that reach kappa; `new_flips` counts those that do not reach kappa with the 1x budget.

Optimised axis (the gradient axis has the same flip rate):

| kappa | Budget | Reach kappa | Median distance / 1x budget, trials that reach kappa (q1-q3) | Optimised / gradient axis, median (trials) | `predict_proba`, median (5 %-95 %) |
|---|---|---|---|---|---|
| 0.1 | 1x | 81.7 % | 0.538 (0.408-0.673) | 0.969 (3128) | 0.644 (0.612-0.693) |
| 0.1 | 2x | 96.5 % | 0.582 (0.434-0.771) | 0.961 (3695) | 0.649 (0.614-0.715) |
| 0.1 | 3x | 98.6 % | 0.589 (0.436-0.789) | 0.960 (3775) | 0.650 (0.614-0.725) |
| 0.1 | 5x | 99.4 % | 0.591 (0.438-0.796) | 0.959 (3807) | 0.650 (0.614-0.730) |
| 0.25 | 1x | 36.5 % | 0.666 (0.535-0.766) | 0.949 (1398) | 0.830 (0.763-0.892) |
| 0.25 | 2x | 64.9 % | 0.827 (0.638-1.085) | 0.912 (2486) | 0.851 (0.774-0.929) |
| 0.25 | 3x | 72.2 % | 0.870 (0.664-1.191) | 0.900 (2767) | 0.858 (0.776-0.941) |
| 0.25 | 5x | 77.0 % | 0.906 (0.675-1.272) | 0.893 (2949) | 0.862 (0.777-0.954) |
| 0.5 | 1x | 4.5 % | 0.789 (0.717-0.861) | 0.921 (174) | 0.974 (0.953-0.987) |
| 0.5 | 2x | 29.7 % | 1.132 (0.958-1.308) | 0.842 (1138) | 0.982 (0.957-0.997) |
| 0.5 | 3x | 40.6 % | 1.250 (1.021-1.447) | 0.797 (1554) | 0.986 (0.960-0.998) |
| 0.5 | 5x | 46.4 % | 1.296 (1.054-1.562) | 0.772 (1779) | 0.988 (0.961-0.999) |

Reach kappa with the 5x budget, per subject:

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| kappa 0.25 | 99.8 % | 0 % | 100 % | 47.9 % | 0 % | 88.9 % | 98.8 % | 100 % | 100 % |
| kappa 0.5 | 75.3 % | 0 % | 94.5 % | 0 % | 0 % | 0 % | 0 % | 88.0 % | 96.7 % |

- kappa 0.25 is reachable for 77.0 % of the trials with a 5x budget, at a median of 0.91 times the distance to the opposite centre. The trials that need more than the 1x budget (1551 at 5x) reach it at a median of 1.25 times this distance. kappa 0.5 is reachable for 46.4 % of the trials, at a median of 1.30 times this distance: further than the opposite class centre.
- The gain from 3x to 5x is small (+4.8 points for kappa 0.25, +5.9 points for kappa 0.5), and subjects 2 and 5 never reach kappa 0.25 within a 5x budget. The reason is the limit of the margin along a rank-one ray: section 14 derives it and measures it. Each AIRM distance to a centre grows like r plus a bounded term, so the margin tends to a finite limit, and a kappa above the supremum of the margin of the ray is not reachable with any budget. For subjects 2 and 5, no rank-one axis found reaches 0.25. The subjects that never reach kappa 0.5 (2, 4, 5, 6, 7) are the subjects with the smallest initial margin (association): their median `initial_margin` is -0.046 to -0.079, against -0.225 to -0.541 for subjects 1, 3, 8 and 9. The margin of a trial starts close to 0, and the budget (distance to the opposite centre) is short for these subjects.
- The optimisation gain grows with kappa and with the budget: the optimised axis is 22.8 % shorter than the gradient axis in median for kappa 0.5 with the 5x budget (1779 trials where both axes reach kappa; both axes always fail on the same trials).
- The counterfactuals stay far from the floor (kappa - initial margin) / 2: 7.5 to 9.6 times in median.
- Precision: with larger budgets, more counterfactuals fail the check of pyRiemann (`optimised_verified`: 45.7 % against 46.4 % found for kappa 0.5 at 5x; 785 gradient-axis and 136 optimised-axis counterfactuals in total). 737 of the 785 gradient-axis cases and all 136 optimised-axis cases have a pyRiemann margin equal to kappa at the stored precision (8 significant digits): the search places the counterfactual on the threshold, and the strict test `margin > kappa` fails by a tie. The 48 other gradient-axis cases have a margin 1e-9 to 4.5e-6 below kappa. Each of them is predicted as the target class. 72 % of the 785 gradient-axis cases have a negative sign (50 % of all rows): a probable reason is that the matrix C(r) approaches a singular matrix, and the two margin computations then differ at the level of the search tolerance. The flip rates of the table count the counterfactuals found by the search.

## 12. Rank-one axes of the cross-subject and within-subject MDM (`cross_subject_axes_mdm_*`)

Question: does a model trained on other subjects explain a trial with the same spatial pattern as a model trained on the subject itself?

- Cross-subject model: the recentred leave-one-subject-out MDM of section 5 (unsupervised: the left-out subject is whitened by the mean M of its 288 trials). Its accuracy is equal to section 5 (69.9 % in mean).
- Within-subject models: `other_session` (the MDM of one session classifies the trials of the other session: every trial has a model that did not see it) and `split_0` (the MDM of section 1, 80/20 split 0, on its test trials; its accuracy is equal to section 1).
- Trials: the trials that both models classify correctly (same target class): 1510 trials for `other_session`, 304 for `split_0`.

Mapping of the cross-subject axis to the original trial. The cross model sees C~ = M^-1/2 C M^-1/2. Its gradient axis u~ is in the whitened coordinates of C~, and its rank-one ray is C~(r) = C~ + (e^{s r} - 1) v~ v~ᵀ with v~ = C~^1/2 u~. Recentring is a congruence, so the same ray in the sensor space of the original trial is C(r) = M^1/2 C~(r) M^1/2 = C + (e^{s r} - 1) v vᵀ, with the pattern v = M^1/2 C~^1/2 u~. The AIRM distance r is invariant under congruence. In the whitened coordinates of C, the axis is u = Qᵀ u~, with the orthogonal matrix Q = C~^-1/2 M^-1/2 C^1/2 (largest deviation of Q Qᵀ from the identity: 4e-12), and the whole margin gradient maps as Qᵀ G~ Q. The unit tests check the ray mapping, and check the gradient mapping against an MDM whose centres are the cross-subject centres moved back with M^1/2. A rank-one counterfactual of the cross model is therefore a rank-one counterfactual of the original trial, with the same sign and distance. The within-subject pattern is v = C^1/2 u.

- `cross_subject_axes_mdm_trials.csv.gz`: one row per trial and protocol. `cosine_pattern` (`|cos|` of the two patterns v), `cosine_axis` (`|cos|` of the two axes u in the whitened coordinates of C), `cosine_axis_without_mapping` (u~ against u without Q, for comparison only), `same_sign`, `<model>_top_electrode` and `<model>_share_<region>` (share of v^2 in the regions c3: FC3, C5, C3, C1, CP3; c4: FC4, C6, C4, C2, CP4; cz: FC1, FCz, FC2, Cz, CP1, CPz, CP2; other: Fz, P1, Pz, P2, POz), and the transfer distances (below).
- `cross_subject_axes_mdm_patterns.csv.gz`: the two unit patterns of each trial.
- `cross_subject_axes_mdm_summary.csv`, `cross_subject_axes_mdm_accuracy.csv`: summaries per protocol and subject; accuracy and kept trials per within-subject model.

Baseline. All the patterns of a subject share a large common part. The shuffled baseline pairs the cross-subject pattern of a trial with the within-subject pattern of another trial of the same subject, protocol and target class (the previous trial of the group). `above_shuffled` is the share of trials whose own `cosine_pattern` is larger than this baseline.

| Protocol | Trials | `cosine_pattern`, median (q1-q3) | Shuffled baseline, median | Above the baseline | Same sign | `cosine_axis`, median | Same top electrode |
|---|---|---|---|---|---|---|---|
| `other_session` | 1510 | 0.859 (0.543-0.927) | 0.823 | 56.1 % | 75.7 % | 0.684 | 51.9 % |
| `split_0` | 304 | 0.884 (0.656-0.944) | 0.838 | 61.5 % | 77.0 % | 0.737 | 53.9 % |

Per left-out subject (`other_session`):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Trials | 174 | 92 | 205 | 198 | 114 | 165 | 137 | 240 | 185 |
| `cosine_pattern`, median | 0.24 | 0.87 | 0.54 | 0.90 | 0.44 | 0.94 | 0.85 | 0.88 | 0.92 |
| Shuffled baseline, median | 0.23 | 0.84 | 0.56 | 0.87 | 0.42 | 0.87 | 0.83 | 0.85 | 0.88 |
| Above the shuffled baseline | 52 % | 57 % | 51 % | 56 % | 52 % | 69 % | 56 % | 54 % | 59 % |
| Same sign | 0 % | 61 % | 46 % | 100 % | 94 % | 100 % | 100 % | 86 % | 97 % |
| `cosine_axis`, median | 0.04 | 0.31 | 0.10 | 0.84 | 0.38 | 0.82 | 0.54 | 0.65 | 0.86 |

- For 5 subjects (4, 6, 7, 8, 9), the two models change the trial along similar patterns (median 0.85-0.94) with the same sign (86-100 % of the trials). For subject 1, the two models use opposite signs on every trial and different patterns (median 0.24). Three subjects are in between: subject 2 (patterns 0.87, same sign on 61 %), subject 3 (patterns 0.54, same sign on 46 %) and subject 5 (patterns 0.44, same sign on 94 %).
- The similar patterns are not specific to the trial. They are a property of the subject and of the two models: the median `cosine_pattern` of a subject is at most 0.021 above its shuffled baseline (paired by trial, 0.010 over all subjects), and 56 % of the trials are above it (51 % to 69 % per subject; 50 % is chance). For subject 3, the median `cosine_pattern` (0.54) is below the median of the baseline (0.56).
- The same-sign figure is largely set by the target class. The cross-subject eigenvalue is positive for 99.3 % of the 727 right-hand targets and for 0 % of the 783 left-hand targets (`other_session`). The sign of the cross-subject axis is therefore a function of the target class, and "same sign" measures how often the within-subject eigenvalue has the sign that goes with the target class (positive for 76.8 % of the right-hand targets and 24.6 % of the left-hand targets). It does not show that the two models agree on the trial.
- The cross-subject pattern is concentrated on the right central region for every subject: mean share of v^2 0.59 in the c4 region, 0.02 in the c3 region, and CP4 is its top electrode on 97 % of the trials. The within-subject pattern has 0.44 (c4) and 0.16 (c3). The cross-subject axis increases this power toward "right hand" (positive eigenvalue, see above) and decreases it toward "left hand". The pattern v carries the scale of the covariance, so high-variance electrodes have larger shares. These shares describe the patterns, not the sources of the EEG.
- Transfer: the cross-subject axis (with Qᵀ and its sign) flips the within-subject MDM on 83.8 % of the trials (`other_session`), at a median of 1.51 times the distance of the within model's own gradient axis (1266 trials where both flip). The within-subject axis flips the cross MDM on 72.6 %, at 1.29 times its own axis (1095 trials). The axes are not interchangeable, but they are related.

## 13. Rank-one axes of the cross-subject and within-subject SPDNet (`cross_subject_axes_spdnet_*`)

Same question, protocols and mapping as section 12, for the SPDNet (seeds 42, 0, 1). Cross-subject model: the recentred network of section 5 (accuracy equal to section 5: 71.0 %). Within-subject models: one network per session, applied to the other session (74.3 % and 71.9 %), and the network of section 3 for split 0 and the same seed (76.4 %, equal to section 3). Every network is frozen in float64. Trials that both networks classify correctly: 4405 (`other_session`) and 872 (`split_0`). The SPDNet gradient has two strong axes of opposite signs (section 6), so three axes of each gradient are compared: `first` (largest `|eigenvalue|`), `positive` (largest eigenvalue) and `negative` (smallest eigenvalue). The cross-subject gradient is mapped with Qᵀ G~ Q.

- `cross_subject_axes_spdnet_trials.csv.gz`, `cross_subject_axes_spdnet_patterns.csv.gz` (unit patterns of the three axes of both models), `cross_subject_axes_spdnet_summary.csv`, `cross_subject_axes_spdnet_accuracy.csv`.

| `other_session`, 4405 trials | first axis | positive axis | negative axis |
|---|---|---|---|
| `\|cos\|` of the axes u, median | 0.118 | 0.303 | 0.308 |
| `\|cos\|` of the patterns v, median | 0.540 | 0.532 | 0.553 |
| Shuffled baseline of the patterns, median | 0.538 | 0.525 | 0.551 |
| Trials above the baseline | 51.2 % | 50.5 % | 51.7 % |
| Same top electrode | 8.7 % | 23.2 % | 29.5 % |

- The cross-subject and within-subject SPDNets do not explain a trial along related axes: the strongest axes have a median `|cos|` of 0.12, the same sign on 34.7 % of the trials, and the first within-subject axis has a median projection of 0.37 on the plane of the two strongest cross-subject axes. The pattern cosines (about 0.54) are equal to the shuffled baseline: they measure the common part of the patterns of a subject, not an agreement on the trial. Reference for the axes: two random unit axes in 22 dimensions have a median `|cos|` of 0.15, and a random unit axis has a median projection of 0.26 on a random plane (10^6 draws, seed 0, `scripts/sweeps/random_axis_reference.py`). The `|cos|` of 0.12 of the strongest axes is not above the random value, and the plane projection of 0.37 is above it. `split_0` gives the same results (872 trials: first-axis `|cos|` 0.085, patterns at the baseline).
- The sign agreement of the first axes depends on the subject (0 % for subjects 3, 7 and 9, 94 % for subject 8), as the order of the two axes in section 6.
- With the MDM (section 12), the two models agree for 5 of 9 subjects. With the SPDNet, they do not agree beyond the common part of the patterns. The rank-one explanation of a trial by the SPDNet changes with the training set (other subjects or the subject itself), as it changes with the network seed (section 3). The job does not show which explanation is the better one.

## 14. Limit of the MDM margin along a rank-one ray (`mdm_margin_limit_*`)

Question: is the MDM margin bounded along a rank-one ray, and which minimum margins kappa can a rank-one ray reach with any budget? Same MDM, splits, trials (3830) and budget as sections 1, 8 and 11.

Derivation (`utilities/rank_one_margin_limit.py`, checked by the unit tests). Notation: C is the trial, u a unit axis in the whitened coordinates of C, s = +1 or -1 the sign, C(r) = C^1/2 exp(s r u uᵀ) C^1/2 the rank-one ray (r is the AIRM distance to C), M a class centre and K = M^-1/2 C^1/2.

1. d(C(r), M) = ||log(K exp(s r u uᵀ) Kᵀ)||. The norm of a matrix logarithm does not change when the matrix is inverted. With J = K for s = +1 and J = K^-ᵀ = M^1/2 C^-1/2 for s = -1, d(C(r), M) = ||log A(r)|| with A(r) = J exp(r u uᵀ) Jᵀ for both signs.
2. A(r) = J Jᵀ + (e^r - 1) (J u)(J u)ᵀ is a rank-one update. One eigenvalue grows like e^r ||J u||^2. By interlacing, the other n - 1 eigenvalues converge to the non-zero eigenvalues of A(infinity)^-1 = J^-ᵀ (I - u uᵀ) J^-1, inverted. det A(r) = e^r det(J Jᵀ) gives the logarithm of the growing eigenvalue without any loss of precision: l_1 = log det(J Jᵀ) + r + sum_{i>=2} log nu_i, with nu_i the other eigenvalues of A(r)^-1 = J^-ᵀ (I - u uᵀ) J^-1 + e^-r J^-ᵀ u uᵀ J^-1. The job evaluates the margin with this formula at every r (up to r = 10^4 times the budget); it agrees with `MDM.transform` on the matrix C(20) to 1.8e-4 (see below).
3. l_1 = r + log ||J u||^2 + O(e^-r), and the sum D^2 of the squared logarithms of the other n - 1 eigenvalues converges. So d(C(r), M) = sqrt((r + log ||J u||^2)^2 + D^2) + O(e^-r) = r + log ||J u||^2 + D^2 / (2 r) + O(1 / r^2).
4. The margin d(C(r), M_current) - d(C(r), M_target) therefore tends to

   L(u, s) = log( uᵀ Q_current u / uᵀ Q_target u ),   Q = J_Mᵀ J_M = C^(s/2) M^(-s) C^(s/2),

   that is Q = C^1/2 M^-1 C^1/2 for s = +1 and Q = C^-1/2 M C^-1/2 for s = -1. With the pattern v = C^1/2 u (s = +1) or the filter w = C^-1/2 u (s = -1): L = log(vᵀ M_current^-1 v / vᵀ M_target^-1 v) or L = log(wᵀ M_current w / wᵀ M_target w). The margin approaches L like (D_current^2 - D_target^2) / (2 r): slowly, and from above when D_current > D_target, so the margin can be above its limit at a finite r.
5. L is the logarithm of a generalised Rayleigh quotient, so its maximum over all unit axes is the logarithm of the largest generalised eigenvalue of (Q_current, Q_target), which is an eigenvalue of M_target^s M_current^-s. It does not depend on the trial. Let gamma_1 <= ... <= gamma_n be the eigenvalues of M_current^-1/2 M_target M_current^-1/2. The largest limit is log gamma_n for s = +1 (increase the power where the target centre has the largest power ratio to the current centre) and -log gamma_1 for s = -1. The larger of the two is max_i |log gamma_i|, the Thompson distance between the centres.
6. For comparison, the triangle inequality gives margin(X) <= d(M_current, M_target) = sqrt(sum_i log^2 gamma_i) for every SPD matrix X, of any rank, and X = M_target reaches this bound.

Columns of the job, for the gradient axis and for the axis optimised for kappa = 0 (section 8; its flip distance and the gradient-axis flip distance are equal to job 8 on all 3830 trials, difference 0):

- `<axis>_limit`, `<axis>_limit_correction` ((D_current^2 - D_target^2) / 2), `<axis>_margin_at_<r>` for r = 20, 50, 100, 1000, and `<axis>_margin_at_20_pyriemann` (the same margin from the matrix C(20) and `MDM.transform`);
- `<axis>_supremum` over r >= 0 (grid of 400 points r = budget x t / (1 - t), t in [0, 1 - 10^-4], then a bounded scalar search around the best point; the supremum is the limit when no finite r is above it, and then `<axis>_supremum_distance` is `inf`);
- `<axis>_crossing_<kappa>`: first r where the margin is above kappa, with any budget (`inf` when the supremum is at most kappa);
- `best_limit_positive`, `best_limit_negative` (step 5), `centre_distance`, `centre_thompson_distance`;
- `ascent_<start>_*`: gradient ascent of the supremum on the unit sphere (`maximise_supremum`, the descent loop of `utilities/rank_one_optimization.py`, at most 100 accepted steps, sign fixed) from the gradient axis and from the closed-form best axis of each sign. `best_supremum` is the largest supremum found. The problem is not concave, so `best_supremum` is a lower bound of the largest margin of all rank-one rays, not a proven maximum.

Tables: `mdm_margin_limit_trials.csv.gz` (one row per trial), `mdm_margin_limit_summary.csv` (per scope), `mdm_margin_limit_centres.csv` (per subject, split and target class), `mdm_margin_limit_agreement.csv` (prediction against section 11).

Numerical checks (3830 trials):

- The margin approaches the limit like 1 / r, as derived: the largest |margin(1000) - L| is 0.0045. The correction term has the sign that makes the margin approach from above on 7.1 % of the trials (`gradient_limit_correction > 0`).
- The stable formula and `MDM.transform` on C(20) agree to 8e-8 in median for s = +1 and 5e-6 for s = -1 (gradient axis), at most 1.3e-4 for the gradient axis and 1.8e-4 for the optimised axis. For s = -1, C(20) has one eigenvalue about e^-20 times smaller than the others. A probable reason for the difference is the precision of the direct computation (not tested). The unit tests compare both computations to 1e-8 up to r = 12 on random matrices.

Results (3830 trials; "reach" means supremum > kappa, so some finite r has a margin above kappa):

| | Gradient axis | Optimised axis (kappa 0) | Best rank-one axis found |
|---|---|---|---|
| Limit L, median (q1-q3) | 0.521 (0.271-0.705) | 0.579 (0.283-0.785) | |
| Supremum, median (q1-q3) | 0.521 (0.271-0.705) | 0.579 (0.283-0.785) | 0.603 (0.295-0.838) |
| Supremum above the limit (reached at a finite r) | 7.1 % | 7.8 % | |
| Reach kappa 0.1 with any budget | 100 % | 100 % | 100 % |
| Reach kappa 0.25 with any budget | 80.5 % | 82.6 % | 84.0 % |
| Reach kappa 0.5 with any budget | 50.7 % | 51.7 % | 52.4 % |

For comparison: the best closed-form limit max(`best_limit_positive`, `best_limit_negative`) (the Thompson distance between the centres) is above 0.25 for 84.0 % and above 0.5 for 52.4 % of the trials. The AIRM distance between the centres, the bound for a change of any rank, is above 0.25 for 100 % and above 0.5 for 80.4 % of the trials.

- The limit is positive for every trial and both axes: every trial reaches kappa = 0 and 0.1 along its gradient axis with a large enough budget.
- The supremum is almost always the limit. On the 7.1 % of the trials where it is reached at a finite r (272 trials), it is above the limit by 0.0004 in median, at a median distance of 19.6 times the budget. So the supremum and the limit lead to the same predictions in practice.
- The best axis found is the closed-form best axis, or very close to it. The ascent from the closed-form axes stops at once (`stationary` for all 3830 trials of both signs, gain at most 0.0009). The best supremum found is at most 0.041 above the best limit (median 0), and it is above the Thompson distance on 10.3 % of the trials. The ascent from the gradient axis reaches the best limit of its own sign (median difference 0), but the sign of the gradient axis is the sign of the best limit on 90.9 % of the trials only (66 % for subject 3, 78 % for subject 2). The best supremum is 1.115 times the gradient-axis supremum in median (minimum 1.015, maximum 2.48).

Prediction against measurement (`mdm_margin_limit_agreement.csv`, gradient axis, 3830 trials). Predicted: the first crossing of kappa is within the budget multiplier of section 11. Measured: the search of section 11 reaches kappa.

| kappa | Any budget (predicted) | 1x (predicted / measured) | 2x | 3x | 5x | Largest distance difference |
|---|---|---|---|---|---|---|
| 0.1 | 3830 | 3128 / 3128 | 3695 / 3695 | 3775 / 3775 | 3807 / 3807 | 2.3e-6 |
| 0.25 | 3085 | 1398 / 1398 | 2486 / 2486 | 2767 / 2767 | 2949 / 2949 | 1.2e-5 |
| 0.5 | 1940 | 174 / 174 | 1138 / 1138 | 1554 / 1554 | 1779 / 1779 | 2.2e-5 |

- The prediction and the measurement agree on every trial for every kappa and budget (the same trials, not only the same counts), and the distances agree to 2.2e-5. So the grid search of section 11 misses no crossing.
- With any budget, the gradient axis reaches kappa 0.25 for 80.5 % of the trials (77.0 % with the 5x budget) and kappa 0.5 for 50.7 % (46.4 % with 5x). The remaining trials need more than 5 budgets: 136 trials for kappa 0.25 (median 8.0 budgets, maximum 2438) and 161 for kappa 0.5 (median 7.1, maximum 234).

Per subject (Thompson and AIRM distances between the centres: range over the 10 splits and the two target classes):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Trials | 481 | 303 | 529 | 420 | 310 | 386 | 403 | 548 | 450 |
| Thompson distance between the centres | 0.60-0.71 | 0.14-0.20 | 0.80-0.85 | 0.25-0.30 | 0.17-0.21 | 0.30-0.39 | 0.34-0.40 | 0.80-0.89 | 0.97-1.06 |
| AIRM distance between the centres | 0.93-1.01 | 0.33-0.43 | 1.37-1.48 | 0.49-0.55 | 0.35-0.40 | 0.52-0.70 | 0.56-0.62 | 1.32-1.42 | 1.51-1.70 |
| Largest best supremum | 0.709 | 0.198 | 0.869 | 0.299 | 0.210 | 0.392 | 0.399 | 0.891 | 1.062 |
| Gradient axis reaches 0.25, any budget | 100 % | 0 % | 100 % | 71.2 % | 0 % | 97.4 % | 99.8 % | 100 % | 100 % |
| The same, measured with 5x (section 11) | 99.8 % | 0 % | 100 % | 47.9 % | 0 % | 88.9 % | 98.8 % | 100 % | 100 % |
| Best axis reaches 0.25 | 100 % | 0 % | 100 % | 100 % | 0 % | 100 % | 100 % | 100 % | 100 % |
| Gradient axis reaches 0.5, any budget | 88.6 % | 0 % | 100 % | 0 % | 0 % | 0 % | 0 % | 97.8 % | 99.8 % |
| Best axis reaches 0.5 | 100 % | 0 % | 100 % | 0 % | 0 % | 0 % | 0 % | 100 % | 100 % |

- Subjects 2 and 5 never reach kappa 0.25 within a 5x budget, and the limit of no rank-one ray reaches 0.25 for them, because their two class centres are close. The gradient-axis supremum is below the Thompson distance for every subject, so the gradient axis never reaches 0.25 for them at any distance. For other axes, the supremum at a finite r can exceed the Thompson distance (10.3 % of the trials, by at most 0.041; at most 0.0028 for subjects 2 and 5), so "no rank-one ray reaches 0.25 at any r" is not proved. The largest limit of any rank-one ray is the Thompson distance between the centres (step 5), and it is at most 0.198 (subject 2) and 0.208 (subject 5) for all 10 splits. The largest supremum found over all axes is 0.198 and 0.210. The limit bound is exact. The statement about the supremum rests on the ascent, which finds a local maximum only. Why the centres of these subjects are close (weak class separation of their EEG) is not tested. The triangle inequality also bounds `|initial_margin|` by the AIRM distance between the centres, so close centres and the small initial margins of section 11 go together (association); the job does not separate the two.
- A change of higher rank can reach more: the AIRM distance between the centres (0.33-0.43 for subject 2, 0.35-0.40 for subject 5) is above 0.25, and the target centre itself reaches it. For kappa 0.5, the AIRM distance is below 0.5 for subjects 2 and 5 in every split, so no counterfactual of any rank reaches 0.5 for them. For subjects 4, 6 and 7, the AIRM distance is above 0.5 in some or all splits, but no rank-one ray found reaches 0.5.
- The best limit of a trial does not depend on the trial: it depends only on the model and the target class (step 5). The trial decides the crossing distance and how close its gradient axis comes to the best limit (median 0.90 of it), not the best margin that a rank-one ray can reach.

## 15. Riemannian Procrustes rotation with the AIRM distance (`procrustes_alignment_riemann_*`)

Job 16 repeats the two rotated variants of section 10 with `TLRotate(metric="riemann")`. Same subjects, seeds, networks, sources, calibration set and test set. Variants `rotated_riemann_calibration` and `rotated_riemann_unsupervised`.

What `metric` changes in pyRiemann 0.12 (source code of `pyriemann/transfer/_estimators.py` and `pyriemann/optimization/grassmann.py`):

- The class means of each domain are Riemannian means for both metrics (`gmean(..., metric="riemann")`).
- For each source, `_get_rotation_manifold` minimises over the orthogonal matrices Q the loss sum_k w_k delta(M_target_k, Q M_source_k Qᵀ), with delta the Frobenius distance (`"euclid"`) or the AIRM distance (`"riemann"`). The docstring writes delta^2, but `_loss` calls `distance(..., squared=False)`, so the line search compares sums of distances. The gradient (`_grad`) is the gradient of the sum of squared distances: -4 (X - Q Y Qᵀ) Q Y (Frobenius) or 4 log(X^-1 Q Y Qᵀ) Q (AIRM, computed with `np.linalg.eig` of a non-symmetric matrix, so the result can be complex). The AIRM gradient formula is correct for the squared distance (checked by hand).
- The start point is chosen among the same per-class closed-form solutions (Bhatia and Congedo) for both metrics, but `_warm_start` keeps the candidate with the smallest loss computed with the chosen metric, so the start point can differ between the metrics. The descent (Riemannian gradient on the orthogonal group, QR retraction, Armijo line search) runs twice, from a start with determinant +1 and from a start with determinant -1, and the result with the smaller loss is kept. It stops when the step is below `tol_step` = 1e-9 or after `maxiter` = 10000 iterations.

Rotation columns (one row per run): `rotation_<metric>_distance_mean`, `_determinant_min`, `_determinant_max`, `_orthogonality_error`, `_airm_loss` and `_frobenius_loss` (mean over the 8 sources of the sum over the classes of the squared distance between the target class mean and the rotated source class mean), `_warnings` (number of "Convergence not reached" warnings) and `_imaginary_max`, for `euclid` (computed again, without training) and `riemann`; `rotation_difference_mean` (mean of ||R_riemann - R_euclid||_F over the sources). Tables: `procrustes_alignment_riemann_runs.csv` (54 rows), `procrustes_alignment_riemann_summary.csv`, `procrustes_alignment_riemann_comparisons.csv` (subject-level comparisons of `scripts/sweeps/subject_comparison.py`).

Rotations (27 runs):

- Every minimisation stops at the 10000 iterations for both metrics: 16 warnings per run (8 sources x 2 starts). The step never falls below 1e-9.
- Both metrics give the same loss. The AIRM loss of the Riemannian rotation is lower by at most 1.1e-7 relative (0 for 3 of 9 subjects), and the Frobenius loss differs by at most 8.7e-8 relative. The mean AIRM loss is 0.0324 for both.
- The rotations are different, except for subjects 5 and 9: `rotation_difference_mean` is 0.0003 and 0.0006 for them, and 0.61 to 3.27 for the 7 other subjects. The rotation difference is the same for the 3 seeds of a subject, so there are 9 independent rotation computations, not 27. Why different rotations give the same loss is not tested. Possible explanations: the loss has several minimisers of equal value (it only constrains how Q acts on the two class means, which are close after recentring and stretching), or both descents stop in a flat valley, because no minimisation converged (10000-iteration cap) and the start points can differ.
- Determinants: the minimum is -1 and the maximum is +1 in every run, for both metrics. Each run mixes rotations and reflections. The imaginary part of the Riemannian rotations is at most 9.5e-18. All rotations are orthogonal to 1.1e-15.

Balanced accuracy of the second session, subject level (mean of the 3 seeds; 9 subjects; bootstrap 95 % interval of the mean difference, 10000 resamples, seed 0; differences in points):

| A minus B | Model | A | B | Mean difference (95 % interval) | Subjects with A better / worse | Without subject 7 | Runs with A better |
|---|---|---|---|---|---|---|---|
| `rotated_riemann_calibration` minus `rotated_calibration` | SPDNet | 72.6 % | 73.4 % | -0.8 (-2.1 to +0.6) | 2 / 6 | -0.6 | 6 of 27 |
| `rotated_riemann_calibration` minus `rotated_calibration` | MDM | 71.4 % | 71.4 % | 0.0 | 0 / 0 | 0.0 | 0 of 9 |
| `rotated_riemann_unsupervised` minus `rotated_unsupervised` | SPDNet | 78.0 % | 77.9 % | +0.1 (-0.7 to +0.9) | 4 / 3 | +0.1 | 9 of 27 |
| `rotated_riemann_unsupervised` minus `rotated_unsupervised` | MDM | 78.2 % | 78.2 % | 0.0 | 0 / 0 | 0.0 | 0 of 9 |
| `rotated_riemann_unsupervised` minus `within_subject_recentred` | SPDNet | 78.0 % | 81.6 % | -3.6 (-8.2 to +0.3) | 2 / 7 | -2.5 | 7 of 27 |
| `rotated_riemann_unsupervised` minus `within_subject_recentred` | MDM | 78.2 % | 76.9 % | +1.4 (-0.3 to +3.5) | 5 / 3 | +1.0 | 5 of 9 |
| `rotated_riemann_unsupervised` minus `within_subject_stretched` | SPDNet | 78.0 % | 81.5 % | -3.5 (-7.2 to -0.5) | 2 / 7 | -2.8 | 6 of 27 |
| `rotated_riemann_unsupervised` minus `within_subject_stretched` | MDM | 78.2 % | 76.9 % | +1.3 (-0.4 to +3.4) | 5 / 3 | +0.9 | 5 of 9 |
| `rotated_riemann_unsupervised` minus `within_subject` | SPDNet | 78.0 % | 74.3 % | +3.7 (-2.1 to +9.6) | 6 / 2 | +1.4 | 18 of 27 |
| `rotated_riemann_unsupervised` minus `within_subject` | MDM | 78.2 % | 73.1 % | +5.1 (+0.9 to +10.0) | 7 / 2 | +3.0 | 7 of 9 |
| `rotated_riemann_calibration` minus `within_subject` | SPDNet | 72.6 % | 74.3 % | -1.8 (-8.0 to +4.8) | 4 / 5 | -4.2 | 9 of 27 |
| `rotated_riemann_calibration` minus `within_subject` | MDM | 71.4 % | 73.1 % | -1.8 (-4.2 to +0.2) | 3 / 6 | -2.1 | 3 of 9 |

- The MDM gives the same balanced accuracy with both rotations for all 9 subjects (the MDM does not depend on the seed: 9 distinct results). This does not show that the rotations are equivalent. The MDM uses only the pooled class means of the rotated sources, and the Riemannian mean is equivariant under orthogonal congruence (the mean of Q C Qᵀ is Q M Qᵀ). Both rotations put these means equally close to the target class means (loss 0.0324, equal to 1e-7), so the MDM cannot see the difference.
- The SPDNet changes by up to 6.3 points in one run (calibration) and 3.5 points (unsupervised), but the subject-level differences are small and their intervals include 0: -0.8 points (calibration) and +0.1 point (unsupervised). These differences are within the seed-to-seed range of the same rotation in job 10 (range over the 3 seeds of a subject: 3.2 points in mean and 6.9 at most for `rotated_calibration`, 1.9 and 4.2 for `rotated_unsupervised`).
- The conclusions of the control of section 10 do not change with the AIRM distance: the within-subject SPDNet aligned by its own statistics stays better than the best rotated cross-subject variant (-3.6 points, better for 2 of 9 subjects), and for the MDM the two are not different (+1.4 points, interval -0.3 to +3.5).

## 16. SPDNet margin along rank-one and rank-two rays at large distances (`spdnet_margin_limit_*`)

Question: is the SPDNet margin bounded along the rank-one and rank-two directions of section 6, so that a minimum margin is out of reach? Same networks, splits, trials (6032) and budget as section 6. The initial margin, the first eigenvalue and the budget are equal to job 6 on all 6032 trials (difference 0). The SPDNet margin is a difference of logits: its values cannot be compared with the AIRM margin of the MDM.

Directions (unit norm, so r is the AIRM distance to the trial): `first_axis` (sign(lambda_1) u_1 u_1ᵀ), `second_axis` (sign(lambda_2) u_2 u_2ᵀ) and `rank_two` ((lambda_1 u_1 u_1ᵀ + lambda_2 u_2 u_2ᵀ) / sqrt(lambda_1^2 + lambda_2^2)). Expected behaviour (derivation in `scripts/sweeps/spdnet_margin_limit.py`): an axis with a positive weight a gives one eigenvalue of C(r) that grows like e^(a r). The BiMap layer W^T C(r) W and the batch normalisation (a congruence in evaluation mode) keep one growing eigenvalue, LogEig turns it into a term a r p pᵀ, and the linear layer gives a margin that becomes linear in r. An axis with a negative weight makes an eigenvalue of C(r) tend to 0, but W^T C(r) W stays positive definite, so the margin tends to the margin of the limit matrix C - v vᵀ. For the rank-two direction with opposite signs, the slope is the weight of the positive axis times the slope of that axis alone.

Columns: margins at 1, 2 and 5 budgets and at r = 5, 10, 15, 20; for a growing direction, `slope` = (m(20) - m(15)) / 5, `slope_previous` = (m(15) - m(10)) / 5 and `intercept`; for a converging direction, margins at r = 50 and 100 and `limit` (margin of the limit matrix); `supremum` (`inf` for a positive slope). The slope and the `supremum` use r at most 20: e^r makes the small eigenvalues of W^T C(r) W inaccurate in float64. The margins at 5 budgets reach r = 33.1 for growing directions on 4.3 % of the trials; there, the secant slope beyond r = 20 is 0.994 to 1.015 times the slope over [15, 20] (387 direction cases). Tables: `spdnet_margin_limit_trials.csv.gz`, `spdnet_margin_limit_summary.csv`.

| 6032 trials | First axis | Second axis | Rank two |
|---|---|---|---|
| Growing (positive weight) | 3051 | 2970 | 5982 |
| Of these, positive slope | 3051 (100 %) | 2970 (100 %) | 5982 (100 %) |
| Slope, median (q1-q3) | 4.26 (3.59-4.74) | 3.80 (3.24-4.11) | 2.76 (2.41-3.20) |
| Converging (negative weight) | 2981 | 3062 | 50 |
| Limit, median (q1-q3) | 26.1 (22.5-29.3) | 23.3 (20.3-25.9) | 40.1 (37.8-42.2) |
| Margin at 1x budget, median | 9.44 | 8.17 | 13.7 |

- No minimum margin is out of reach for the SPDNet (measured up to r = 20, derived beyond). The margin grows linearly along every growing direction: the slope is positive on every trial, and the slopes over [10, 15] and [15, 20] differ by at most 0.04 % for the single axes. Along every converging direction, the margin tends to a positive limit (100 % of the trials), at a median of 10.6 (first axis) and 9.1 (second axis) times the initial `|margin|` (median initial margin -2.48). The margin at the 1x budget is 36 % (first axis) and 35 % (second axis) of this limit in median.
- 99.2 % of the trials have at least one unbounded direction among the three. The two axes have opposite signs on 98.5 % of the trials (section 6), so one of them grows. The 50 other trials have two negative eigenvalues: every direction converges, to a limit of 40.1 in median for the rank-two direction.
- The rank-two slope is the predicted slope (weight of the positive axis times the slope of that axis) to 0.05 % on all 5943 trials with opposite signs (ratio 1.000005 to 1.000542). This checks the derivation. The rank-two slope over [10, 15] differs from the slope over [15, 20] by more than 1 % on 2019 trials. A probable reason (not tested): the shrinking axis converges with the rate e^(-|a| r), with a weight |a| below 1, so its effect is not negligible at r = 10.
- Difference with the MDM: the AIRM distance to a centre grows like r for every rank-one ray, so the MDM margin, a difference of two distances, stays bounded. The SPDNet logits are linear in the matrix logarithm after the BiMap and batch-normalisation layers, so a growing eigenvalue gives a linear term with a slope set by the linear layer. The observed slopes are all positive, so the network gets more confident without limit when the power along the growing axis increases. This is a property of the trained networks, measured up to r = 20 and derived beyond, not of all SPDNets.

## 17. Smallest number of rank-one components of a counterfactual (`mdm_minimal_rank_*`, `spdnet_minimal_rank_*`)

Question: how many rank-one components does a counterfactual need? Same MDM, splits, trials (3830) and budget as section 1, and same networks, splits, trials (6032) and budget as section 6. Each job runs for kappa = 0 and kappa = 0.1 (a counterfactual must reach a margin above kappa; MDM margin: d(current centre) - d(target centre); SPDNet margin: logit(target) - logit(current)). Code: `utilities/minimal_rank.py`, `scripts/sweeps/minimal_rank_rows.py` (the computation of one trial and the list of columns), `scripts/sweeps/mdm_minimal_rank.py`, `scripts/sweeps/spdnet_minimal_rank.py`, `scripts/sweeps/minimal_rank_summary.py` (the merged tables).

Definitions. A symmetric direction S in the whitened coordinates of the trial C has the eigen-decomposition S = sum_i lambda_i u_i u_iᵀ, with signed eigenvalues (no singular value decomposition). Each term is a rank-one component: it changes the power of one virtual signal, up for a positive lambda_i and down for a negative one. The truncation S_k keeps k components. Along its ray C(r) = C^1/2 exp(r S_k / ||S_k||) C^1/2, the change C(r) - C has rank k. The smallest flipping rank k_min is the smallest k whose ray reaches kappa within the budget (`kmin_1x`) or within 3 budgets (`kmin_3x`). A trial with no such k has no k_min (NaN in the trials, infinite in the medians).

Search. Every ray uses a grid with the step of the 65-point grid of the budget, up to 3 budgets (192 points), then a bisection to 1e-6 (`first_crossing`, `ray_grid`). The 1x grid is a subset of this grid, so a distance at most the budget is the result of the 1x search of sections 1 and 6.

Three methods give the flip distances of k = 1, ..., 22:

- `gradient`: S = G, the margin gradient at C, and S_k keeps the k components with the largest `|lambda_i|`. k = 1 is the gradient axis of sections 1 and 6, k = 2 the rank-two direction of section 6, k = 22 the full gradient.
- `magnitude` and `contribution`: S = S* = `whitened_log(C, X*)`, with X* an iterative full-rank counterfactual (below). `magnitude` keeps the k components of S* with the largest `|lambda_i|`. `contribution` keeps the k components with the largest first-order contribution to the margin, lambda_i u_iᵀ G u_i (the contributions add up to <S*, G>, so the components that lower the margin to first order come last).

Iterative full-rank counterfactual (`margin_ascent`). Riemannian gradient ascent of the margin: at the current point X_t, the margin gradient G_t in the whitened coordinates of X_t (the Riemannian gradient for the AIRM metric), then a step of AIRM length 0.005 along G_t / ||G_t||: X_t+1 = X_t^1/2 exp(0.005 G_t / ||G_t||) X_t^1/2. The gradient is computed again at each step. The ascent stops at the first point above kappa, and a bisection on the last step (to 1e-6) finds the crossing on this step. There is no ball around C, as in projected gradient descent with a fixed radius: the only limit is the step count, ceil(3 x budget / 0.005), so the path is at most 3 budgets plus one step long. Its end point X* is a point of a discretised steepest-ascent curve. It is not the closest counterfactual in general. Step-size check: every trial runs again with the step 0.00125 (`ascent_fine_*`). The check compares two step sizes; it does not give an order of convergence. The distances differ by at most 2.9e-4 (MDM, relative) and 2e-5 (SPDNet), and the effective rank (entropy) by at most 9e-4 (MDM) and 5e-6 (SPDNet). The strongest axis is the same with both steps for every trial except one (MDM, kappa 0.1, subject 8, `ascent_fine_first_axis_cosine` 3.4e-5, probably two near-equal eigenvalues). For the SPDNet, the path is almost a geodesic, so both steps land on the same bisection points and the median difference is exactly 0: the check is weak for this model.

Columns of `<model>_minimal_rank_trials.csv.gz` (one row per trial and kappa; the docstring of `scripts/sweeps/minimal_rank_rows.py` gives the details):

- `<method>_k<kk>_distance` for kk = 01 to 22 (NaN when the ray does not reach kappa within 3 budgets), `<method>_kmin_1x`, `<method>_kmin_3x`, and `<method>_k_within_10_percent`, `<method>_k_within_25_percent`: the smallest k whose distance is at most 1.1 and 1.25 times the distance of k = 22;
- `gradient_eigenvalues` (the 22 signed eigenvalues of G by decreasing magnitude), `gradient_first_share` = `|lambda_1| / ||G||`;
- `ascent_*`: success, AIRM distance from C to X*, path length, steps, margin, and the same with the fine step (`ascent_fine_*`, with `ascent_fine_first_axis_cosine`, the `|cos|` between the strongest axes of the two S*);
- `counterfactual_*`: for S*, its eigenvalues, `effective_rank_entropy` (exp of the entropy of lambda_i^2 / sum lambda^2: 1 for one component, 22 for 22 equal components), `effective_rank_threshold` (components with `|lambda_i|` above 1 % of `|lambda_1|`), `first_share`, `first_axis_gradient_cosine` (`|cos|` between the strongest axes of S* and G), `gradient_cosine` (<S*, G> / (||S*|| ||G||)), `negative_contributions`; `orderings_same_first_axis`;
- `<name>_check_*` for the counterfactuals at `<method>_kmin_1x`, `<method>_kmin_3x` and for X* (`ascent`): see the checks below. These columns hold booleans and NaN (no counterfactual): filter on `notna()` before `astype(bool)`, because `astype(bool)` turns NaN into True.

Tables: `<model>_minimal_rank_summary.csv` (per scope, kappa and method, `ascent` for the iterative counterfactual), `<model>_minimal_rank_checks.csv`, `<model>_minimal_rank_agreement.csv`, `<model>_minimal_rank_comparisons.csv` (subject-level comparisons). Distance ratios use the trials where both distances are finite, and the tables give their count.

Agreement with the earlier jobs (`<model>_minimal_rank_agreement.csv`). With kappa = 0 and the 1x budget, k = 1 and k = 22 of the MDM give the same successes and the same distances as the `gradient_rank1` and `gradient` directions of job 1 on all 3830 trials (difference 0, 3741 and 3829 successes). For the SPDNet, k = 1, 2 and 22 are equal to the `first_axis`, `rank_two` and `gradient` directions of job 6 and to the directions of job 3 on all 6032 trials (difference 0). The budgets are equal (difference 0). The MDM gradient axis also agrees with job 8 (kappa 0 and 0.1, 1x) and job 11 (kappa 0.1, 3x): same successes on all 3830 trials and distances within 9.7e-7. These jobs use another search code (`utilities/rank_one_optimization.py`), so their distances differ by less than the bisection tolerance.

Checks (`<model>_minimal_rank_checks.csv`). Each counterfactual at k_min is rebuilt without a matrix exponential: C + sum_i (exp(r lambda_i / ||lambda||) - 1) v_i v_iᵀ with the patterns v_i = C^1/2 u_i (`rebuild_on_ray`). Then `verify_counterfactual` checks the SPD matrix, the rank of the change (at most k, singular values above 1e-10 ||C||), the AIRM distance (equal to the reported distance to 1e-6) and the prediction. For the MDM, the prediction and the margin of the rebuilt matrix come from the pyRiemann MDM, the model of the search: this check confirms the matrix and the threshold, not the model. For the SPDNet, they come from the frozen float64 network, and the original float32 network gives a second prediction and margin (the only check that does not use the code path of the search). X* is checked as it is (its change has full rank).

| Model, kappa | Counterfactuals checked | Passed | Largest rebuild difference / max\|C\| | Float32 network predicts the target | Float32 margin above kappa |
|---|---|---|---|---|---|
| MDM, 0 | 26810 (7 x 3830) | 26810 | 5.7e-13 | | |
| MDM, 0.1 | 26807 | 26805 | 3.7e-11 | | |
| SPDNet, 0, k_min | 6032 per method | 6032 | 1.4e-14 | 3091 (gradient), 3049 (magnitude, contribution) | the same |
| SPDNet, 0, X* | 6032 | 6032 | | 3086 | 3085 |
| SPDNet, 0.1, k_min | 6032 per method | 6032 | 1.4e-14 | 6032 | 3149 (gradient), 3116 (magnitude, contribution) |
| SPDNet, 0.1, X* | 6032 | 6032 | | 6032 | 3126 |

- Every SPD, rank and distance check passes (largest distance error 2.7e-9). The rank of the change at k_min is 1 in median, as k_min.
- MDM, kappa 0.1: 3 trials have no `gradient_kmin_1x` (3827 counterfactuals). Two counterfactuals at 3 budgets fail the strict test margin > kappa: subject 2, `gradient_kmin_3x` (k = 2) and `magnitude_kmin_3x` (k = 1), at 2.05 and 2.54 budgets, with a pyRiemann margin of 0.099999991 and 0.099999999. The search places the counterfactual on the threshold, and the two margin computations differ at the level of the tolerance, as in section 11.
- SPDNet, kappa 0: the float32 network predicts the target class for about half of the counterfactuals only (3049 to 3091 of 6032), as in notebook 09. The float64 margin at the counterfactual is about 1e-6, and the float32 margin differs from the float64 margin by 9e-5 in median (6e-3 at most). With kappa = 0.1, the float32 network predicts the target class for all 6032 counterfactuals of every method, but its margin is above 0.1 for about half of them only, for the same reason. A minimum margin removes the class change caused by float32 rounding, but the float32 margin still sits on the threshold.

### Results, MDM (3830 trials)

| | kappa 0 | kappa 0.1 |
|---|---|---|
| Rank one (gradient axis) reaches kappa within 1x / 3x | 97.7 % / 100 % | 81.7 % / 98.6 % |
| `gradient`: k_min (1x) = 1 / 2 / 3 / 4 or more / none | 97.7 / 1.8 / 0.4 / 0.1 / 0 % | 81.7 / 13.4 / 2.7 / 2.2 / 0.1 % |
| `gradient`: k_min (1x), median (q1-q3), largest | 1 (1-1), 6 | 1 (1-1), 18 |
| `gradient`: k_min (3x) = 1 | 100 % | 98.6 % (others 2 or 3) |
| `magnitude`: k_min (1x) = 1 / 2 / 3 / 4 or more | 99.2 / 0.8 / 0 / 0 % | 87.2 / 10.1 / 2.1 / 0.7 % |
| `contribution`: k_min (1x) = 1 / 2 / 3 / 4 or more | 99.0 / 1.0 / 0 / 0 % | 86.4 / 10.7 / 2.2 / 0.7 % |
| `gradient`: smallest k within 10 % of k = 22, median (q1-q3) | 5 (4-7) | 5 (4-7) |
| `gradient`: smallest k within 25 % of k = 22, median (q1-q3) | 3 (2-4) | 3 (2-4) |
| `gradient`: distance of k = 1, 2, 3, 5, 10 / k = 22, median | 1.68, 1.31, 1.19, 1.08, 1.014 | 1.72, 1.31, 1.18, 1.07, 1.013 |
| `gradient_first_share`, median (q1-q3) | 0.58 (0.54-0.62) | |
| X* within 1x | 100 % | 100 % |
| X* / full gradient (k = 22), median (q1-q3) | 0.986 (0.962-0.996) | 0.952 (0.919-0.973) |
| X* closer than the full gradient | 99.2 % | 100 % |
| Rank-one cost: gradient axis / X*, median (q1-q3; 5 %-95 %) | 1.74 (1.62-1.88; 1.52-2.26), 3830 trials | 1.83 (1.68-2.09; 1.54-3.36), 3775 trials (lower bound) |
| Effective rank of S* (entropy), median (q1-q3) | 7.1 (6.2-9.5) | 7.0 (6.2-9.4) |
| `\|cos\|` strongest axis of S* / gradient axis, median (q1) | 0.9987 (0.9954) | 0.9954 (0.9874) |
| Same strongest component in both orders | 97.5 % | 96.4 % |
| Step 0.00125 against 0.005: relative distance difference, median (largest) | 7e-5 (2.4e-4) | 1.2e-4 (2.9e-4) |

Per subject (`gradient`, `magnitude` for k_min with the iterative counterfactual):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Trials | 481 | 303 | 529 | 420 | 310 | 386 | 403 | 548 | 450 |
| `gradient` k_min (1x) = 1, kappa 0 | 97.9 % | 94.4 % | 99.6 % | 100 % | 99.4 % | 100 % | 100 % | 97.6 % | 90.0 % |
| `gradient` k_min (1x) = 1, kappa 0.1 | 95.0 % | 19.1 % | 91.9 % | 85.2 % | 48.1 % | 93.8 % | 97.8 % | 90.0 % | 82.4 % |
| `magnitude` k_min (1x) = 1, kappa 0.1 | 99.4 % | 26.1 % | 97.9 % | 90.7 % | 51.9 % | 98.2 % | 98.8 % | 99.1 % | 89.1 % |
| `gradient` k within 10 % of k = 22, median | 3 | 8 | 4 | 7 | 7 | 8 | 5 | 4 | 5 |
| `gradient_first_share`, median | 0.64 | 0.45 | 0.58 | 0.54 | 0.49 | 0.56 | 0.61 | 0.61 | 0.62 |
| Rank-one cost, median, kappa 0 | 1.53 | 2.25 | 1.76 | 1.85 | 2.05 | 1.78 | 1.62 | 1.65 | 1.65 |
| Rank-one cost, median, kappa 0.1 | 1.57 | 3.46 | 1.83 | 2.08 | 2.66 | 1.94 | 1.71 | 1.72 | 1.72 |

- **Within the budget, one component is almost always enough.** With kappa 0, the strongest gradient axis reaches the boundary within the budget for 97.7 % of the trials, and within 3 budgets for all of them. The 89 other trials need 2 to 6 components of the gradient (69 need 2), and 45 of them are trials of subject 9. The strongest component of S* does a little better (99.2 %, the others need 2). So k_min mostly measures the budget, not the structure of the counterfactual: with 3 budgets, k_min is 1 for 100 % of the trials.
- **A minimum margin needs more components within the same budget.** With kappa 0.1, k_min (1x) is 1 for 81.7 % of the trials (gradient). Subjects 2 and 5 need more than one component for most trials (19.1 % and 48.1 % with k_min = 1): these are the subjects whose class centres are closest (section 14), and the rank-one margin limit is lowest for them. With 3 budgets, 98.6 % of the trials need one component again. This is an association with the subject; the job does not test a cause.
- **The distance, not the flip, needs several components.** The rank-one counterfactual is 1.68 times further than the full gradient in median. The smallest k within 10 % of the full-gradient distance is 5 in median (4-7), and within 25 % it is 3 (2-4). It depends on the subject (median 3 for subject 1, 8 for subjects 2 and 6) and goes with the share of the strongest component: correlation -0.73 between `gradient_first_share` and this k (3830 trials, association).
- **The first-order estimate explains the distance ratios.** With an almost linear margin along each ray, the distance of S_k is about |margin| / slope, and the slope of S_k is ||(lambda_1, ..., lambda_k)||. So d_k / d_22 is about ||lambda|| / ||(lambda_1, ..., lambda_k)||. The measured ratio is 0.98 to 0.99 times this estimate in median for k = 1, 2, 3 and 5 (kappa 0).
- **Cost of the rank-one constraint.** The iterative counterfactual X* is a little closer than the full gradient step (0.986 in median, closer for 99.2 % of the trials), and its strongest axis is the gradient axis (median `|cos|` 0.9987). The rank-one gradient axis is 1.74 times further than X* in median (1.52 to 2.26 for 90 % of the trials), and 1.83 times with kappa 0.1 (3775 trials where both reach kappa within 3 budgets). With kappa 0.1 this is a lower bound: the 55 trials where the rank-one ray does not reach kappa within 3 budgets have the largest cost and are not in the ratio. The cost is above 1 on every subject (subject-level bootstrap interval of the mean of the median log-ratio: 0.51 to 0.66 at kappa 0). It is the largest for subjects 2 and 5.
- **S* is not low-rank.** Its effective rank (entropy) is 7.1 in median, and 21 of its 22 components are above 1 % of the strongest in median. The truncations of S* give the same picture as the truncations of G: the strongest component carries 0.59 of the length of S* in median (0.58 for G).
- **The two orders give almost the same k.** The magnitude and the contribution orders choose the same strongest component for 97.5 % of the trials. Subject-level differences (bootstrap 95 % intervals, 9 subjects): the share of trials with k_min (1x) = 1 is 0.2 points larger with the magnitude order (0 to 0.5 points, 3 subjects larger, none smaller), and the k within 10 % is 0.015 smaller (0.006 to 0.026). The contribution order does not give smaller explanations. The truncated gradient gives slightly smaller k within 10 % than the truncated S* (5.69 against 5.88 in subject mean, interval of the difference -0.28 to -0.11). The two references differ: each method uses its own k = 22, the full gradient for `gradient` and X* for `magnitude` and `contribution`, and X* is 1.4 % closer (4.8 % with kappa 0.1). So this difference does not compare the explanation sizes against one common distance, and a smaller share of k_min = 1 (97.7 % against 99.2 % of the trials; subject-level difference -1.5 points, interval -2.6 to -0.5), because its rank-one axis is a little further than the strongest axis of S*.
- **The distance is not monotone in k for the MDM.** For 2754 of 3830 trials (kappa 0), one more component of the gradient makes the flip a little further at some k (median largest increase 0.04 %, at most 10 %, above 1 % for 186 trials). A probable reason (not tested): each truncation has a larger first-order slope than the previous one, but the MDM margin is not linear. With kappa 0.1, 3585 trials are not monotone (largest increase above 1 % for 350 trials, at most 12.5 %). For 3 trials (all of subject 9), a k flips within the budget and k + 1 does not (15 trials with kappa 0.1, also of subject 9). k_min is the smallest k, not a threshold above which every k flips.

### Results, SPDNet (6032 trials)

| | kappa 0 | kappa 0.1 |
|---|---|---|
| k_min (1x) = 1, all methods | 100 % | 100 % |
| `gradient`: smallest k within 10 % of k = 22, median (q1-q3), values | 6 (6-6), 5 to 8 | the same |
| `gradient`: smallest k within 25 % of k = 22, median (q1-q3) | 4 (3-4) | the same |
| `gradient`: distance of k = 1, 2, 3, 5, 10 / k = 22, median | 1.94, 1.44, 1.27, 1.12, 1.016 | the same to 3e-4 |
| `gradient_first_share`, median (q1-q3) | 0.52 (0.48-0.55) | |
| X* / full gradient, median (q1-q3) | 0.99997 (0.99990-0.99999) | 0.99997 |
| Rank-one cost: gradient axis / X*, median (q1-q3; 5 %-95 %) | 1.94 (1.83-2.07; 1.66-2.25) | 1.94 |
| Effective rank of S* (entropy), median (q1-q3) | 8.0 (7.5-8.8) | 8.0 |
| `\|cos\|` strongest axis of S* / gradient axis, median | 0.999996 | 0.999995 |
| Step 0.00125 against 0.005: largest relative distance difference | 2e-5 | 1.4e-5 |

- Every method flips every trial with one component within the budget, for both kappa values. The SPDNet margin starts at -2.48 in median, so kappa = 0.1 moves the threshold by little for most trials. The medians of the ratios d_k / d_22, the shares of k_min = 1 and the k within 10 % are the same as with kappa 0 (ratios to 3e-4 in median, 3.9e-3 at most per trial). The distances themselves are 4 % larger in median, and much larger for trials whose initial margin is near 0 (up to 110 times).
- The steepest-ascent curve is the gradient ray: X* is at 0.99997 times the full-gradient distance, its strongest axis is the gradient axis (`|cos|` 0.999996), and S* has the components of G. So the magnitude and contribution orders give the same k as the truncated gradient, within 0.001 in subject mean. This suggests that the SPDNet margin is almost linear in the whitened coordinates of the trial over the budget distances. It is inferred from X*, not measured (section 16 finds slopes that change by more than 1 % at larger distances).
- The distance ratios are the first-order estimate ||lambda|| / ||(lambda_1, ..., lambda_k)|| (measured / estimated 1.0003, 1.0001, 1.0 and 1.0 in median for k = 1, 2, 3, 5), and the distance decreases with k on every trial. The smallest k within 10 % of the full gradient is therefore the number of components that carry 1 / 1.1^2 = 83 % of ||G||^2 for 6027 of 6032 trials (the 5 others differ by one component): 6 in median (5 to 8), 6 or 7 in median for every subject.
- Cost of the rank-one constraint: 1.94 in median, 1.68 to 2.18 in median per subject (subject-level bootstrap interval of the mean of the median log-ratio: 0.62 to 0.72). The rank-two direction of section 6 removes a large part of it (1.44 times the full gradient).

Other numbers of the truncations:

- Distance of the k strongest components of the gradient divided by the distance of the full gradient, median at kappa 0, for k = 1, 2, 3, 4, 5, 6, 8 and 10: MDM 1.68, 1.31, 1.19, 1.12, 1.08, 1.05, 1.03, 1.01; SPDNet 1.94, 1.44, 1.27, 1.18, 1.12, 1.08, 1.04, 1.02.
- For the SPDNet, the measured ratio is within 0.3 % of the first-order estimate for 90 % of the trials. For the MDM, it is 1 to 2 % below the estimate in median for k from 1 to 6.
- Among the three strongest components, at least one increases the power and at least one decreases it on all the SPDNet trials and on 74 % of the MDM trials.
- Truncations of S* at kappa 0: the median k within 10 % is the same with the magnitude and the contribution orders (5 for the MDM, 6 for the SPDNet). The mean number of components (mean of the trials of each subject, then of the subjects) is 5.88 (magnitude) against 5.89 (contribution) for the MDM, and 6.18 in both cases for the SPDNet. For the gradient, the two orders are the same, because the first-order contribution of component j is lambda_j^2.

### Limits

- k_min depends on the budget. Within the budget (distance to the opposite MDM centre), one component flips almost every trial of both models, so the answer "one component" is an answer about this budget. The distance-based sizes (smallest k within 10 % or 25 % of the full-rank distance) depend on the chosen tolerance.
- X* is the end of a discretised steepest-ascent curve, not the closest counterfactual of any rank. A closer full-rank counterfactual would make the rank-one cost larger. The step check (0.005 against 0.00125) shows that the curve is resolved, not that it is optimal.
- The truncations keep the eigenvalues of S* or G and follow a ray. Other rank-k counterfactuals (for example with optimised weights or axes, as in section 7) can be closer, so k_min is an upper bound of the smallest rank that flips within the budget along these constructions. Section 20 optimises the rank-two direction: it is 0.99 (MDM) and 0.9998 (SPDNet) times the k = 2 truncation of the gradient in median.
- For the MDM, the independent check uses the same pyRiemann model as the search. For the SPDNet, the float32 network does not confirm half of the counterfactuals at kappa 0, and it confirms the class but not the margin at kappa 0.1.
- The SPDNet seeds and splits share test trials. The subject-level comparisons use the 9 subjects as units; the per-trial shares and medians pool all the trials.

## 18. Electrode maps of the counterfactuals (`*_electrode_maps_*`, `*_pattern_*`)

Questions: which electrodes carry a counterfactual explanation, do two electrode maps of the same counterfactual agree, and are the rank-one patterns of a subject consistent and located over the motor areas of the hands? Same MDM, splits, trials (3830) and budget as section 1, and same networks, splits, trials (6032) and budget as section 3. Minimum margin 0. Code: `scripts/sweeps/electrode_map_rows.py` (the maps of one counterfactual, the closed form and the list of columns), `scripts/sweeps/mdm_electrode_maps.py`, `scripts/sweeps/spdnet_electrode_maps.py`, `scripts/sweeps/electrode_map_summary.py` (the merged tables), `scripts/sweeps/electrode_map_figures.py` (the scalp maps).

Directions. MDM: `reference` (geodesic toward the opposite class centre, rank 22), `gradient` (full margin gradient G, rank 22) and `gradient_rank1` (method 1: the axis u of the eigenvalue of G with the largest absolute value, sign s of this eigenvalue). SPDNet: `gradient` and `gradient_rank1`. The counterfactual X is the first flip on the ray within the budget, with the search of sections 1 and 3. A failed search has no counterfactual, so it has no map: 1 MDM `gradient` search and 89 MDM `gradient_rank1` searches fail, and every statistic of this section uses the other searches.

Notation. C is the covariance of the trial (22 x 22, SPD). Method 1 gives X = C^1/2 exp(s r u uᵀ) C^1/2 = C + a v vᵀ, with a = e^(s r) - 1, r the flip distance, the pattern v = C^1/2 u and the filter w = C^-1/2 u. The normalised pattern is ṽ_i = v_i / sqrt(C_ii) and the normalised filter is w̃_i = w_i / sqrt((C^-1)_ii). In this section, ṽ and w̃ are these unscaled vectors. The tables and the figures store them rescaled to unit norm (written ṽᵤ and w̃ᵤ below); the scale is constant per trial, so the electrode ranks are the same.

Maps of one counterfactual:

- Riemannian electrode map (method of de Surrel, Venot, Corsi and Yger, MLSP 2025): C^(-c) and X^(-c) are C and X without row and column c. A principal submatrix of an SPD matrix is SPD. The share of electrode c is 1 - δ(C^(-c), X^(-c)) / δ(C, X), with δ the AIRM distance. The share is in [0, 1]: a principal submatrix is a contraction for the AIRM distance, and for a rank-one change the closed form below gives it directly (f_c is in [0, 1]).
- Power map: 10 log10(X_ii / C_ii), in dB. The comparison with the Riemannian map uses its absolute value.
- Diagonal share: the share of ‖(X - C)_ij / sqrt(C_ii C_jj)‖_F^2 on the diagonal, the part of the change that a per-electrode power map can show. For a rank-one change it is Σ ṽ_i^4 / (Σ ṽ_i^2)^2.
- Agreement of the two maps: the Spearman rank correlation between the Riemannian map and the absolute power map of the same counterfactual (22 electrodes).

Closed form for a rank-one counterfactual. X^(-c) = C^(-c) + a v_(-c) v_(-c)ᵀ has one generalised eigenvalue 1 + a q_c and the others equal to 1, with q_c = v_(-c)ᵀ (C^(-c))^-1 v_(-c). The Schur complement gives q_c = vᵀ C^-1 v - w_c^2 / (C^-1)_cc = 1 - f_c, with f_c = w_c^2 / (C^-1)_cc = w̃_c^2, the squared unscaled normalised filter (‖u‖ = 1, so Σ f_c is not 1 in general). Do not apply this formula to the unit-norm `filter_*` columns. So the share of electrode c is 1 - |log(1 + a (1 - f_c))| / |log(1 + a)|, an increasing function of f_c, and the power change is 10 log10(1 + a ṽ_c^2), an increasing function of ṽ_c^2. **For a rank-one counterfactual, the Riemannian map ranks the electrodes as the normalised filter, and the power map ranks them as the normalised pattern.** Checks on all the rank-one counterfactuals: the closed form gives the computed shares with an error of at most 1.15e-10, the Spearman correlation between the Riemannian map and w̃^2 is 1, and the Spearman correlation between the absolute power map and ṽ^2 is 1. The computed δ(C, X) equals the flip distance to 1.1e-11.

Pattern maps (analysis B). The axis u and the pattern v are defined up to their sign, so the summaries do not use the sign. Each pattern is scaled to unit norm (ṽᵤ). Over the trials of a group (subject or all subjects, target class or both): (1) the mean energy map ṽ_i^2; (2) the leading eigenvector of the mean of ṽ ṽᵀ (the "leading pattern"), with its eigenvalue, the `explained_share` (the trace is 1: the value is 1 when all the patterns are equal, and near 1/22 when they point everywhere). Motor areas of the hands: C3, C4 and their neighbours FC3, FC4, C1, C2, C5, C6, CP3, CP4 (10 of the 22 electrodes, so a uniform energy gives a share of 0.45; C3 and C4 alone: 0.09).

Baselines. Each trial also gets the patterns of a random unit axis (the first random direction of sections 1 and 3: generator seed 0 and the position of the trial in its test set). The axis is uniform on the sphere in whitened coordinates. Because the seed uses only the position, trials at the same position in different tasks share the same axis u: the 3830 MDM rows use only 58 distinct random axes. The baselines are therefore not independent draws per task, and part of the 0.99 agreement of the random leading patterns between subjects comes from this reuse. The conclusion does not change: the mean of ṽṽᵀ over random axes is the correlation matrix of the trial, so its leading pattern is the common mode. A pattern C^1/2 u keeps the common mode of C: all the electrodes of an EEG trial are positively correlated, so the patterns of any two axes are similar. The patterns of the random axes measure this part. The `random_axis_same_trial` rows compare method 1 with the random axis of the same trial, and the `method_1_axis` rows compare the whitened axes u directly, which do not have this bias. The tables also give the raw pattern v (sources `method_1_raw`, `random_raw`), without the normalisation by sqrt(C_ii).

Tables:

- `<model>_electrode_maps_trials.csv.gz`: one row per trial and direction. Columns per electrode: `riemannian_share_<electrode>`, `power_change_db_<electrode>`, and for method 1 `pattern_<electrode>` (ṽ), `raw_pattern_<electrode>` (v), `filter_<electrode>` (w̃), `random_pattern_<electrode>` and `random_raw_pattern_<electrode>`. Columns per whitened coordinate: `whitened_axis_<k>` (u) and `random_whitened_axis_<k>`. Each pattern, filter and axis has unit norm, and its largest absolute entry is positive. Other columns: `success`, `distance`, `budget`, `distance_ratio`, `counterfactual_distance` (δ(C, X) computed again), `diagonal_share`, `spearman_riemannian_power`, and for method 1 `eigenvalue_sign`, `power_factor` (e^(s r)), `spearman_riemannian_filter`, `spearman_power_pattern`, `closed_form_error`.
- `<model>_electrode_maps_summary.csv`: per scope (`all` or a subject), target class (`all` or a class) and direction.
- `<model>_electrode_maps_electrodes.csv`: the same groups, one row per electrode (median, quartiles, mean and rank of the Riemannian share; mean absolute power change and its rank; for method 1 the mean energy of ṽ, v, w̃ and of the random pattern, and the leading pattern).
- `<model>_pattern_maps.csv`: analysis B, per scope, target class and source.
- `<model>_pattern_agreement.csv`: `|cos|` between the leading patterns of two splits (same subject, network seed and target class), two network seeds (same subject, split and class), two subjects (same split, seed and class), and between the patterns or whitened axes of one trial with two network seeds, with the baselines above.
- `<model>_electrode_maps_agreement.csv`: the flip distances against jobs 1 and 3.

Agreement with the earlier jobs. On all 3830 MDM trials and all 6032 SPDNet trials, the successes and the flip distances of the three MDM directions and of the two SPDNet directions are equal to jobs 1 and 3 (difference 0). First task (subject 1, split 0, network seed 42): MDM 49 / 49 flips for each direction, median distance / budget 0.562 (reference), 0.268 (gradient) and 0.396 (method 1); SPDNet 52 / 52 flips, median 0.138 (gradient) and 0.270 (method 1), the value of notebook 07.

### Results, analysis A (two electrode maps)

| | MDM reference | MDM gradient | MDM method 1 | SPDNet gradient | SPDNet method 1 |
|---|---|---|---|---|---|
| Counterfactuals | 3830 | 3829 | 3741 | 6032 | 6032 |
| Diagonal share, median (q1-q3) | 0.070 (0.054-0.094) | 0.091 (0.061-0.117) | 0.114 (0.093-0.143) | 0.061 (0.048-0.083) | 0.091 (0.074-0.117) |
| Spearman Riemannian map / power map, per trial, median (q1-q3) | 0.09 (-0.15-0.31) | 0.29 (0.06-0.48) | 0.31 (0.14-0.46) | 0.05 (-0.15-0.24) | 0.10 (-0.08-0.27) |
| Trials with a positive Spearman correlation | 60.8 % | 79.9 % | 88.2 % | 56.9 % | 65.2 % |
| Spearman correlation of the two mean maps (all trials) | 0.75 | 0.82 | 0.67 | 0.25 | 0.39 |
| Riemannian mean map, first 4 electrodes | Pz, P2, C4, C3 | C4, C3, P2, CP4 | C4, C3, C6, P2 | C4, C6, Fz, POz | C4, C6, FC4, CP3 |
| Absolute power mean map, first 4 electrodes | CP4, P2, CP3, C4 | CP4, C4, CP2, C6 | CP4, C4, C6, CP2 | CP4, FC4, FC2, C4 | CP4, C4, C6, FCz |

Spearman correlation per trial, median, per subject (method 1):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| MDM | 0.16 | 0.06 | 0.36 | 0.27 | 0.23 | 0.44 | 0.49 | 0.33 | 0.30 |
| SPDNet | 0.09 | -0.10 | 0.34 | -0.06 | 0.11 | 0.14 | 0.25 | -0.01 | 0.01 |

- **Most of the change is off the diagonal.** The diagonal carries 11 % of the normalised change of a method 1 counterfactual of the MDM in median (9 % for the SPDNet, 6 to 9 % for the full-rank directions). A rank-one change with the same energy on all 22 electrodes gives 1/22 = 4.5 %, and the patterns of the random axes give 7.7 % in median (q1-q3 6.0-9.3 %, computed from the `random_pattern_*` columns of the trial tables). A per-electrode power map shows only this diagonal part; the cross-covariances carry the rest.
- **The two maps do not rank the electrodes the same way on one trial.** The median Spearman correlation is 0.31 for method 1 of the MDM and 0.10 for method 1 of the SPDNet, and it is near 0 for the reference geodesic of the MDM and the full gradient of the SPDNet. For method 1, the closed form gives the reason: the Riemannian map follows the normalised filter w̃ and the power map follows the normalised pattern ṽ, and the filter also cancels the activity that the other electrodes share.
- **The mean maps agree more for the MDM than for the SPDNet** (Spearman 0.67 to 0.82 for the MDM, 0.25 to 0.39 for the SPDNet).
- **The Riemannian map puts C3 and C4 first for method 1 of the MDM** (all trials: C4 rank 1, C3 rank 2). The power and pattern maps put CP4 first, C4 second and C3 eighth. For the SPDNet, both maps put C4 near the top (rank 1 and 2) and C3 low (17 and 16). Per subject, the first electrode of the Riemannian map is C3 (subjects 2 and 3), C4 (subject 7), or another electrode (central, centro-parietal, or parietal: P2 for subject 4), for the MDM.

### Results, analysis B (pattern maps of method 1)

All subjects and both target classes (normalised pattern ṽ; the raw pattern v gives the same values to 0.03):

| | MDM method 1 | MDM random axes | SPDNet method 1 | SPDNet random axes |
|---|---|---|---|---|
| Trials | 3741 | 3741 | 6032 | 6032 |
| Energy share on the motor areas (10 electrodes; uniform 0.45) | 0.60 | 0.49 | 0.55 | 0.49 |
| Energy share on C3 and C4 (uniform 0.09) | 0.157 | 0.101 | 0.115 | 0.100 |
| Energy share, left motor area (C3, FC3, C1, C5, CP3) / right (C4, FC4, C2, C6, CP4) | 0.17 / 0.43 | 0.25 / 0.24 | 0.22 / 0.32 | 0.25 / 0.24 |
| Rank of C3 / C4 in the mean energy map | 8 / 2 | 4 / 5 | 16 / 2 | 4 / 5 |
| First electrode of the mean energy map | CP4 | C5 | CP4 | C5 |
| Explained share of the leading pattern, all subjects pooled | 0.59 | 0.68 | 0.41 | 0.68 |

Per subject (both target classes; explained share of method 1 / of the random axes, energy share on the motor areas, first electrode, rank of C3 / C4):

| Subject | MDM explained share | MDM motor areas | MDM first electrode | MDM C3 / C4 rank | SPDNet explained share | SPDNet motor areas | SPDNet first electrode | SPDNet C3 / C4 rank |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.90 / 0.67 | 0.36 | CP3 | 20 / 17 | 0.69 / 0.68 | 0.41 | CP4 | 16 / 22 |
| 2 | 0.62 / 0.77 | 0.44 | FC3 | 4 / 12 | 0.93 / 0.77 | 0.43 | C1 | 6 / 21 |
| 3 | 0.68 / 0.72 | 0.70 | C3 | 1 / 7 | 0.95 / 0.72 | 0.62 | CP4 | 17 / 2 |
| 4 | 0.94 / 0.65 | 0.73 | CP4 | 16 / 2 | 0.54 / 0.66 | 0.50 | Fz | 11 / 15 |
| 5 | 0.93 / 0.76 | 0.60 | C4 | 20 / 1 | 0.47 / 0.75 | 0.55 | C5 | 12 / 6 |
| 6 | 0.95 / 0.60 | 0.54 | CP4 | 14 / 3 | 0.80 / 0.60 | 0.67 | CP3 | 2 / 12 |
| 7 | 0.95 / 0.65 | 0.71 | C4 | 18 / 1 | 0.90 / 0.65 | 0.62 | C4 | 17 / 1 |
| 8 | 0.80 / 0.70 | 0.54 | CP4 | 18 / 5 | 0.94 / 0.70 | 0.46 | CP3 | 21 / 10 |
| 9 | 0.90 / 0.58 | 0.78 | CP4 | 12 / 2 | 0.77 / 0.59 | 0.64 | C6 | 12 / 3 |

Agreement of the leading patterns (`|cos|`, median (q1-q3); both target classes):

| Comparison | MDM method 1 | MDM random axes | SPDNet method 1 | SPDNet random axes |
|---|---|---|---|---|
| Two splits, same subject (and network seed) | 0.989 (0.965-0.996) | 0.990 | 0.967 (0.649-0.990) | 0.991 |
| Two network seeds, same subject and split | | | 0.969 (0.822-0.993) | |
| Two subjects, same split (and seed) | 0.62 (0.28-0.84) | 0.992 | 0.38 (0.18-0.61) | 0.993 |
| Method 1 and random axes, same task and class | 0.64 (0.24-0.83) | | 0.52 (0.30-0.78) | |

Agreement on one trial (`|cos|`, median (q1-q3)):

| Comparison | MDM | SPDNet |
|---|---|---|
| Patterns ṽ of two network seeds | | 0.976 (0.899-0.994) |
| Whitened axes u of two network seeds | | 0.915 (0.808-0.954) |
| Pattern ṽ of method 1 and of the random axis | 0.51 (0.27-0.75) | 0.50 (0.27-0.73) |
| Whitened axis u of method 1 and the random axis | 0.150 (0.069-0.259) | 0.148 (0.069-0.246) |

SPDNet agreement between network seeds and between splits per subject (leading patterns unless stated, median `|cos|`):

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Two network seeds | 0.94 | 0.995 | 0.993 | 0.96 | 0.61 | 0.97 | 0.95 | 0.997 | 0.94 |
| Two network seeds, whitened axes of one trial | 0.85 | 0.79 | 0.96 | 0.86 | 0.76 | 0.92 | 0.89 | 0.96 | 0.89 |
| Two splits | 0.81 | 0.993 | 0.993 | 0.94 | 0.41 | 0.96 | 0.98 | 0.99 | 0.95 |
| MDM, two splits | 0.994 | 0.71 | 0.95 | 0.987 | 0.97 | 0.992 | 0.993 | 0.994 | 0.996 |

- **The patterns of one subject are consistent; the patterns of different subjects are not.** For 7 of the 9 subjects of the MDM, the leading pattern explains 0.80 to 0.95 of the patterns of the subject, above the random axes (0.58 to 0.76). For subjects 2 and 3 it is below the random axes. Pooled over subjects, the explained share falls to 0.59 (MDM) and 0.41 (SPDNet), and the leading patterns of two subjects have a median `|cos|` of 0.62 (MDM) and 0.38 (SPDNet), against 0.99 for the random axes.
- **The target class changes the pattern little.** The two target classes give the same first electrode for 8 of the 9 MDM subjects and 7 of the 9 SPDNet subjects (exceptions: MDM subject 2, FC3 against POz; SPDNet subject 2, C1 against FC1; SPDNet subject 5, C5 against C1). The explained share can differ by class (MDM subject 9: 0.97 against 0.81; subject 8: 0.87 against 0.73). For the MDM, the sign of the axis depends on the class: method 1 lowers the power of the component for 72.5 % of the counterfactuals toward the left hand and raises it for 73.5 % of the counterfactuals toward the right hand. The SPDNet shows almost no such effect (52 % and 53 %).
- **Pooled over subjects, the motor areas carry more energy than for the random axes, but mostly on one side.** MDM: 0.60 of the energy on the 10 motor electrodes (random axes 0.49), C3 and C4 0.157 (0.101). This does not hold for every subject: method 1 minus random is positive for 7 of the 9 MDM subjects (per subject: -0.13, -0.03, +0.21, +0.23, +0.11, +0.03, +0.21, +0.05, +0.29), and the SPDNet subjects 1, 2 and 8 are also below the random value. With 9 subjects, a bootstrap 95 % interval of the pooled MDM difference (0.109) is about 0.02 to 0.19. The right motor area carries 0.43, the left 0.17. C4 is in the first 3 electrodes for 5 subjects (4, 5, 6, 7, 9), C3 only for subject 3 (rank 1) and subject 2 (rank 4). The SPDNet gives the same picture with smaller shares (0.55 and 0.115), and C3 in the first 2 electrodes only for subject 6 (first CP3, C3 rank 2). So the patterns of method 1 do not show C3 and C4 together: a rank-one pattern holds one spatial component, and for most subjects this component is over the right motor area.
- **Splits.** The leading pattern of a subject is almost the same for two splits (MDM 0.989, SPDNet 0.967 in median), except subject 2 of the MDM (0.71) and subjects 5 and 1 of the SPDNet (0.41 and 0.81). The random axes give 0.99 for every comparison: their leading pattern is the common mode of C, the same for every subject. So `|cos|` between leading patterns is a weak test, and the comparison between subjects (0.62 and 0.38) is the informative contrast.
- **Network seeds.** For the SPDNet, two network seeds give almost the same leading pattern (0.969 in median) and almost the same pattern on one trial (0.976), except for subject 5 (0.61 and 0.64). The patterns hide part of the differences: the whitened axes u of one trial with two seeds agree with a median `|cos|` of 0.915 (q1 0.808), against 0.15 for a random axis, and 84 % of the pairs are above 0.5. The lowest subjects are 5 (0.76), 2 (0.79) and 1 (0.85). Example: for subject 1, split 0 (the case of section 3, where the MDM axis matches the strongest SPDNet axis with seed 42 and the second axis with seeds 0 and 1), the axes of seed 42 and of seeds 0 and 1 are almost orthogonal (median `|cos|` 0.04 and 0.02 over about 50 trials), but their patterns still have a median `|cos|` of 0.55 and 0.63, near the random baseline of 0.5. Seeds 0 and 1 agree (axes 0.77, patterns 0.91). So the change of the strongest axis with the seed is real for some tasks, and a pattern `|cos|` near 0.5 does not show agreement.

### Limits

- The Riemannian map of a counterfactual depends on the counterfactual (the direction and the flip distance), not only on the model. For method 1 it is a function of the normalised filter and of a = e^(s r) - 1.
- The maps use the successful searches only (89 MDM method 1 failures, 45 of them of subject 9).
- The energy shares depend on the normalisation of the pattern. The normalised and raw patterns give the same pooled shares to 0.03, but other normalisations (for example by the power of the subject) can give other ranks.
- The motor areas are a fixed list of 10 electrodes. The test is descriptive: the job does not test the significance of the differences with the random axes. Section 22 gives this test over the subjects.
- The SPDNet seeds and splits share test trials, and the MDM splits share test trials. The agreement medians pool pairs that are not independent.
- The electrode positions of the figures come from the `colin27_1005` montage of MNE (the new name of `standard_1005`, same positions).

## 19. Causal alignment of the left-out test session (`causal_alignment_*`)

Question: sections 5 and 10 align the second session of the left-out subject with the mean (and dispersion) of the complete second session. An online system cannot do this, because the later trials do not exist when it classifies a trial. Does a causal alignment keep the gain? Code: `scripts/sweeps/causal_alignment.py` (the task), `scripts/sweeps/causal_alignment_summary.py` (the merged tables), `scripts/sweeps/causal_alignment_figure.py` (the figure).

Causal rule. The statistics that align trial n of the second session use only the trials of the second session recorded before trial n, without their labels, and the first session of the same subject (recorded on an earlier day, with its labels). No label of the second session is used. The unit tests check that a change of the later trials changes no earlier alignment or prediction, and that a permutation of the second-session labels changes no alignment or prediction.

Trial order. The covariance file keeps the order of MOABB: session `0train`, then `1test`; in each session, the runs `0` to `5`; in each run, the trials in increasing time of their event (24 trials per run, 12 of each class). The task stops if the covariance file has no `runs` array, if the session names are not exactly `0train` and `1test`, or if the run numbers of the second session decrease. The covariance file has no event time, so the task cannot check the order of the events inside a run. That order is the file order. It was checked by hand on subject 1 only: the event samples increase inside each run. `trial_index` 0 is the first trial of run `0` of the second session.

Models. Same sources, networks, seeds and settings as section 10. One task trains five pairs of models (SPDNet and MDM):

| `model_training` | Training set | Same models as |
|---|---|---|
| `raw` | 8 raw subjects | section 10, `raw_second_session` |
| `recentred` | 8 subjects, each whitened by its own mean | section 10, `recentred_*` |
| `rotated` | 8 subjects recentred, stretched and rotated to the class means of the aligned first session of the left-out subject | section 10, `rotated_*` |
| `within` | 144 raw first-session trials of the left-out subject | section 10, `within_subject` |
| `within_recentred` | 144 first-session trials whitened by their own mean | section 10, `within_subject_recentred` |

Alignments of the second session (`alignment`). The `rotated` model also stretches each trial with the power of the same statistics (dispersion of the same trials around the same mean). The `recentred` and `within_recentred` models only recentre. `raw` and `within` get no alignment (`none`).

| `alignment` | Mean (and power) used for trial n | Causal |
|---|---|---|
| `offline_session_two` | complete second session (the earlier variant) | no, reference only |
| `session_one_mean` | first session | yes |
| `block_<N>`, N = 5, 10, 20, 40 | first N trials of the second session. These trials are calibration trials and are not evaluated | yes |
| `incremental_identity` | M_(n-1), with M_n = M_(n-1) #_(1/n) C_n (the point at the fraction 1/n of the AIRM geodesic from M_(n-1) to C_n) and M_0 = I. Trial 1 is not aligned, and M_1 = C_1 | yes |
| `incremental_session_one_weight_<k>`, k = 10, 144 | same update with M_0 = first-session mean and the step 1/(n + k): the first session counts as k trials | yes |
| `forgetting_<w>_identity`, w = 0.05, 0.1 | M_0 = I, step max(1/n, w): the incremental mean until 1/n < w, then a constant step (exponential forgetting) | yes |
| `forgetting_<w>_session_one`, w = 0.05, 0.1 | M_0 = first-session mean, step w from the first trial | yes |

With M_0 = first-session mean and the step 1/n of the request, M_1 = C_1: the start is forgotten after one trial and the variant is equal to `incremental_identity` from trial 2. For this reason the job gives the start a weight k. Stretching power of a causal alignment: the recursion gives each earlier trial and the start a weight (the product of the steps). The dispersion before trial n is the weighted mean of the squared AIRM distances to M_(n-1) of the earlier trials and, for a first-session start, of the first-session trials (weight of the start). With an identity start and fewer than 2 earlier trials, the power is 1 (no stretching).

Tables:

- `causal_alignment_trials.csv.gz`: one row per left-out subject, network seed, model, alignment and trial (159408 rows): label, both predictions, `evaluated` (false for the calibration trials of a block), `mean_distance_to_session_mean` (AIRM distance between the mean used for the trial and the mean of the complete second session, a diagnostic) and `stretch_power`.
- `causal_alignment_runs.csv`: scores of each run (subject and seed) for each `first_evaluated_trial` s in 0, 5, 10, 20, 40, on the trials s + 1 to 144. A block of N trials has rows only for s >= N, so the rows with the same s compare all alignments on the same trials.
- `causal_alignment_summary.csv`: per model, alignment and s: mean over the 9 subjects of the seed means, with the spread over subjects (`*_subject_std`, `*_subject_min`, `*_subject_max`), the predicted right-hand share, `*_bias` (mean of `|share - 0.5|`), and the paired difference with `offline_session_two` and `session_one_mean` of the same model on the same trials. The difference is paired over the 9 subjects (seed means): `*_difference_with_*` is its mean, `*_difference_with_*_standard_error` its standard error (standard deviation over subjects divided by 3) and `*_subjects_above_*` the number of subjects with a positive difference.
- `causal_alignment_trial_bins.csv`: accuracy on the trials 1-10, 11-20, 21-40 and 41-144 (not balanced accuracy: the bins are small and not balanced).
- `causal_alignment_reproduction.csv`: comparison of the complete-session rows with the rows of sections 10 and the control job that they repeat.

Reproduction. The seven rows that repeat earlier rows are equal for all 27 runs (largest difference of any score 1.1e-16): `raw`/`none` 66.0 % (SPDNet) and 59.8 % (MDM), `recentred`/`offline_session_two` 72.4 % and 71.5 %, `recentred`/`session_one_mean` 68.1 % and 65.9 %, `rotated`/`offline_session_two` 77.9 % and 78.2 %, `rotated`/`session_one_mean` 73.4 % and 71.4 %, `within`/`none` 74.3 % and 73.1 %, `within_recentred`/`offline_session_two` 81.6 % and 76.9 %.

Balanced accuracy of the second session, mean over 9 subjects (seed means), in brackets the lowest and highest subject. Blocks are scored on their evaluated trials (N + 1 to 144), the other rows on the 144 trials. Share: predicted right-hand share (the true share is 0.5).

| Model | Alignment | SPDNet | Share | MDM | Share |
|---|---|---|---|---|---|
| cross-subject | none | 66.0 % (52.8-84.7) | 0.45 | 59.8 % (49.3-78.5) | 0.43 |
| within-subject | none | 74.3 % (53.2-95.8) | 0.56 | 73.1 % (51.4-93.8) | 0.57 |
| cross-subject, recentred | complete session 2 (not causal) | 72.4 % (46.8-92.8) | 0.51 | 71.5 % (52.8-86.8) | 0.49 |
| cross-subject, recentred | session 1 | 68.1 % (49.8-86.6) | 0.58 | 65.9 % (52.1-78.5) | 0.52 |
| cross-subject, recentred | block 5 | 70.5 % (48.2-93.0) | 0.44 | 66.6 % (51.8-76.4) | 0.57 |
| cross-subject, recentred | block 10 | 70.9 % (49.3-92.5) | 0.46 | 67.4 % (51.0-86.0) | 0.56 |
| cross-subject, recentred | block 20 | 71.5 % (48.7-93.3) | 0.50 | 68.0 % (51.7-87.8) | 0.56 |
| cross-subject, recentred | block 40 | 71.0 % (49.2-92.0) | 0.50 | 66.9 % (52.8-85.6) | 0.57 |
| cross-subject, recentred | incremental, identity start | 72.8 % (46.8-92.8) | 0.50 | 71.0 % (52.8-85.4) | 0.52 |
| cross-subject, recentred | incremental, session 1 start, k = 10 | 72.3 % (46.8-90.7) | 0.52 | 69.8 % (52.8-86.1) | 0.52 |
| cross-subject, recentred | incremental, session 1 start, k = 144 | 70.5 % (49.1-87.5) | 0.57 | 69.0 % (52.1-79.9) | 0.53 |
| cross-subject, recentred | forgetting w = 0.05, identity start | 73.0 % (47.9-91.9) | 0.50 | 72.2 % (52.8-86.8) | 0.50 |
| cross-subject, recentred | forgetting w = 0.1, identity start | 73.2 % (49.3-91.2) | 0.50 | 72.8 % (52.1-87.5) | 0.49 |
| cross-subject, Procrustes | complete session 2 (not causal) | 77.9 % (49.1-97.0) | 0.51 | 78.2 % (49.3-95.1) | 0.49 |
| cross-subject, Procrustes | session 1 | 73.4 % (51.9-94.9) | 0.57 | 71.4 % (51.4-92.4) | 0.58 |
| cross-subject, Procrustes | block 5 | 77.4 % (53.8-94.8) | 0.50 | 77.2 % (57.7-94.3) | 0.59 |
| cross-subject, Procrustes | block 10 | 78.4 % (52.6-99.5) | 0.53 | 76.6 % (56.4-94.1) | 0.59 |
| cross-subject, Procrustes | block 20 | 76.4 % (50.3-95.9) | 0.55 | 75.8 % (50.8-95.1) | 0.59 |
| cross-subject, Procrustes | block 40 | 76.0 % (50.2-96.1) | 0.57 | 74.8 % (47.0-96.1) | 0.58 |
| cross-subject, Procrustes | incremental, identity start | 78.0 % (49.3-96.3) | 0.53 | 78.3 % (50.0-96.5) | 0.54 |
| cross-subject, Procrustes | incremental, session 1 start, k = 10 | 77.4 % (50.2-95.6) | 0.54 | 78.1 % (50.0-97.9) | 0.53 |
| cross-subject, Procrustes | incremental, session 1 start, k = 144 | 75.3 % (52.3-94.9) | 0.56 | 74.3 % (52.1-95.1) | 0.56 |
| cross-subject, Procrustes | forgetting w = 0.05, identity start | 77.7 % (48.8-96.8) | 0.51 | 78.5 % (51.4-96.5) | 0.52 |
| cross-subject, Procrustes | forgetting w = 0.1, identity start | 77.4 % (50.2-95.8) | 0.50 | 79.2 % (54.9-97.2) | 0.51 |
| within-subject, recentred | complete session 2 (not causal) | 81.6 % (59.7-97.5) | 0.50 | 76.9 % (49.3-97.2) | 0.51 |
| within-subject, recentred | session 1 | 75.0 % (54.9-96.5) | 0.56 | 73.1 % (51.4-93.8) | 0.57 |
| within-subject, recentred | block 5 | 80.4 % (58.4-99.0) | 0.51 | 75.6 % (56.3-97.8) | 0.65 |
| within-subject, recentred | block 10 | 79.8 % (59.6-98.5) | 0.51 | 75.9 % (54.9-96.3) | 0.65 |
| within-subject, recentred | block 20 | 78.8 % (56.9-96.5) | 0.56 | 73.8 % (52.3-95.9) | 0.64 |
| within-subject, recentred | block 40 | 78.9 % (58.3-97.4) | 0.57 | 72.0 % (49.9-96.2) | 0.63 |
| within-subject, recentred | incremental, identity start | 81.2 % (58.6-97.0) | 0.53 | 76.2 % (50.7-95.8) | 0.57 |
| within-subject, recentred | incremental, session 1 start, k = 10 | 80.9 % (58.8-97.2) | 0.54 | 76.2 % (50.0-96.5) | 0.56 |
| within-subject, recentred | incremental, session 1 start, k = 144 | 77.8 % (56.7-96.5) | 0.55 | 74.4 % (50.7-95.8) | 0.57 |
| within-subject, recentred | forgetting w = 0.05, identity start | 81.4 % (58.6-97.7) | 0.51 | 77.9 % (52.1-96.5) | 0.53 |
| within-subject, recentred | forgetting w = 0.1, identity start | 81.5 % (59.5-97.7) | 0.51 | 78.0 % (53.5-96.5) | 0.52 |

The variants `forgetting_<w>_session_one` are within 0.7 point of `forgetting_<w>_identity` for every model (see the summary). The standard deviation over the 3 seeds of the mean over the 9 subjects is at most 1.1 point (SPDNet) and 0 (MDM, deterministic).

Paired difference with the offline mean (`offline_session_two`) of the same model, in points of balanced accuracy: mean over the 9 subjects ± standard error, and in brackets the number of subjects above the offline mean. Rows without a block use all 144 trials of the second session. Block rows use the trials N+1 to 144 and are compared with the offline mean on the same trials. With 9 subjects (8 degrees of freedom), a difference smaller than 2.3 standard errors cannot be told from 0 at the 5 % level.

| Alignment | recentred SPDNet | recentred MDM | Procrustes SPDNet | Procrustes MDM | within-subject SPDNet | within-subject MDM |
|---|---|---|---|---|---|---|
| session 1 | -4.3 ± 2.3 (1) | -5.6 ± 2.3 (1) | -4.5 ± 2.4 (1) | -6.9 ± 2.8 (2) | -6.6 ± 3.0 (1) | -3.7 ± 2.2 (1) |
| block 5 | -2.1 ± 1.1 (2) | -5.1 ± 2.5 (2) | -0.8 ± 0.8 (2) | -1.2 ± 1.8 (3) | -1.4 ± 0.6 (2) | -1.3 ± 2.1 (4) |
| block 10 | -1.3 ± 1.1 (3) | -4.1 ± 2.2 (2) | +0.2 ± 0.7 (3) | -1.8 ± 1.8 (3) | -2.1 ± 0.5 (0) | -1.2 ± 1.9 (2) |
| block 20 | -0.4 ± 0.7 (5) | -2.8 ± 2.2 (4) | -2.0 ± 0.7 (1) | -2.4 ± 1.5 (3) | -2.8 ± 1.0 (1) | -3.0 ± 1.9 (3) |
| block 40 | -0.4 ± 0.6 (4) | -3.2 ± 1.7 (2) | -1.5 ± 1.0 (2) | -2.4 ± 1.7 (3) | -2.2 ± 1.2 (1) | -3.5 ± 1.6 (3) |
| incremental, identity start | +0.4 ± 0.5 (4) | -0.5 ± 0.7 (3) | +0.1 ± 0.4 (4) | +0.1 ± 0.4 (4) | -0.4 ± 0.4 (2) | -0.6 ± 0.6 (3) |
| incremental, session 1 start, k = 10 | -0.2 ± 0.4 (3) | -1.6 ± 1.1 (3) | -0.5 ± 0.3 (2) | -0.2 ± 0.6 (4) | -0.7 ± 0.5 (1) | -0.7 ± 0.7 (4) |
| incremental, session 1 start, k = 144 | -2.0 ± 1.3 (2) | -2.5 ± 1.8 (3) | -2.6 ± 1.6 (1) | -3.9 ± 1.7 (2) | -3.8 ± 2.0 (1) | -2.5 ± 1.4 (2) |
| forgetting w = 0.05, identity start | +0.6 ± 0.6 (5) | +0.8 ± 0.8 (4) | -0.2 ± 0.4 (3) | +0.3 ± 0.6 (4) | -0.2 ± 0.6 (3) | +1.0 ± 0.7 (5) |
| forgetting w = 0.1, identity start | +0.7 ± 0.7 (6) | +1.4 ± 1.0 (5) | -0.4 ± 0.6 (3) | +1.0 ± 1.0 (5) | -0.1 ± 0.6 (4) | +1.2 ± 0.8 (5) |

Same trials (trials 41 to 144, `first_evaluated_trial` 40), SPDNet / MDM:

| Model | Complete session 2 | Session 1 | Block 40 | Incremental, identity start | Forgetting w = 0.1, identity start |
|---|---|---|---|---|---|
| cross-subject, recentred | 71.5 / 70.1 % | 66.6 / 63.7 % | 71.0 / 66.9 % | 71.5 / 69.0 % | 71.7 / 71.8 % |
| cross-subject, Procrustes | 77.5 / 77.2 % | 72.7 / 69.4 % | 76.0 / 74.8 % | 77.0 / 76.8 % | 76.3 / 78.1 % |
| within-subject, recentred | 81.1 / 75.5 % | 73.3 / 72.1 % | 78.9 / 72.0 % | 80.6 / 74.2 % | 81.3 / 77.0 % |

Accuracy by trial index (mean over 9 subjects), SPDNet / MDM. The true right-hand share is 0.59, 0.31, 0.49 and 0.51 in the four bins:

| Model | Alignment | Trials 1-10 | 11-20 | 21-40 | 41-144 |
|---|---|---|---|---|---|
| cross-subject, recentred | complete session 2 | 75.2 / 71.1 % | 75.9 / 80.0 % | 74.3 / 73.9 % | 71.5 / 70.2 % |
| cross-subject, recentred | session 1 | 71.5 / 66.7 % | 67.4 / 75.6 % | 73.5 / 71.7 % | 66.8 / 63.8 % |
| cross-subject, recentred | incremental, identity start | 80.0 / 77.8 % | 75.6 / 76.7 % | 74.6 / 74.4 % | 71.5 / 69.1 % |
| cross-subject, recentred | incremental, session 1 start, k = 10 | 74.4 / 73.3 % | 73.0 / 77.8 % | 74.1 / 75.0 % | 71.7 / 67.7 % |
| cross-subject, recentred | forgetting w = 0.1, identity start | 80.0 / 77.8 % | 75.2 / 76.7 % | 76.1 / 73.9 % | 71.8 / 71.8 % |
| cross-subject, Procrustes | complete session 2 | 74.8 / 76.7 % | 74.1 / 80.0 % | 83.0 / 83.3 % | 77.6 / 77.2 % |
| cross-subject, Procrustes | session 1 | 71.9 / 72.2 % | 70.7 / 74.4 % | 78.1 / 78.3 % | 72.9 / 69.7 % |
| cross-subject, Procrustes | incremental, identity start | 74.8 / 80.0 % | 77.4 / 76.7 % | 84.8 / 85.6 % | 77.0 / 76.9 % |
| within-subject, recentred | complete session 2 | 77.0 / 74.4 % | 85.9 / 78.9 % | 84.1 / 83.3 % | 81.2 / 75.6 % |
| within-subject, recentred | incremental, identity start | 78.1 / 78.9 % | 83.3 / 72.2 % | 84.1 / 86.7 % | 80.7 / 74.4 % |

The mean distance of the incremental mean (identity start) to the mean of the complete session falls from 2.70 (trials 1-10, the identity of trial 1 included) to 1.15, 0.84 and 0.37 in the next bins; the first-session mean is at 2.30 from it.

- The causal incremental mean does not differ detectably from the offline mean in this experiment. Cross-subject recentred: 72.8 % (SPDNet) and 71.0 % (MDM) against 72.4 % and 71.5 % offline. The paired differences over the 9 subjects are +0.39 ± 0.46 and -0.46 ± 0.65 point (t 0.83 and -0.71; per subject -1.4 to +3.7 and -3.5 to +2.8). Procrustes with the session 1 rotation: 78.0 % and 78.3 % against 77.9 % and 78.2 % (+0.10 ± 0.45 and +0.08 ± 0.44). Within-subject recentred: 81.2 % and 76.2 % against 81.6 % and 76.9 % (-0.44 ± 0.41 and -0.62 ± 0.64). No difference is distinguishable from 0. With 9 subjects the 95 % interval of each difference is wide: its lower end is between -0.7 and -2.1 points. A loss of 2 points cannot be excluded, and equivalence is not tested.
- No lower accuracy was detected on the first trials. On the trials 1-10, the accuracy of the incremental mean is not below the offline mean (each bin has 90 trials per model and seed, so a bin difference of 5 points is 4 to 5 trials). 8 of the 9 subjects have the same class sequence (see the limits).
- Exponential forgetting (w = 0.05 or 0.1) is not distinguishable from the incremental mean for the SPDNet (differences of -0.4 to +0.7 point). For the MDM it is not distinguishable from the offline mean: with w = 0.1 the MDM paired gains over the offline mean are +1.39, +1.00 and +1.16 points (recentred, Procrustes, within-subject; standard errors 1.00, 0.98 and 0.80; t 1.4, 1.0 and 1.4), with 5 of the 9 subjects above the offline mean in each case.
- On the trials 41-144, block 40 (one fixed mean) is below the incremental mean for every model, and below the forgetting mean (w = 0.1). A drift of the covariances inside the second session would explain this, but the comparison is confounded: from trial 41 on, the incremental mean uses at least as many trials as block 40, so a difference in sample size gives the same result. A sliding window of the last 40 trials separates the drift from the sample size. It is the batch 9 job (see "Sliding window of the second session" below): the window of 40 trials has a higher mean score than the block of 40 trials for all 6 pairs of a model and a classifier (the 95 % interval excludes 0 for 2 of the 6), and it is not distinguishable from the incremental mean for 5 of the 6 pairs.
- A first-session start does no better than the identity start. With k = 10 it is never above the identity start (SPDNet / MDM: recentred 72.3 / 69.8 % against 72.8 / 71.0 %, Procrustes 77.4 / 78.1 % against 78.0 / 78.3 %, within-subject 80.9 / 76.2 % against 81.2 / 76.2 %). With k = 144 it is worse: the start dominates the first 144 trials, and the scores fall toward the `session_one_mean` row (the two session means are 2.3 apart on average).
- The causal alignments also give predicted shares near 0.5 (0.48 to 0.54 for the incremental and forgetting rows, except k = 144 and the within-subject MDM). The blocks of the MDM keep a bias toward the right hand (0.56 to 0.65).
- Conclusion for the objection: in this experiment, the gain of the recentring and of the Procrustes analysis does not need future trials. The causal incremental recentring of the cross-subject models gains +6.8 (SPDNet) and +11.2 points (MDM) over no alignment, against +6.4 and +11.7 points for the offline recentring. An incremental mean with no prior, computed from the past trials only, is within 0.7 point of the offline mean on average for the 6 pairs of a model and a classifier (see the paired differences above). With the same causal alignment, the within-subject model stays better than the cross-subject Procrustes model for the SPDNet (81.2 % against 78.0 %) and lower for the MDM (76.2 % against 78.3 %). These two differences between models are not tested.

### Limits

- Each second session is balanced (72 trials per class), and the classes alternate in a random order inside each run. The running mean sees both classes after a few trials. Section 9 shows that an unsupervised mean of an unbalanced set forces balanced predictions; a long block of trials of one class would bias the causal mean in the same way. This job does not test unbalanced or blocked class orders.
- The rotation of the `rotated` model uses the labels of the first session, as in section 10. The causal rule allows this (the first session is recorded before), but an online system without a labelled calibration session has only the recentring rows.
- 13 alignments are compared on the same 9 subjects. The best row of a column is a maximum over several variants, and the differences between causal variants (about 1 point) are smaller than the spread over subjects (standard deviation 8 to 17 points) and of the order of 1 or 2 trials per subject.
- The bins of 10 trials have unbalanced classes (true share 0.59 and 0.31), so their accuracies compare alignments on the same trials, not across bins.
- The networks are trained once per task, with the alignment of the sources of section 10. They are not updated during the second session.
- Only 2 distinct class sequences exist across the 9 second sessions: 8 subjects have the same sequence and 1 subject has another one (the first 12 trials are `LRRLRLRRLRLL` for 8 subjects). The bins of the first trials therefore rest on one or two class sequences, not on 9 independent orders. The bin accuracies of the trials 1-10 and 11-20 measure these sequences as much as the alignments.
- The stretching power of the identity start is too large on the first trials. With the minimum of 2 earlier trials, the dispersion is estimated from very few distances around the mean of those trials. The median power of the `rotated` model is 0.71, 0.59, 0.57 and 0.53 on the trials 3 to 6 (counted from 1), against about 0.4 from trial 20 (0.38 to 0.45 for the medians of the later trials). The computation was not changed, because that would change the results. The rows `rotated` with `incremental_identity` and `forgetting_<w>_identity` use this power on the first trials.
- The order of the events inside a run is the file order. The covariance file has no event time, so the task cannot check it. It was checked by hand on subject 1 only.

### Sliding window of the second session (batch 9, `causal_alignment_window_*`)

Question: on the trials 41 to 144, the block of the first 40 trials of the second session is below the incremental mean. Two causes are possible: a drift of the covariances during the second session, or more trials in the incremental mean. Batch 7 does not separate them. A sliding window of W trials has the number of trials of the block (W = 40) and the recency of the incremental mean. Code: `scripts/sweeps/causal_alignment.py` (`window_statistics`, `window_alignments`), `scripts/sweeps/causal_alignment_window.py` (the task), `scripts/sweeps/causal_alignment_window_summary.py` (the merged tables), `scripts/sweeps/causal_alignment_window_figure.py` (figure 27).

Alignment `window_<W>`, W = 20, 40, 80. Before trial n of the second session (counted from 1), the mean is the Riemannian mean of the trials n - W to n - 1 (fewer at the start: trial 1 has an empty window and is not aligned, and the mean before trial 2 is C_1). For the `rotated` model, the stretching power is the one that gives a dispersion of 1 to the window trials around the window mean, and 1 with fewer than 2 trials in the window. The rotation comes from the labels of the first session, as in batch 7. The window never uses trial n, a later trial or a label of the second session. The unit tests check this with the pattern of batch 7: a change of the trials n and later changes no statistic, no aligned trial before n and no prediction before n; a window that ends with trial n (a lookahead of one step) fails the same test; a change of trial n - 1 does change the statistics of trial n; a change of a trial older than W does not.

Two properties of the windows help to read the results. The window of 40 trials before trial 41 is the block of 40 trials (same mean, same power, same aligned trial: tested). The window of 80 trials uses the same trials as the incremental mean up to trial 81. The two means still differ there by the type of mean: the window gives the Karcher mean of its trials, and the incremental mean is a geodesic recursion. They are equal for the first 3 trials, and for diagonal matrices (tested).

The task is the job `causal-alignment-window`: the same grid, models, seeds and settings as batch 7. It runs the 13 alignments of batch 7 and then the 3 windows, in this order. The windows come last in the stacked test set, so that the batch 7 rows keep their position. One row per model, alignment and trial; the columns are those of batch 7 and `window_size`.

Tables:

- `causal_alignment_window_trials.csv.gz`: the window rows only (34992 rows: 3 windows x 3 models x 27 runs x 144 trials), with the columns of `causal_alignment_trials.csv.gz` and `window_size`.
- `causal_alignment_window_runs.csv`, `causal_alignment_window_summary.csv`, `causal_alignment_window_trial_bins.csv`: same columns as the batch 7 tables (plus `window_size`) for the windows and for the rows that they are compared with: `block_40`, `incremental_identity`, `forgetting_0.05_identity`, `forgetting_0.1_identity`, `offline_session_two` and `session_one_mean`, for the three models that get a causal alignment (`recentred`, `rotated`, `within_recentred`). The scores of these rows are the scores of batch 7 (see the reproduction check).
- `causal_alignment_window_comparisons.csv`: paired comparisons on the trials 41 to 144 (`first_evaluated_trial` 40, 104 trials per run). For each model, classifier and pair (`alignment` minus `reference`): the mean balanced accuracy of both rows, the difference (mean over the 9 subjects of the seed means), its standard error (standard deviation with `ddof=1` divided by 3), the t statistic, the 95 % interval (`lower_95`, `upper_95`, Student quantile 2.306 with 8 degrees of freedom) and the number of subjects with a positive and a negative difference. The pairs are each window against `block_40`, `incremental_identity` and `offline_session_two`, `window_20` and `window_80` against `window_40`, and `block_40` against `incremental_identity`.
- `causal_alignment_window_reproduction.csv`: for each model and alignment of batch 7 (41 pairs), the rows of batch 7 (3888 rows each, 27 runs) compared with the rows of the same keys in the new job: missing rows, number of differing labels and predictions, largest differences of `stretch_power` and `mean_distance_to_session_mean`.

Reproduction. All 159408 rows of batch 7 are in the new job, with the same labels (0 differences), the same SPDNet and MDM predictions (0 differences) and the same `stretch_power` and `mean_distance_to_session_mean` (largest difference 0.0). The incremental, block and forgetting rows of the new job are therefore equal to those of batch 7. The batch 7 tables computed again with the changed merge code are byte-identical to the committed tables.

Balanced accuracy on the trials 41 to 144 (104 trials per run), mean over the 9 subjects of the seed means, SPDNet / MDM. The windows and the incremental mean use only past trials without labels.

| Model | Block 40 | Window 20 | Window 40 | Window 80 | Incremental, identity start | Complete session 2 (not causal) |
|---|---|---|---|---|---|---|
| cross-subject, recentred | 71.0 / 66.9 % | 71.6 / 71.3 % | 72.0 / 70.4 % | 71.5 / 69.3 % | 71.5 / 69.0 % | 71.5 / 70.1 % |
| cross-subject, Procrustes | 76.0 / 74.8 % | 76.8 / 77.6 % | 77.3 / 77.9 % | 77.3 / 77.3 % | 77.0 / 76.8 % | 77.5 / 77.2 % |
| within-subject, recentred | 78.9 / 72.0 % | 80.7 / 77.0 % | 81.3 / 77.1 % | 80.9 / 76.3 % | 80.6 / 74.2 % | 81.1 / 75.5 % |

Paired difference in points of balanced accuracy on the same trials: mean over the 9 subjects ± standard error, in square brackets the 95 % interval, in round brackets the number of subjects with a positive difference. With 8 degrees of freedom, the interval is the mean ± 2.306 standard errors.

Window minus the fixed block of the first 40 trials (same number of trials for W = 40, only the recency differs):

| Pair | recentred SPDNet | recentred MDM | Procrustes SPDNet | Procrustes MDM | within-subject SPDNet | within-subject MDM |
|---|---|---|---|---|---|---|
| window 20 - block 40 | +0.6 ± 0.9 [-1.4; +2.6] (6) | +4.3 ± 1.9 [-0.1; +8.8] (7) | +0.8 ± 1.0 [-1.4; +3.0] (5) | +2.7 ± 1.9 [-1.6; +7.1] (6) | +1.8 ± 1.2 [-0.9; +4.6] (5) | +5.0 ± 1.5 [+1.6; +8.4] (9) |
| window 40 - block 40 | +1.0 ± 0.7 [-0.5; +2.5] (6) | +3.5 ± 1.6 [-0.3; +7.2] (6) | +1.3 ± 1.1 [-1.3; +3.9] (5) | +3.1 ± 1.3 [+0.1; +6.2] (7) | +2.4 ± 1.2 [-0.3; +5.0] (7) | +5.0 ± 1.9 [+0.6; +9.5] (7) |
| window 80 - block 40 | +0.5 ± 0.5 [-0.7; +1.7] (5) | +2.3 ± 1.4 [-1.0; +5.7] (5) | +1.2 ± 1.1 [-1.3; +3.8] (5) | +2.5 ± 1.2 [-0.4; +5.3] (6) | +2.1 ± 1.0 [-0.4; +4.5] (8) | +4.2 ± 1.7 [+0.4; +8.1] (7) |

Window or block minus the incremental mean (more trials, less recent):

| Pair | recentred SPDNet | recentred MDM | Procrustes SPDNet | Procrustes MDM | within-subject SPDNet | within-subject MDM |
|---|---|---|---|---|---|---|
| window 20 - incremental | +0.1 ± 0.6 [-1.3; +1.5] (6) | +2.2 ± 1.1 [-0.4; +4.8] (6) | -0.1 ± 0.6 [-1.4; +1.1] (6) | +0.7 ± 1.3 [-2.4; +3.8] (5) | +0.1 ± 0.5 [-0.9; +1.2] (4) | +2.8 ± 0.7 [+1.2; +4.5] (9) |
| window 40 - incremental | +0.5 ± 0.5 [-0.6; +1.6] (6) | +1.3 ± 0.6 [-0.0; +2.7] (6) | +0.3 ± 0.5 [-0.9; +1.5] (3) | +1.1 ± 0.7 [-0.5; +2.8] (6) | +0.6 ± 0.4 [-0.2; +1.5] (5) | +2.9 ± 0.8 [+1.1; +4.7] (9) |
| window 80 - incremental | +0.0 ± 0.1 [-0.3; +0.4] (5) | +0.2 ± 0.7 [-1.3; +1.8] (3) | +0.3 ± 0.2 [-0.2; +0.8] (5) | +0.4 ± 0.5 [-0.7; +1.6] (3) | +0.3 ± 0.2 [-0.1; +0.8] (5) | +2.1 ± 0.7 [+0.5; +3.7] (7) |
| block 40 - incremental (batch 7) | -0.5 ± 0.6 [-1.8; +0.9] (6) | -2.1 ± 1.3 [-5.1; +0.9] (3) | -0.9 ± 0.9 [-3.1; +1.2] (4) | -2.0 ± 1.1 [-4.5; +0.4] (3) | -1.7 ± 1.0 [-3.9; +0.5] (1) | -2.1 ± 1.3 [-5.1; +0.8] (2) |

Other pairs of the comparison table (balanced accuracy, points): window 20 minus window 40 is between -0.5 and +0.9 for the 6 pairs, and window 80 minus window 40 is between -1.1 and 0.0; no interval excludes 0. The window of 40 trials minus the complete second session (not causal) is at most 0.7 point in absolute value for 5 pairs and +1.5 [+0.3; +2.8] for the within-subject MDM.

Reading:

- The window of 40 trials has a higher mean score than the block of 40 trials for all 6 pairs of a model and a classifier: +1.0 to +2.4 points for the SPDNet and +3.1 to +5.0 for the MDM. The 95 % interval excludes 0 for 2 of the 6 pairs (MDM, Procrustes and within-subject). The SPDNet differences are 1.1 to 2.0 standard errors from 0. Over the 18 pairs of a window against the block, all 18 differences are positive and 4 intervals exclude 0 (all MDM). The 18 pairs are not independent (same subjects, same trials) and the intervals are not corrected for the number of comparisons. With a Holm correction, no difference excludes 0 (smallest corrected p-value: 0.17 over the 18 pairs, 0.19 over the 6 pairs with W = 40). The block and the window use the same Karcher mean, so the window 40 against block 40 comparison does not depend on the type of mean.
- The window of 40 trials has a higher mean score than the incremental mean for all 6 pairs (+0.3 to +2.9 points). The interval excludes 0 only for the within-subject MDM (+2.9 [+1.1; +4.7], 9 subjects out of 9). For the recentred MDM the lower end is -0.02.
- The trend with W is clear only for the cross-subject recentred MDM (difference with the incremental mean: +2.2, +1.3, +0.2 for W = 20, 40, 80; with the block: +4.3, +3.5, +2.3). It is not monotone for the other five pairs. Window 80 uses the same trials as the incremental mean up to trial 81 and drops the oldest trials after it. Its differences with the incremental mean are 0.0 to +0.4 point, except for the within-subject MDM (+2.1).
- The distance of the mean used to the mean of the complete second session (a diagnostic that uses the later trials, never used to align) on the trials 41 to 144 (the means do not depend on the model): block 0.71, window 20 0.79, window 40 0.59, window 80 0.44, incremental mean 0.37. The window of 20 trials is farther from the session mean than the block and has a higher score. The distance to the session mean therefore does not predict the score.
- Same trials, same number of trials, and a higher score for the recent window: this is the result that a drift of the covariances during the second session would give. It is also what a recent window would give for another reason (see the limits). The evidence is weak for the SPDNet (all 9 intervals against the block include 0) and moderate for the MDM. The data do not show that the sample size has no effect: the window of 80 trials and the incremental mean (more trials) are not better than the window of 40 trials.

Limits of the batch 9 comparison:

- 9 subjects, 8 degrees of freedom. A difference smaller than 2.3 standard errors cannot be told from 0 at the 5 % level, and 14 of the 18 windows-against-block intervals include 0. A difference of 1 to 2 points is of the order of 1 or 2 trials per subject.
- The block of 40 trials is the first 40 trials of the second session (the whole first run of 24 trials and 16 trials of the second run). A window of 40 trials is the 40 previous trials. The window result mixes the recency and any property of the first run (for example a warm-up of the subject). Only a block taken at another place of the session would separate the two. Batch 10 runs this block (see below).
- The window is one fixed number of trials. It is not tuned, but 3 sizes are compared on 9 subjects and 3 models, and the best size depends on the model and the classifier.
- Each second session is balanced and its classes alternate in short random series (see the limits of batch 7). A window of 20 trials holds about 10 trials of each class; a longer series of one class would bias the window mean, as in section 9. This job does not test unbalanced or blocked class orders.
- The window mean is the Karcher mean of the window, computed with the default settings of `pyriemann.geometry.mean.mean_riemann`. The incremental mean is the geodesic recursion of batch 7, not the Karcher mean of the past trials, so the two differ by the recency and by the type of mean. For diagonal matrices they are equal (tested).
- The networks are trained once per task and are not updated during the second session, as in batch 7. The stretching power of the windows is too large on the first trials, as for the identity start (see the limits above); the windows use the same minimum of 2 trials.

### Late fixed block (batch 10, `causal_alignment_late_block_*`)

Question: on the trials 41 to 144, the window of 40 trials has a higher mean score than the fixed block of the first 40 trials of the second session (batch 9). The block holds the whole first run (24 trials) and 16 trials of the second run. A start-of-session effect (a warm-up of the subject) and a drift of the covariances during the session both give this result. A fixed block of the same size taken later in the session separates them. Code: `scripts/sweeps/causal_alignment.py` (`Alignment.block_start`, `late_block_alignments`), `scripts/sweeps/causal_alignment_late_block.py` (the task), `scripts/sweeps/causal_alignment_late_block_summary.py` (the merged tables), `scripts/sweeps/causal_alignment_late_block_figure.py` (figure 28).

Alignment `block_40_from_40`. The mean is the Riemannian mean (the Karcher mean of the block and of the windows) of the trials 41 to 80 of the second session (counted from 1), applied to every trial. The stretching power of the `rotated` model is the one that gives a dispersion of 1 to the 40 trials of the block around their mean. The rotation comes from the labels of the first session, as in batch 7. The trials 1 to 80 are calibration trials: they are not evaluated (`evaluated` is false), so the block is scored from trial 81. The block uses no label of the second session. It uses no trial from trial 81, so no trial that it aligns and scores. The field `block_start` (first trial of a block, index 0-based, 40 here; 0 for every other alignment) is new in the task rows. A block of N trials from S is complete from the trial S + N.

Reading fixed before the computation. If a warm-up is the cause, `block_40_from_40` is close to `window_40` and `block_40` is lower. If a drift is the cause, `block_40_from_40` is below `window_40`, and fixed blocks get worse with the distance from their trials.

Unit tests (`tests/test_causal_alignment_late_block.py`, synthetic sessions of 144 trials): the mean of every trial is the Riemannian mean of the trials 41 to 80, and the late block is the block of 40 trials of the session that starts at trial 41; a change of the trials 81 and later (from index 80, 81, 100 or 143) changes no mean, no power and no aligned trial before the changed trial; a change of a trial of the block moves the mean, a change just before or just after it does not; a block of the trials 42 to 81 fails the same test; the trials 1 to 80 are not evaluated, and a change of their predictions changes no score; the rows of batch 7 and of the windows computed by the job are equal to the rows of the earlier jobs; labels of the second session do not change the rows.

The task is the job `causal-alignment-late-block`: the same grid, models, seeds and settings as batch 7 and batch 9. It runs the 13 alignments of batch 7, the 3 windows of batch 9 and then the late block, in this order. The late block comes last in the stacked test set, so that the earlier rows keep their position. One row per model, alignment and trial; the columns are those of batch 9 and `block_start`.

Tables:

- `causal_alignment_late_block_trials.csv.gz`: the late block rows only (11664 rows: 3 models x 27 runs x 144 trials), with the columns of `causal_alignment_window_trials.csv.gz` and `block_start`.
- `causal_alignment_late_block_runs.csv`, `causal_alignment_late_block_summary.csv`: same columns as the batch 9 tables (plus `block_start`) for the late block and for the rows that it is compared with: `block_40`, the three windows, `incremental_identity`, `offline_session_two` and `session_one_mean`, for the three models that get a causal alignment. The scores are computed for `first_evaluated_trial` 0, 5, 10, 20, 40 and 80. The extra start 80 is a parameter of the batch 10 merge (`EVALUATION_STARTS` of `causal_alignment_late_block_summary.py`): the default list of batch 7 is unchanged, so the batch 7 and batch 9 tables do not change. The late block has scores only for start 80 (64 trials per run).
- `causal_alignment_late_block_comparisons.csv`: paired comparisons on the trials 81 to 144 (`first_evaluated_trial` 80). For each model, classifier and pair (`alignment` minus `reference`): the mean balanced accuracy of both rows, the difference (mean over the 9 subjects of the seed means), its standard error, the t statistic, the 95 % interval (`lower_95`, `upper_95`, Student quantile 2.306 with 8 degrees of freedom), the number of subjects with a positive and a negative difference, the two-sided p-value of the paired t test (`p_value`) and the p-value with a Holm correction (`p_value_holm`). The Holm correction is applied inside each `holm_family`: `primary` (18 rows: `block_40_from_40` against `window_40`, `block_40` against `window_40`, `block_40_from_40` against `block_40`; 6 pairs of a model and a classifier) and `incremental` (18 rows: the two blocks and `window_40` against `incremental_identity`). The three pairs of the first family were chosen before the computation.
- `causal_alignment_late_block_halves.csv`: for each model, alignment and half of the trials 81 to 144 (trials 81-112 and 113-144, 32 trials per run), the mean over the 9 subjects of the balanced accuracy and of the accuracy, and the standard deviation over the subjects.
- `causal_alignment_late_block_drift.csv`: change of the score from the first half to the second half. `half_change` is the score on the trials 113-144 minus the score on the trials 81-112, for `block_40`, `block_40_from_40`, `window_40` and `incremental_identity`. `gap_change` is the same change for the difference between a fixed block and `window_40` (`reference`). The window is the control: a change of the difficulty of the trials moves the block and the window together and leaves the difference unchanged. A fixed block that gets worse with the distance has a negative `gap_change`. Same statistics as the comparison table (`first_half_value` and `second_half_value` are the means of the two halves), with one Holm family for each statistic (`half_change` 24 rows, `gap_change` 12 rows).
- `causal_alignment_late_block_reproduction.csv`: for each model and alignment of batch 7 (41 pairs) and each window of batch 9 (3 windows x 3 models), the rows of the earlier job (`reference_batch` 7 or 9; 3888 rows each, 27 runs) compared with the rows of the same keys in the new job: missing rows, number of differing labels and predictions, largest differences of `stretch_power` and `mean_distance_to_session_mean`.

Reproduction. All 194400 rows of the earlier jobs are in the new job (159408 of batch 7 and 34992 of the windows of batch 9), with the same labels (0 differences), the same SPDNet and MDM predictions (0 differences) and the same `stretch_power` and `mean_distance_to_session_mean` (largest difference 0.0).

Balanced accuracy on the trials 81 to 144 (64 trials per run), mean over the 9 subjects of the seed means, SPDNet / MDM. Block 1-40 is `block_40` (the trials 1 to 40, batch 7), block 41-80 is `block_40_from_40`.

| Model | Block 1-40 | Block 41-80 | Window 40 | Incremental, identity start |
|---|---|---|---|---|
| cross-subject, recentred | 69.2 / 65.5 % | 70.1 / 67.1 % | 70.8 / 69.1 % | 69.9 / 67.5 % |
| cross-subject, Procrustes | 74.5 / 73.5 % | 76.4 / 77.4 % | 76.7 / 77.6 % | 76.3 / 76.5 % |
| within-subject, recentred | 79.1 / 69.8 % | 81.1 / 74.6 % | 82.5 / 76.7 % | 81.2 / 73.2 % |

Paired difference in points of balanced accuracy on the same trials: mean over the 9 subjects ± standard error, in square brackets the 95 % interval, in round brackets the number of subjects with a positive difference. The p-values are in the table `causal_alignment_late_block_comparisons.csv`.

| Pair | recentred SPDNet | recentred MDM | Procrustes SPDNet | Procrustes MDM | within-subject SPDNet | within-subject MDM |
|---|---|---|---|---|---|---|
| block 41-80 - window 40 | -0.7 ± 1.0 [-2.9; +1.5] (3) | -2.0 ± 1.4 [-5.1; +1.2] (2) | -0.3 ± 0.9 [-2.3; +1.7] (3) | -0.2 ± 0.7 [-1.8; +1.4] (4) | -1.4 ± 0.6 [-2.9; +0.04] (2) | -2.1 ± 1.1 [-4.7; +0.4] (1) |
| block 1-40 - window 40 | -1.6 ± 1.1 [-4.2; +1.0] (3) | -3.6 ± 2.1 [-8.3; +1.2] (2) | -2.2 ± 1.8 [-6.2; +1.9] (3) | -4.1 ± 1.8 [-8.3; +0.2] (2) | -3.4 ± 1.6 [-7.2; +0.4] (2) | -6.9 ± 2.6 [-12.8; -0.9] (1) |
| block 41-80 - block 1-40 | +0.9 ± 0.8 [-0.9; +2.7] (4) | +1.6 ± 2.2 [-3.5; +6.7] (6) | +1.9 ± 1.2 [-1.0; +4.7] (5) | +3.8 ± 1.6 [+0.3; +7.4] (6) | +2.0 ± 1.3 [-1.1; +5.0] (6) | +4.7 ± 1.6 [+1.0; +8.4] (6) |
| block 41-80 - incremental | +0.2 ± 0.5 [-0.9; +1.3] (5) | -0.4 ± 1.2 [-3.1; +2.4] (3) | +0.1 ± 0.3 [-0.5; +0.6] (3) | +0.9 ± 0.8 [-1.1; +2.8] (4) | -0.1 ± 0.3 [-0.9; +0.6] (2) | +1.4 ± 0.6 [-0.01; +2.8] (4) |
| block 1-40 - incremental | -0.7 ± 0.8 [-2.6; +1.3] (5) | -2.0 ± 1.6 [-5.6; +1.7] (2) | -1.8 ± 1.4 [-5.0; +1.4] (2) | -3.0 ± 1.7 [-6.9; +0.9] (1) | -2.1 ± 1.4 [-5.4; +1.2] (4) | -3.3 ± 1.2 [-6.0; -0.6] (0) |
| window 40 - incremental | +0.9 ± 0.8 [-0.9; +2.8] (6) | +1.6 ± 1.0 [-0.6; +3.9] (4) | +0.4 ± 0.9 [-1.7; +2.4] (4) | +1.1 ± 0.9 [-1.1; +3.2] (6) | +1.3 ± 0.5 [+0.1; +2.5] (7) | +3.5 ± 1.6 [-0.06; +7.1] (7) |

Change of the balanced accuracy from the trials 81-112 to the trials 113-144 (32 trials each, points, SPDNet / MDM), and change of the difference with the window of 40 trials. Mean over the 9 subjects; the intervals are in `causal_alignment_late_block_drift.csv`.

| Model | block 1-40 | block 41-80 | window 40 | incremental | block 1-40 - window | block 41-80 - window |
|---|---|---|---|---|---|---|
| cross-subject, recentred | -3.1 / -2.0 | -5.7 / -3.3 | -6.2 / -3.0 | -4.9 / -3.9 | +3.1 / +1.0 | +0.5 / -0.3 |
| cross-subject, Procrustes | -6.0 / -5.7 | -5.1 / -6.1 | -5.5 / -4.8 | -5.6 / -4.9 | -0.5 / -0.9 | +0.4 / -1.3 |
| within-subject, recentred | -2.3 / -4.4 | -0.8 / -8.3 | -1.2 / -5.1 | -1.2 / -4.9 | -1.1 / +0.7 | +0.4 / -3.3 |

Reading:

- The block 41-80 is between the block 1-40 and the window of 40 trials for all 6 pairs of a model and a classifier. It is above the block 1-40 (+0.9 to +4.7 points; the 95 % interval excludes 0 for 2 pairs, both MDM) and below the window (-0.2 to -2.1 points; no interval excludes 0, and the lower ends are -5.1 to -1.8). The block 1-40 is below the window for the 6 pairs (-1.6 to -6.9; the interval excludes 0 for the within-subject MDM).
- The block 41-80 recovers 0.45 to 0.95 of the difference between the block 1-40 and the window (cross-subject recentred 0.55 SPDNet and 0.45 MDM; Procrustes 0.86 and 0.95; within-subject 0.58 and 0.69). A warm-up alone would give 1.0. A loss of accuracy proportional to the mean age of the trials of the mean (the time between these trials and the evaluated trial), with the same slope for the blocks and the window and no warm-up, would give about 0.56. For the evaluated trials 81 to 144 (mean trial 112.5) the mean age is 92 trials for the block 1-40 (centre of the trials at 20.5), 52 for the block 41-80 (centre 60.5) and 20.5 for the window of 40 trials, so the difference with the window of the block 41-80 is (52 - 20.5) / (92 - 20.5) = 0.44 of the one of the block 1-40. This is an arithmetic illustration, not a fitted model. The share is a ratio of two noisy means and has no interval: its denominator (block 1-40 minus window) excludes 0 for only 1 pair of 6, and a bootstrap over the subjects gives intervals that contain both 0.56 and 1.0. So the share does not choose between the two causes.
- The block 41-80 is above the block 1-40 because it is later in the session, and also because it is nearer to the evaluated trials. Both a warm-up and a drift predict a positive difference. The comparison with the window, which is always recent, is the one that could separate the two; here it does not. It also assumes that the window has no other advantage over a fixed block (for example its stretching power or effects at the run level).
- Change of the difference with the window between the two halves: for the block 1-40, 3 pairs are positive (+0.7 to +3.1) and 3 are negative; for the block 41-80, 3 are positive (+0.4 to +0.5) and 3 are negative. One interval of 12 excludes 0: the within-subject MDM of the block 41-80 (-3.3 [-6.1; -0.5]). A drift that grows with the distance gives negative changes for both blocks. Each block has 3 pairs of 6 with the other sign. The intervals are wide (half-width 1.6 to 6.5 points) and do not exclude a loss of 1 to 3 points.
- The trials 113-144 are harder than the trials 81-112 for all alignments: the 24 changes (4 alignments, 6 pairs) are negative (-0.8 to -8.3 points), also for the window and the incremental mean. 3 of the 24 intervals exclude 0. This common drop does not come from an old fixed block.
- Holm correction: the smallest corrected p-value is 0.32 over the 18 primary comparisons (raw 0.018: within-subject MDM, block 41-80 against block 1-40), 0.41 over the 18 comparisons with the incremental mean, 0.39 over the 24 changes of the score and 0.32 over the 12 changes of the difference with the window. No comparison stays significant after the correction. 3 of the 18 primary intervals exclude 0 without the correction.
- The distance of the mean used to the mean of the complete second session (a diagnostic that uses the later trials, never used to align) on the trials 81 to 144: block 1-40 0.71, block 41-80 0.55, window 40 0.58, incremental mean 0.23. The block 41-80 is closer than the window to the session mean and has a slightly lower score: the distance does not predict the score, as in batch 9.

Limits of the batch 10 comparison:

- 9 subjects, 8 degrees of freedom, 64 evaluated trials per subject (32 per half). Differences of 1 to 2 points are of the order of 1 trial per subject. No comparison stays significant after a Holm correction. The result neither shows a warm-up nor a drift as the main cause: the block 41-80 is compatible with both (see the reading above).
- One late block was taken (the trials 41 to 80), at one place of the session, with one size. A block taken at another place or with another size could give another result. The block 41-80 is scored on the trials 81 to 144 only. The batch 9 comparison on the trials 41 to 144 is not repeated for it.
- The three primary comparisons were chosen before the computation. The other comparisons (with the incremental mean, the halves, the changes of the difference) are descriptive. The 6 pairs of a model and a classifier are not independent (same subjects, same trials), and the Holm correction is applied to the rows as if they were separate tests.
- The change between the two halves mixes the age of the block with other effects (fatigue, the network trained on other sessions, the class mix of the half). The window and the incremental mean lose 1 to 6 points between the halves.
- The class order, the Karcher mean of the block, the stretching power on few trials and the networks trained once per task are the same as in batches 7 and 9 (see their limits). For the MDM, the 3 network seeds give the same predictions.

## 20. Optimised rank-two direction (`mdm_rank_two_optimisation_*`, `spdnet_rank_two_optimisation_*`)

Question: does an optimised rank-two counterfactual flip the model clearly closer than the optimised rank-one counterfactual? Same MDM, splits, trials (3830) and budget as sections 1 and 8, and same networks, splits, trials (6032) and budget as sections 6 and 7. The reference rank-one distance of a trial is the optimised axis of section 8 (MDM, kappa 0, `optimised_distance`) and of section 7 (SPDNet, start `gradient`). Code: `utilities/rank_two_optimization.py` (MDM), `utilities/spdnet_rank_two_optimization.py` (SPDNet), `scripts/sweeps/rank_two_optimisation_rows.py` (the computation of one trial and the list of columns), `scripts/sweeps/mdm_rank_two_optimisation.py`, `scripts/sweeps/spdnet_rank_two_optimisation.py`, `scripts/sweeps/rank_two_optimisation_summary.py` (the merged tables).

Parametrisation. In the whitened coordinates of the trial C, a rank-two direction of norm 1 is S(U, theta) = U diag(cos theta, sin theta) Uᵀ, with U a 22 x 2 matrix with orthonormal columns (a point of the Stiefel manifold St(22, 2)) and theta an angle that sets the ratio and the signs of the two eigenvalues. The ray is C(r) = C^1/2 exp(r S) C^1/2 = C + V diag(e^{r cos theta} - 1, e^{r sin theta} - 1) Vᵀ, with the patterns V = C^1/2 U, so r is the AIRM distance to C and the change has rank at most two. The flip distance r*(U, theta) is the first r of the ray where the margin is above 0, with the search of the rank-one optimisation (grid of 65 points on the budget, then a bisection or a batched refinement to 1e-9). Start: U = [u_1, u_2], the two strongest axes of the margin gradient G, and theta = atan2(lambda_2, lambda_1). This start is the `rank_two` direction of section 6 and the k = 2 truncation of section 17.

Derivatives. For the MDM, the margin along the ray has a closed form: with K = M^-1/2 C^1/2 for a class centre M, P = K Kᵀ, Q = K U and E = diag(e^{r cos theta} - 1, e^{r sin theta} - 1), d(C(r), M) = ||log(P + Q E Qᵀ)||. Its derivatives with respect to U, theta and r are exact (formulas in the docstring of `utilities/rank_two_optimization.py`). For the SPDNet, PyTorch automatic differentiation gives them through the frozen float64 network. The implicit function theorem gives the gradient of r*: dr*/d(U, theta) = -(dm/d(U, theta)) / (dm/dr), valid when dm/dr > 0 at the flip point.

Descent. The point (U, theta) moves on St(22, 2) x R with the product metric. The Riemannian gradient in U is the projection Z - U sym(Uᵀ Z) of the Euclidean gradient Z. A step retracts U with the polar retraction (U + xi)(I + xiᵀ xi)^-1/2, computed with a singular value decomposition. The rules are those of the rank-one descent (`descend_on_sphere`): Armijo line search with the constant 1e-4, at most 10 halvings of the step, at most 100 accepted steps, first step 0.1, largest step 0.5, and a step is accepted only if r* decreases. The optimised distance is therefore never larger than the start. The descent starts only if the start direction flips the model inside the budget (`initial_failure` otherwise).

Symmetries and the degenerate case. S does not change when a column of U changes sign, or when the two columns are swapped and theta becomes pi/2 - theta. When cos theta = sin theta (equal eigenvalues with equal signs), S = U Uᵀ / sqrt(2) and S does not change when U turns inside its plane: only the plane is defined. The descent needs no special case. The margin does not change along these turns, so the Riemannian gradient has no part along them (unit test), and the polar retraction does not depend on the basis of the plane (R(U Q, xi Q) = R(U, xi) Q, unit test). The reports compare the start and the optimised planes with their principal angles and give the eigenvalues in canonical order (larger magnitude first), so they do not depend on the basis either. With opposite signs (theta near 3 pi / 4), a turn inside the plane changes S, and U is defined up to the signs and the order of its columns.

Checks. The unit tests (`tests/test_rank_two_optimization.py`, `tests/test_spdnet_rank_two_optimization.py`) compare the closed-form margin with the model, the derivatives and the gradient of r* with central finite differences, the search with the ray search of notebook 07, and they check the projection and the retraction. In the jobs, the first 2 trials of each task compare the derivatives of the margin at the start and its flip distance with central finite differences (step 1e-6), for r, theta and U along a random unit tangent direction (`derivative_check_*`, relative and absolute differences). Every optimised counterfactual is rebuilt with a matrix exponential (`rank_two_counterfactual`, not the closed form of the search), then `verify_counterfactual` checks the SPD matrix, the rank of the change (2), the AIRM distance (within the budget and equal to the reported distance to 1e-6) and the prediction. For the MDM, the prediction and the margin come from the pyRiemann MDM, the model of the search. For the SPDNet, they come from the frozen float64 network, and the original float32 network gives a second prediction and margin.

- `<model>_rank_two_optimisation_trials.csv.gz`: one row per trial. Fixed directions of the gradient, with the search of sections 1 and 6 (tolerance 1e-6): `gradient_*` (rank 22), `first_axis_*` (rank one), `rank_two_*` (the start), each with `_success` and `_distance`. Optimised direction: `optimised_initial_distance`, `optimised_distance` (`inf` on failure), `optimised_iterations`, `optimised_stop_reason`, `optimised_gradient_norm`; `initial_angle`, `optimised_angle`, `angle_change` (radians); `initial_large_eigenvalue`, `initial_small_eigenvalue`, `optimised_large_eigenvalue`, `optimised_small_eigenvalue`, `optimised_opposite_signs`; `principal_angle_small`, `principal_angle_large` (degrees, between the start plane and the optimised plane); `optimised_first_axis`, `optimised_second_axis` (22 numbers each). Checks: `check_*` (and `check_float32_*` for the SPDNet), `derivative_check_*`. The merge adds `rank_one_optimised_distance` and `rank_one_gradient_inner_distance` from the jobs of sections 7 and 8. The docstring of `scripts/sweeps/rank_two_optimisation_rows.py` gives the details.
- `<model>_rank_two_optimisation_summary.csv`: one row per scope (all trials, then each subject). The ratios count a failure as an infinite distance: a ratio is `inf` when the numerator fails and 0 when only the denominator fails.
- `<model>_rank_two_optimisation_agreement.csv`: comparison of the fixed directions and of the budget with the earlier jobs.

Agreement with the earlier jobs. MDM: `gradient` and `first_axis` are equal to the `gradient` and `gradient_rank1` directions of job 1, and `rank_two` to `gradient_k02` of `mdm-minimal-rank` (kappa 0), on all 3830 trials (difference 0). The budgets are equal. The gradient axis agrees with job 8 to 9.7e-7 (the search of job 8 uses the tolerance 1e-9). SPDNet: `gradient`, `first_axis`, `rank_two` and the budget are equal to job 6 on all 6032 trials (difference 0), and the gradient axis agrees with job 7 to 9.8e-7.

### Results

| | MDM (3830 trials) | SPDNet (6032 trials) |
|---|---|---|
| Flips inside the budget: optimised rank two / optimised rank one / full gradient | 99.48 / 97.68 / 99.97 % | 100 / 100 / 100 % |
| Optimised rank two / optimised rank one, median (q1-q3) | 0.787 (0.747-0.831) | 0.744 (0.726-0.763) |
| The same, trials where both flip: 5 %-95 %, smallest, largest | 0.692-0.861, 0.538, 0.893 (3741 trials) | 0.711-0.791, 0.707, 0.822 |
| Rank two of the gradient (start) / optimised rank one, median | 0.804 | 0.745 |
| Full gradient / optimised rank one, median | 0.606 | 0.516 |
| Gradient axis / optimised rank one, median | 1.011 | 1.0004 |
| Optimised rank two / rank two of the gradient, median (q1-q3), smallest | 0.990 (0.969-0.998), 0.729 | 0.99984 (0.99948-0.99996), 0.991 |
| Gain over the start above 1 % / above 5 % | 50.6 / 14.5 % of the trials | 0 / 0 % |
| Optimised rank two / full gradient, median (q1-q3) | 1.281 (1.209-1.427) | 1.444 (1.381-1.515) |
| Optimised rank two closer than the full gradient | 25 trials (0.65 %) | 0 |
| Principal angles between the start and the optimised plane, median (q3), largest | 4.8 / 8.1 degrees (8.4 / 13.6), 39.4 / 87.8 | 0.50 / 0.73 degrees (0.85 / 1.29), 4.0 / 5.6 |
| Change of theta, median, largest | 1.08 degrees, 17.5 | 0.003 degrees, 0.16 |
| Eigenvalue ratio `\|small\| / \|large\|`, median, start / optimised | 0.784 / 0.780 | 0.897 / 0.897 |
| Opposite signs, start / optimised | 53.2 / 53.4 % | 98.5 / 98.5 % |
| Accepted steps, median | 37 | 29 |
| Stop: `no_decrease` / `max_iterations` / `stationary` / `initial_failure` | 70.0 / 25.9 / 3.6 / 0.5 % | 45.4 / 30.8 / 23.8 / 0 % |
| Optimised counterfactuals checked / passed | 3810 / 3810 | 6032 / 6029 |
| Float32 network predicts the target | | 3065 of 6032 |

Per subject:

| Subject | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| MDM: optimised rank two / optimised rank one, median | 0.832 | 0.732 | 0.723 | 0.769 | 0.749 | 0.826 | 0.858 | 0.781 | 0.828 |
| MDM: optimised / start, median | 0.989 | 0.994 | 0.986 | 0.996 | 0.996 | 0.994 | 0.995 | 0.975 | 0.953 |
| MDM: gain over the start above 5 % | 11.2 % | 13.5 % | 14.4 % | 3.1 % | 3.2 % | 3.4 % | 2.2 % | 22.3 % | 48.0 % |
| MDM: opposite signs at the start | 57.2 % | 82.8 % | 99.8 % | 0 % | 6.1 % | 52.8 % | 57.1 % | 96.9 % | 0 % |
| SPDNet: optimised rank two / optimised rank one, median | 0.728 | 0.755 | 0.776 | 0.729 | 0.726 | 0.733 | 0.746 | 0.755 | 0.739 |

- **The optimised rank two flips clearly closer than the optimised rank one.** The ratio is 0.787 in median for the MDM and 0.744 for the SPDNet, and it is below 1 on every trial where both flip (largest 0.893 and 0.822). For the MDM, the rank two also flips 69 trials that the rank one does not flip inside the budget (ratio 0). It never fails where the rank one flips. 20 trials fail with both (15 of subject 9, 5 of subject 2): there the start does not flip, and the descent does not start.
- **The gain comes from the second axis, not from the optimisation.** The rank two of the gradient (the start) is already at 0.804 (MDM) and 0.745 (SPDNet) of the optimised rank one. The optimisation moves the SPDNet direction by less than 6 degrees and gains 0.02 % in median: the gradient plane is almost a local optimum, as the gradient axis in section 7. For the MDM it gains 1 % in median, more than 5 % on 14.5 % of the trials, and up to 27 % (ratio 0.729). Most of this gain is on subjects 9 and 8 (48 % and 22 % of their trials gain more than 5 %), where the plane also moves most (140 of the 205 trials with a large principal angle above 30 degrees are of subject 9).
- **The first-order estimate explains the ratio.** If the margin is linear along each ray, the flip distance is |margin| / slope, and the slope of S is (lambda_large^2 + lambda_small^2)^1/2 for the two eigenvalues of S in the gradient. With rho = |lambda_small| / |lambda_large|, rank two / rank one is about 1 / sqrt(1 + rho^2), between 1 / sqrt(2) = 0.707 (equal eigenvalues) and 1. The measured ratio divided by this estimate (rho of the optimised direction) is 1.0001 in median for the MDM and 1.00007 for the SPDNet. The correlation of rho with the ratio is -0.89 (MDM) and -0.9999 (SPDNet). The estimate is exact for a rank-one reference equal to the gradient axis. Here the reference is the optimised axis, and the optimisation gains about 1 % for rank one and for rank two, so part of the agreement is a cancellation. For the SPDNet the gradient axis is already almost the optimised axis, so the agreement is almost by construction. Rank one is the case theta = 0 of the rank-two parametrisation, so rank two cannot be farther: the measured quantity is how much closer it is. The derivative check of the jobs runs at the start point, where dm/dtheta is almost 0 for the SPDNet (median 1.4e-4): it tests only a small absolute error for theta. The unit tests check theta at random points. The smallest SPDNet ratio is 0.7071, the first-order limit. The MDM ratio is below 0.707 on 306 trials (8 %, smallest 0.538), possibly where the margin is not linear along the ray, or where the rank-one reference is poor (not tested).
- **The eigenvalue ratio and the signs stay those of the gradient.** The optimisation changes rho by little (0.784 to 0.780 in median for the MDM) and changes the signs of no trial. The SPDNet gradient has two axes of opposite signs on 98.5 % of the trials (section 6). For the MDM, the signs depend on the subject: opposite on almost all trials of subjects 3 and 8, equal on all trials of subjects 4 and 9.
- **The degenerate case is rare in these data.** With equal signs, the direction is degenerate (only the plane is defined) when rho = 1. 3 MDM trials and no SPDNet trial have equal signs with rho above 0.99. The trials with equal signs (46.8 % of the MDM trials) and opposite signs move by about the same amount (median large principal angle 7.9 and 8.2 degrees, gain above 5 % for 14.2 % and 14.7 % of the trials).
- **The full gradient stays closer.** The optimised rank two is 1.28 (MDM) and 1.44 (SPDNet) times further than the full gradient in median. The optimised MDM rank two is closer than the full gradient on 25 trials only.

Checks:

- MDM: the 3810 optimised counterfactuals pass every check: SPD matrix, change of rank 2, AIRM distance error at most 1.5e-12, target class predicted, smallest margin 1.0e-14. The derivative checks (177 trials) differ from the finite differences by at most 1.1e-8 (absolute) and 0.006 (relative, for theta, where the derivative is small).
- SPDNet: 6029 of 6032 pass. The 3 others (subject 5 split 4 trial 38, subject 7 split 2 trial 0, subject 9 split 0 trial 5) pass the SPD, rank, distance and budget checks, but the margin of the rebuilt matrix is -1.3e-13 to -3.7e-13: the search places the counterfactual on the threshold, and the matrix exponential and the closed form differ at the level of the rounding errors. The float32 network predicts the target class for 3065 of 6032 counterfactuals only, as in section 17. The derivative checks (270 trials) differ by at most 8e-7 (absolute). The relative difference for theta reaches 6.2, because dm/dtheta is close to 0 at the start (median 1.4e-4, against dm/dr about 5.9): the start is almost stationary in theta, and the absolute difference is of the order of the finite-difference error.
- The search of the descent and the search of the fixed directions are the same code with two tolerances (1e-9 and 1e-6). The optimised distance at the start (`optimised_initial_distance`) is the `rank_two` distance to 1e-6.

### Limits

- The result is a local minimum near the gradient plane, not the closest rank-two counterfactual. Only one start was run. Section 7 shows for the rank one that another start leads to a different and worse local minimum; this was not tested for the rank two.
- 25.9 % (MDM) and 30.8 % (SPDNet) of the descents stop at 100 accepted steps. Their median remaining gradient norm is 3.9e-4 (MDM) and 3.3e-6 (SPDNet). These descents were still moving, so their optimised distance is an upper bound of the local minimum. The effect of more steps was not tested: the MDM descents that stop at the limit have a median optimised / start ratio of 0.986 (5 % quantile 0.868, smallest 0.729), against 0.991 for the descents that stop without decrease.
- The rank-one reference is also a local optimum from the gradient axis (sections 7 and 8). A better rank-one axis would make the ratio larger. The first-order estimate suggests that the ratio cannot go below 1 / sqrt(2) while the margin is close to linear.
- For the MDM, the independent check uses the same pyRiemann model as the search. For the SPDNet, the float32 network does not confirm half of the counterfactuals, which sit on the threshold (kappa 0).
- The SPDNet seeds and splits share test trials. The medians pool all the trials. No subject-level interval is computed.

## 21. Replication on Lee2019_MI (`lee2019_mi_*`)

Question: do the within-subject accuracy of section 2 and the causal alignment of section 19 hold on a second dataset, with more subjects? The question of section 19 is reformulated with a margin: does the causal (incremental) alignment lose less than 1 point of balanced accuracy against the offline alignment? Section 19 could not answer it with 9 subjects (the lower bounds of the 95 % intervals go to -2.1 points). BNCI2014_001 stays the main dataset of the project, and its tables do not change (see "How the tables were produced"). Code: `scripts/sweeps/datasets.py` (the registry of the datasets and the exclusions), `scripts/sweeps/lee2019_mi_summary.py` (the merged tables and the trial counts), `scripts/sweeps/lee2019_mi_figure.py` (the figure). The tasks are the modules of jobs 2 and 19 (`spdnet_cross_validation`, `causal_alignment`) with the dataset of the job.

Dataset. Lee2019_MI (MOABB, OpenBMI motor imagery): 54 subjects, 62 EEG channels at 1000 Hz, two sessions recorded on different days, left hand against right hand. Each session has an offline run (`1train`, 100 trials) and then an online run with feedback (`4test`, 100 trials). Both runs have the cue labels, and the sweeps use both runs (`test_run=True`): 200 trials per session, 50 of each class in each run (`lee2019_mi_trial_counts.csv`). The preprocessing is the one of BNCI2014_001: MOABB `FilterBankMotorImagery` with the band 7-35 Hz, the epoch window of the dataset in MOABB (0 to 4 s after the cue), and the sample covariance of each trial (62 x 62). No channel is removed and no channel selection is made.

Excluded subjects. 6 subjects of 54 are excluded: 27, 30, 50 and 51, then 12 and 48. At least one trial of each of these subjects has a flat electrode (variance below 1e-6 µV², the signal is zero). The sample covariance of such a trial has rank 61. For subjects 27, 30, 50 and 51 it is not positive definite, and the preparation stops. For subjects 12 and 48 its smallest eigenvalue is positive only through rounding (6e-16 and 2e-9 µV², against at least 0.03 for the trials of the other subjects and 0.015 for BNCI2014_001), so the same rule excludes them. The rule first excluded the 4 subjects where the preparation stops. It was then extended to any flat electrode (subjects 12 and 48), after the preparation stopped and before any accuracy result. The task grids use the 48 other subjects. No trial of these 48 subjects has a flat electrode (column `flat_electrode_trials` of the trial count table). An excluded subject has a recording problem, not necessarily a low accuracy, but the exclusion can still change the mean over the subjects.

Jobs (grids in "Seeds and splits"):

- `lee2019-mi-spdnet-cross-validation`: protocol of section 2 for each subject. The two sessions are mixed (400 trials), 3 stratified folds (`random_state=42`, 266 or 267 training trials and 133 or 134 test trials), a new network for each fold, 5 network seeds (42, 0, 1, 2, 3), the scores of the final epoch. The MDM uses the same folds.
- `lee2019-mi-causal-alignment`: protocol of section 19 for each left-out subject, with 3 network seeds (42, 0, 1). The cross-subject models train on the 47 other subjects (18800 trials), the within-subject models on the 200 trials of the first session of the left-out subject. The second session (200 trials) is the test session. Its trial order is the order of MOABB: run `1train`, then run `4test`, and the trials of a run in increasing time of their event. The task checks this order with the event samples of the covariance file, which the BNCI2014_001 file does not have. One task trains one model (`model_training`), so that a task stays under the time limit of a job. The alignments, the causal rule and the unit tests are those of section 19. The 200 trials replace the 144 trials of BNCI2014_001, so the block sizes and the starts s of the scores are the same (5 to 40), and the last trial bin is `41-200`.

Tables:

- `lee2019_mi_trial_counts.csv`: number of trials of each subject, session, run and class in the covariance file of the 48 subjects, with the number of trials with a flat electrode (0 everywhere).
- `lee2019_mi_spdnet_cross_validation_folds.csv`, `lee2019_mi_spdnet_cross_validation_subjects.csv`: same columns as the tables of section 2.
- `lee2019_mi_spdnet_cross_validation_summary.csv`: for each classifier, the distribution over the 48 subjects of the accuracy (mean of the folds, and of the seeds for the SPDNet): mean, standard deviation, quartiles, number of subjects at 70 % or more and below 60 %. The row `spdnet_minus_mdm` is the paired difference over the subjects, with its standard error and its 95 % Student interval (47 degrees of freedom).
- `lee2019_mi_causal_alignment_trials.csv.gz`: the trial rows of the alignments `none`, `session_one_mean`, `offline_session_two` and `incremental_identity` only (316800 rows), to limit the size of the repository. The run table has the scores of all the alignments.
- `lee2019_mi_causal_alignment_runs.csv.gz`, `lee2019_mi_causal_alignment_summary.csv`, `lee2019_mi_causal_alignment_trial_bins.csv`: same columns as the tables of section 19, over 48 subjects.
- `lee2019_mi_causal_alignment_comparisons.csv`: paired differences over the subjects (`dataset` Lee2019_MI, 48 subjects, and BNCI2014_001, 9 subjects, from the rows of section 19), on all the trials of the second session. Each subject is the mean of its 3 seeds. For each pair (`model_training`/`alignment` minus `reference_model_training`/`reference_alignment`): the mean balanced accuracy of both rows, the mean difference, its standard error, the t statistic, the 95 % Student interval, the number of subjects above and below 0, the two-sided p-value of the paired t test and its Holm correction inside each dataset and `holm_family`. The family `causal_minus_offline` has the 6 comparisons of the question (incremental minus offline, 3 models x 2 classifiers); the family `other` has the 16 other comparisons. For the first family only, the columns `non_inferiority_*` give a non-inferiority test with a margin of 1 point: the null hypothesis is a mean difference of -1 point or less, and the test is the one-sided paired t test of the difference plus 1 point. Its p-value has a Holm correction inside the family. A corrected p-value below 0.025 shows a loss of less than 1 point. The level 0.025 is the level of the lower bound of a two-sided 95 % interval, so without the correction the test and the rule "lower bound above -1 point" agree.

Figure: `figures/29-replication-lee2019-mi.png` (within-subject accuracy of each subject, and the 6 differences of the question for both datasets).

### Results, within-subject accuracy

Accuracy of the 3-fold cross-validation, distribution over the subjects (SPDNet: mean of the 5 seeds of each subject):

| Dataset, classifier | Subjects | Mean | Standard deviation | Minimum | Quartiles (25 %, 50 %, 75 %) | Maximum | Subjects >= 70 % | Subjects < 60 % |
|---|---|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | 9 | 74.0 % | 14.8 % | 53.8 % | 66.0 %, 72.6 %, 83.0 % | 95.1 % | 5 | 2 |
| BNCI2014_001, SPDNet | 9 | 79.7 % | 13.0 % | 60.4 % | 72.7 %, 82.1 %, 86.1 % | 96.9 % | 7 | 0 |
| Lee2019_MI, MDM | 48 | 57.4 % | 11.5 % | 46.3 % | 48.7 %, 53.3 %, 61.1 % | 94.2 % | 5 | 35 |
| Lee2019_MI, SPDNet | 48 | 75.7 % | 13.9 % | 56.9 % | 63.4 %, 72.8 %, 88.9 % | 98.5 % | 28 | 9 |

- The SPDNet is more accurate than the MDM on each of the 48 subjects (mean over the seeds). The paired difference is +18.3 points (standard error 1.3, 95 % interval [+15.7 ; +20.9]). Seed by seed, the SPDNet is at least as accurate as the MDM on the 5 seeds for 47 subjects, and on 3 seeds of 5 for subject 54 (58.9 % against 57.8 %, mean of the seeds).
- The mean over the 48 subjects goes from 75.3 % to 76.3 % with the seed. The standard deviation over the seeds of a subject is 1.9 points in median.
- The MDM is near chance for many subjects: 26 of 48 subjects are below 55 %. On BNCI2014_001 (22 channels) the MDM is 5.7 points below the SPDNet; here (62 channels, no channel selection) it is 18.3 points below. This section does not test the cause (number of channels, subjects with a weak motor imagery, or other).

### Results, causal alignment

Reproduction. The BNCI2014_001 rows of the comparison table are computed again from the rows of section 19 and give the values of section 19 (for example `recentred`, incremental minus offline: +0.39 ± 0.46 for the SPDNet and -0.46 ± 0.65 for the MDM).

Balanced accuracy of the second session (200 trials), mean over the 48 subjects of the seed means, SPDNet / MDM:

| Model | Offline (complete second session, not causal) | First session only | Incremental | No alignment |
|---|---|---|---|---|
| Cross-subject, recentred | 77.1 / 66.5 | 69.1 / 60.4 | 76.4 / 66.5 | 71.1 / 59.7 (`raw`) |
| Cross-subject, Procrustes (`rotated`) | 65.9 / 67.3 | 59.8 / 59.6 | 65.7 / 67.1 | |
| Within-subject, recentred | 74.4 / 65.3 | 67.5 / 60.1 | 74.4 / 65.0 | 67.8 / 60.1 (`within`) |

Paired difference incremental minus offline, in points: mean over the subjects ± standard error, 95 % interval, subjects above / below 0, and the p-value of the non-inferiority test (margin 1 point) with the Holm correction over the 6 comparisons of each dataset:

| Dataset | Model | Classifier | Difference | 95 % interval | Above / below | Non-inferiority p (Holm) |
|---|---|---|---|---|---|---|
| Lee2019_MI | cross-subject, recentred | SPDNet | -0.65 ± 0.19 | [-1.03 ; -0.26] | 17 / 30 | 0.035 |
| Lee2019_MI | cross-subject, recentred | MDM | -0.04 ± 0.42 | [-0.89 ; +0.81] | 21 / 23 | 0.032 |
| Lee2019_MI | cross-subject, Procrustes | SPDNet | -0.17 ± 0.25 | [-0.67 ; +0.32] | 18 / 29 | 0.004 |
| Lee2019_MI | cross-subject, Procrustes | MDM | -0.20 ± 0.29 | [-0.79 ; +0.39] | 22 / 22 | 0.018 |
| Lee2019_MI | within-subject, recentred | SPDNet | +0.05 ± 0.18 | [-0.32 ; +0.41] | 22 / 24 | 0.000002 |
| Lee2019_MI | within-subject, recentred | MDM | -0.22 ± 0.33 | [-0.88 ; +0.44] | 20 / 22 | 0.032 |
| BNCI2014_001 | cross-subject, recentred | SPDNet | +0.39 ± 0.46 | [-0.68 ; +1.45] | 4 / 3 | 0.052 |
| BNCI2014_001 | cross-subject, recentred | MDM | -0.46 ± 0.65 | [-1.97 ; +1.05] | 3 / 5 | 0.44 |
| BNCI2014_001 | cross-subject, Procrustes | SPDNet | +0.10 ± 0.45 | [-0.93 ; +1.13] | 4 / 5 | 0.097 |
| BNCI2014_001 | cross-subject, Procrustes | MDM | +0.08 ± 0.44 | [-0.94 ; +1.09] | 4 / 3 | 0.097 |
| BNCI2014_001 | within-subject, recentred | SPDNet | -0.44 ± 0.41 | [-1.38 ; +0.50] | 2 / 6 | 0.31 |
| BNCI2014_001 | within-subject, recentred | MDM | -0.62 ± 0.64 | [-2.09 ; +0.86] | 3 / 5 | 0.44 |

The subjects with a difference of exactly 0 are neither above nor below.

- **Lee2019_MI, without correction**: the lower bound of the 95 % interval is above -1 point for 5 of the 6 comparisons (from -0.89 to -0.32). For the cross-subject recentred SPDNet it is -1.03.
- **Lee2019_MI, with the Holm correction**: the non-inferiority test shows a loss of less than 1 point for 3 of the 6 comparisons (Procrustes SPDNet and MDM, within-subject recentred SPDNet; corrected p-values 0.004, 0.018 and 0.000002). For the 3 other comparisons the corrected p-value is 0.032 to 0.035, above 0.025.
- One loss is different from 0: the cross-subject recentred SPDNet, -0.65 points (two-sided p-value 0.009 after the Holm correction over the 6 comparisons; 30 subjects below 0, 17 above). Part of it comes from the first trials: on the trials 1 to 10, its accuracy (not balanced) is 68.9 % with the incremental alignment and 74.4 % offline, and on the trials 41 to 200 it is 76.7 % and 77.1 %. The 5 other differences are not different from 0.
- **BNCI2014_001**: with 9 subjects, no comparison shows a loss of less than 1 point (corrected p-values 0.052 to 0.44), as in section 19.
- The other effects of section 19 hold on Lee2019_MI (family `other`, all with a Holm-corrected p-value below 0.001): the incremental recentring gains +5.4 points (SPDNet, [+3.8 ; +6.9]) and +6.8 points (MDM, [+4.6 ; +9.0]) on no alignment, against +6.0 and +6.8 offline; and the incremental alignment gains +5.9 to +7.5 points on the alignment with the first session only, for the recentred and the Procrustes models.
- **The Procrustes rotation does not replicate for the SPDNet.** On Lee2019_MI, the `rotated` SPDNet is 10.7 points below the recentred SPDNet ([-13.6 ; -7.9], 44 subjects of 48 below), and the `rotated` MDM is not different from the recentred MDM (+0.6, [-2.0 ; +3.2]). On BNCI2014_001 the rotation gains +5.2 points (SPDNet) and +7.3 points (MDM). The cause is not tested. Two possible causes: the rotation is estimated from the class means of 200 first-session trials in dimension 62, and its Grassmann optimisation logs "Convergence not reached" in every `rotated` task (also on BNCI2014_001).
- At equal (incremental) alignment, the within-subject recentred SPDNet is 8.8 points above the `rotated` SPDNet, but 2.0 points below the recentred cross-subject SPDNet (76.4 against 74.4, means of the table above; this pair is not in the comparison table). For the MDM, the within-subject recentred model is 2.1 points below the `rotated` model ([-3.4 ; -0.7]).
- The exponential forgetting (section 19) gives the recentred MDM a higher mean: 68.3 % to 69.7 %, against 66.5 % for the incremental mean and 66.5 % offline. On BNCI2014_001 the forgetting was +1.0 to +1.4 points above the offline alignment for the MDM (section 19). These differences have no interval in the Lee2019_MI tables.
- The AIRM distance between the incremental mean and the mean of the complete second session is 6.1 on the trials 1 to 10 and 1.5 on the trials 41 to 200 (2.70 and 0.37 on BNCI2014_001). With 62 channels, the distances are not comparable with those of BNCI2014_001.

### Limits

- The answer depends on the correction. Without correction, 5 of the 6 intervals exclude a loss of 1 point. With the Holm correction over the 6 comparisons, 3 of 6 do. The margin of 1 point was fixed before the computation (the question of batch 11), but the non-inferiority test and its level 0.025 were added to the merge code while the sweep ran, before the results were read. At the usual one-sided level 0.05, the 3 other comparisons (corrected p-values 0.032 to 0.035) also pass, so 6 of 6 would be non-inferior: the count depends on the level. 2 of the 3 non-inferior comparisons are the Procrustes models, whose SPDNet is 10.7 points below the recentred SPDNet.
- The second session of Lee2019_MI is an offline run and then an online run with feedback. The incremental mean goes through a change of conditions at trial 101, and the offline mean averages two conditions. The results are not separated by run.
- 6 subjects are excluded for a flat electrode (see above). The cross-subject models train on 47 subjects, not 53.
- The MDM is near chance for half of the subjects. A difference between two alignments of a model near chance carries less information. No subject is excluded for a low accuracy.
- The comparisons use all the trials of the second session, including the first trials where the incremental mean has few trials. The question is the loss of an online system from its first trial, so this choice is intended, but it makes the result depend on the length of the session (200 trials here, 144 for BNCI2014_001).
- Each subject is the mean of 3 network seeds for the causal alignment. The intervals are over the subjects only.
- The cause of the low score of the Procrustes SPDNet is not known (see above). Its comparison incremental minus offline is valid for the model as it is, not for a better rotation.
- The counterfactuals of sections 3 to 18 and 20 are not computed on Lee2019_MI, except the electrode maps and the rank-one counterfactuals of jobs 20 and 21 (section 22).

## 22. Electrode maps and rank one on Lee2019_MI and Cho2017 (`lee2019_mi_*_electrode_maps_*`, `cho2017_*`, `replication_*`)

Questions: on two other datasets with more subjects and more electrodes, (1) does the rank-one pattern of the gradient axis (method 1 of section 18) put its energy on the sensorimotor electrodes (C3, C4 and their neighbours), and is the pattern more readable than the filter? (2) does the gradient axis still flip the MDM and the SPDNet within the budget, and at which distance (sections 1, 3 and 17)? BNCI2014_001 stays the main dataset, and its tables do not change (see "How the tables were produced"). Code: the modules of jobs 20 and 21 (`mdm_electrode_maps`, `spdnet_electrode_maps`) with the dataset of the job, `scripts/sweeps/replication_electrode_maps.py` (the merged tables), `scripts/sweeps/replication_figures.py` (figures 30 to 32).

Datasets and per-dataset choices:

- Lee2019_MI: the covariance file of section 21 (48 subjects, 62 electrodes, both sessions and both runs of each session, 400 trials per subject). The 80/20 splits mix the two sessions, as the cross-validation of section 21.
- Cho2017 (MOABB, GigaDB 100295): 52 subjects, 64 EEG electrodes (Biosemi ActiveTwo, 512 Hz), one session of 100 trials per class (120 for subjects 7, 9 and 46), left hand against right hand. The preprocessing is the one of BNCI2014_001 and Lee2019_MI: MOABB `FilterBankMotorImagery` with the band 7-35 Hz, the epoch window of the dataset in MOABB (0 to 3 s after the cue), the sample covariance of each trial (64 x 64), no re-referencing and no channel selection. MOABB builds a continuous signal from the trials of the file (each trial demeaned, a zero buffer between the left-hand and the right-hand blocks) and logs a warning about edge effects. One session means that only the within-subject protocol (80/20 splits) can run on Cho2017.
- Electrode names. MOABB gives the 64 Cho2017 electrodes the names of the 10-10 system in a fixed order (the original files have no names), and Lee2019_MI has 10-10 names and some 10-05 names (for example `FTT9h`). Both datasets have the 10 motor electrodes of section 18 (C3, C4, FC3, FC4, C1, C2, C5, C6, CP3, CP4) under these names, so no name is mapped. The figures place the electrodes with the `colin27_1005` montage of MNE, which has every name of the two datasets.
- Exclusions. The rule of section 21 (at least one trial with a flat electrode) was applied to Cho2017 before any result. No trial of the 52 subjects has a flat electrode, and the smallest eigenvalue of a trial covariance is 12 µV² (the median electrode variance is about 2e4 µV², because the signal is not re-referenced). So no subject is excluded. MOABB 0.4 removed subjects 32, 46 and 49 of Cho2017 from its subject list without a reason in its code. MOABB 1.4 and later (the project uses 1.7.2) keep the 52 subjects. These three subjects pass the same checks as the others (200, 240 and 200 trials, smallest eigenvalues 76, 31 and 61 µV²), so they are kept. The metadata of Cho2017 in MOABB 1.7.2 cites a mean accuracy over 50 subjects "excluding 2 bad subjects", without their numbers; the sweeps exclude no subject for this reason, and no subject is excluded for a low accuracy.

Protocol: the one of jobs 20 and 21, unchanged. MDM: 80/20 splits 0-9 of each subject, every correctly classified test trial, three directions (reference geodesic, full gradient, gradient axis). SPDNet: splits 0-4 x network seeds 42, 0, 1, the network of section 2 (BiMap from 62 or 64 to 16), every test trial that the frozen float64 network classifies correctly, two directions (full gradient, gradient axis). Budget: the AIRM distance to the opposite MDM class centre. The trial sampling is the one of BNCI2014_001 (all the correctly classified test trials of each split), so the cost grows only with the number of subjects and the dimension: 2500 tasks in 34 minutes of wall-clock time. The random axis of a trial is the random axis of section 18 (seed 0 and the position of the trial in its test set).

Tables:

- `<prefix>_<model>_electrode_maps_summary.csv`, `<prefix>_<model>_electrode_maps_electrodes.csv`, `<prefix>_<model>_pattern_maps.csv`, `<prefix>_<model>_pattern_agreement.csv`, with `<prefix>` = `lee2019_mi` or `cho2017`: the tables of section 18 for the new dataset.
- `<prefix>_<model>_electrode_maps_trials.csv.gz`: the trial rows of section 18 without the columns per electrode and per whitened coordinate (the complete rows would take about 400 MB), with the energy shares of the motor areas and of C3 and C4 for the pattern, the filter and the random pattern of each rank-one row (`pattern_central_energy_share`, ...). The complete rows are in the result files of the tasks on the cluster.
- `replication_electrode_maps_subjects.csv`: one row per dataset (BNCI2014_001 from jobs 20 and 21, Lee2019_MI, Cho2017), model, subject and source: `pattern` (normalised pattern ṽᵤ of method 1), `filter` (normalised filter w̃ᵤ of method 1), `random` (normalised pattern of the random axis). The energy map of a subject is the mean of x_i² over its successful rank-one counterfactuals (both target classes, all splits and seeds), for the unit vectors x of the source. Columns: the energy shares of the 10 motor electrodes, of C3 and C4, of the left and right motor areas, their difference, the ranks of C3 and C4, the first electrode, the explained share of the leading pattern, and the share of a uniform energy (10 / number of electrodes: 0.45, 0.161 and 0.156).
- `replication_electrode_maps_comparisons.csv`: paired differences over the subjects, for each dataset and model: the motor share and the C3-C4 share of the pattern minus those of the random pattern and minus those of the filter (family `pattern_location`, 8 comparisons per dataset), and the share of the right motor area minus the share of the left one for the pattern (family `laterality`, 2 per dataset). Columns: the means, the mean difference, its standard error, the 95 % Student interval, the subjects above and below 0, the two-sided p-value of the paired t test and its Holm correction inside each dataset and family.
- `replication_rank_one_subjects.csv`, `replication_rank_one_summary.csv`: flips and distance ratios of the gradient axis per subject, and pooled over the trials with the subject mean of the flip share (95 % Student interval). Ratios of one trial: `rank_one_to_reference` (MDM: distance of the gradient axis / distance of the reference geodesic, infinite when the axis fails, as in section 1), `rank_one_to_budget` (infinite on failure, as in section 3) and `rank_one_to_gradient` (/ distance of the full gradient, trials where both flip, as in section 17).

Reproduction. The BNCI2014_001 rows of the replication tables are computed from the committed rows of jobs 20 and 21 and give the values of the earlier sections: MDM, gradient axis 97.7 % flips and median ratio to the reference 0.596 (0.405-0.829) (section 1), ratio to the full gradient 1.68 (section 17); SPDNet, 100 % flips, median distance / budget 0.204 (0.112-0.317) (section 3), ratio to the full gradient 1.94 (section 17).

Checks. On every rank-one counterfactual of the two datasets, the Spearman correlation between the Riemannian map and w̃² is 1 and the Spearman correlation between the absolute power map and ṽ² is 1 (the closed form of section 18). The closed form gives the computed shares to 6.1e-9, and the computed δ(C, X) equals the flip distance to 1.3e-7 (3.3e-10 for Cho2017), except for two MDM trials of Lee2019_MI subject 54: their rank-one counterfactuals are at 18.1 and 21.7 (budgets 23.0 and 23.8), they divide the power of one component by 7e7 and 3e9, and the errors are 2e-6 (closed form 5e-8) and 5.3e-5 (closed form 1.7e-6), a relative error of 2.4e-6 at most. The frozen float64 networks predict the same classes as the float32 networks on every test trial of every task.

Figures: `figures/30-replication-energie-motrice-par-sujet.png` (motor share of each subject, three datasets, two models), `figures/31-replication-cartes-motif-filtre.png` (pooled scalp maps of the pattern, the filter and the random patterns, Lee2019_MI and Cho2017), `figures/32-replication-rang-un.png` (flip share and ratio to the full gradient of each subject).

### Results, rank one

Gradient axis (method 1), pooled over the trials, and the subject mean of the flip share:

| Dataset, model | Trials | Flips | Flip share, subject mean (95 % interval) | Subjects with all flips | Lowest subject flip share | Median distance / reference (q1-q3) | Median distance / budget (q1-q3) | Median distance / full gradient (q1-q3) |
|---|---|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | 3830 | 97.7 % | 97.7 % (95.0-100.3) | 3 / 9 | 90.0 % | 0.596 (0.405-0.829) | 0.323 (0.172-0.509) | 1.68 (1.58-1.83) |
| BNCI2014_001, SPDNet | 6032 | 100 % | 100 % | 9 / 9 | 100 % | | 0.204 (0.112-0.317) | 1.94 (1.83-2.07) |
| Lee2019_MI, MDM | 23322 | 89.9 % | 89.8 % (85.3-94.3) | 14 / 48 | 15.9 % | 0.454 (0.298-0.701) | 0.292 (0.145-0.529) | 2.22 (1.86-2.75) |
| Lee2019_MI, SPDNet | 43708 | 99.99 % | 99.99 % (99.97-100.01) | 47 / 48 | 99.6 % | | 0.069 (0.035-0.113) | 1.91 (1.75-2.12) |
| Cho2017, MDM | 12504 | 98.9 % | 98.9 % (98.2-99.6) | 32 / 52 | 84.3 % | 0.400 (0.303-0.548) | 0.177 (0.085-0.316) | 2.89 (2.48-3.28) |
| Cho2017, SPDNet | 21111 | 100 % | 100 % | 52 / 52 | 100 % | | 0.059 (0.028-0.100) | 2.10 (1.93-2.26) |

Mean test accuracy of the tasks (80/20 splits): Lee2019_MI MDM 60.7 %, SPDNet 75.9 %; Cho2017 MDM 59.5 %, SPDNet 66.9 %. The full gradient flips 99.7 % (Lee2019_MI MDM) to 100 % of the trials. A Student interval of a share is not bounded by 100 %.

- **The SPDNet result replicates.** The gradient axis flips every trial of Cho2017 and all but 5 of 43708 trials of Lee2019_MI within the budget.
- **For the MDM, the gradient axis flips most trials, but fewer on Lee2019_MI.** 89.9 % of the trials of Lee2019_MI (subject mean 89.8 %, interval 85.3 to 94.3 %), against 97.7 % on BNCI2014_001 and 98.9 % on Cho2017. 15 subjects of Lee2019_MI are below 90 %. The flip share of a subject goes with its MDM accuracy (Spearman 0.61 over the 48 subjects, from `replication_rank_one_subjects.csv`; an association computed after the run), with one exception: subject 29, the most accurate subject (94.5 %), has the lowest flip share (15.9 %), and the full gradient flips 91.0 % of its trials.
- **The distance ratios are not comparable between datasets.** The budget is the distance to the opposite MDM centre, which grows with the dimension and with the separation of the classes. In dimension 62 and 64, the SPDNet flips at 6 to 7 % of the budget in median, against 20 % on BNCI2014_001.
- **The cost of the rank-one constraint is larger on Lee2019_MI and Cho2017 for the MDM.** Against the full gradient, the gradient axis is 2.22 (Lee2019_MI) and 2.89 (Cho2017) times further for the MDM, against 1.68 on BNCI2014_001, and 1.91 and 2.10 for the SPDNet, against 1.94. The ratio is above 1 for every subject of every dataset (subject medians 1.42 to 3.94). Section 23 compares 20 electrodes with all the electrodes inside each dataset. Here, the dimension (22, 62, 64) is not separated from the dataset (trial length, class separation, MDM accuracy near 60 %), the step from 62 to 64 electrodes changes the ratio as much as the step from 22 to 62, and the SPDNet shows no trend, so these three points do not show an effect of the dimension. The ratio uses only the trials where both directions flip: for the Lee2019_MI MDM, the 10 % of trials where the axis does not flip are left out, so 2.22 is probably too low.

### Results, electrode maps

Pattern maps of method 1 (section 18, analysis B), mean over the subjects of the subject energy shares:

| Dataset, model | Subjects | Motor share: pattern / filter / random (uniform) | C3-C4 share: pattern / filter / random | Pattern minus random, motor share (95 % interval; Holm p) | Pattern minus filter, motor share (95 % interval; Holm p) | Subjects: pattern above random / above filter |
|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | 9 | 0.599 / 0.599 / 0.492 (0.455) | 0.156 / 0.216 / 0.101 | +0.107 (-0.004 to +0.219; 0.46) | -0.000 (-0.173 to +0.173; 1) | 7 / 3 |
| BNCI2014_001, SPDNet | 9 | 0.544 / 0.582 / 0.492 | 0.116 / 0.156 / 0.100 | +0.052 (-0.028 to +0.133; 1) | -0.038 (-0.157 to +0.082; 1) | 6 / 3 |
| Lee2019_MI, MDM | 48 | 0.270 / 0.329 / 0.155 (0.161) | 0.079 / 0.157 / 0.031 | +0.115 (+0.069 to +0.162; 6e-5) | -0.058 (-0.097 to -0.020; 0.008) | 36 / 21 |
| Lee2019_MI, SPDNet | 48 | 0.250 / 0.266 / 0.155 | 0.073 / 0.120 / 0.031 | +0.095 (+0.056 to +0.134; 6e-5) | -0.016 (-0.049 to +0.016; 0.31) | 34 / 28 |
| Cho2017, MDM | 52 | 0.196 / 0.223 / 0.156 (0.156) | 0.049 / 0.088 / 0.033 | +0.040 (+0.009 to +0.072; 0.062) | -0.027 (-0.057 to +0.002; 0.21) | 34 / 29 |
| Cho2017, SPDNet | 52 | 0.176 / 0.151 / 0.155 | 0.040 / 0.053 / 0.033 | +0.021 (-0.009 to +0.050; 0.30) | +0.024 (+0.010 to +0.039; 0.013) | 27 / 35 |

**Correction for the shared random axes.** The random axis of a trial depends only on its position in the test set, so all the subjects of a data set share the same 48 to 80 axes. The errors of the random reference are then correlated between the subjects. The intervals of `replication_electrode_maps_comparisons.csv` and `sensorimotor20_electrode_maps_comparisons.csv` count the variance over the subjects only and are too narrow for these comparisons. The intervals and Holm p-values "pattern minus random" of this section and of section 23 come from `random_axis_sharing.csv`. This table adds the variance over the axes (two-way clusters, subject and axis; `python -m scripts.sweeps.random_axis_sharing`) and keeps the published values in `published_p_value` and `published_p_value_holm`. The Holm p-values of the comparisons with the filter are computed again in the same families and are in the same table. The correction was made after the results were known.

For the C3-C4 share, the pattern minus the random pattern is +0.049 (+0.030 to +0.067; Holm p 2e-5) and +0.042 (+0.026 to +0.058; 2e-5) on Lee2019_MI, +0.015 (+0.005 to +0.026; 0.034) and +0.007 (-0.003 to +0.016; 0.30) on Cho2017 (MDM, SPDNet), and the pattern minus the filter is negative on both datasets for both models (Lee2019_MI -0.078 and -0.047, Holm p 0.0009 and 0.0014; Cho2017 -0.039 and -0.013, Holm p 0.032 and 0.19).

Pooled over all the trials (`<prefix>_<model>_electrode_maps_electrodes.csv`, scope `all`), first electrodes of the mean energy maps:

| Dataset, model | Pattern: first electrodes, rank of C3 / C4 | Filter: first electrodes, rank of C3 / C4 | Random pattern: first electrode, rank of C3 / C4 |
|---|---|---|---|
| Lee2019_MI, MDM | C4, C3, CP4, C6; 2 / 1 | C4, C3, C1, T7; 2 / 1 | AF8; 28 / 51 |
| Lee2019_MI, SPDNet | C4, CP4, C3, C6; 3 / 1 | C4, C3, AF8, PO9; 2 / 1 | AF8; 28 / 51 |
| Cho2017, MDM | AF4, C4, CP4, C3; 4 / 2 | C4, C3, FC6, P9; 2 / 1 | POz; 6 / 47 |
| Cho2017, SPDNet | CP4, P4, C4, P2; 22 / 3 | P9, C4, P10, Iz; 19 / 2 | POz; 7 / 46 |

- **On Lee2019_MI, the patterns put their energy on the sensorimotor electrodes, for both models.** Pooled over the trials, C4 is the first electrode of the pattern energy and C3 the second or third, of 62 electrodes. Per subject, the motor share of the pattern is above the random baseline for 36 (MDM) and 34 (SPDNet) of 48 subjects, and the mean difference is +0.12 and +0.09 (Holm p 6e-5). Unlike BNCI2014_001, both sides carry energy: the pooled pattern map has C3 and C4 in the first three electrodes, and the subject difference right minus left is not different from 0 (+0.018, -0.058 to +0.094, and +0.035, -0.022 to +0.092; Holm p 0.64 and 0.44). The pooled map averages the subjects: the best of C3 and C4 is in the first 5 electrodes for 26 of 48 subjects, but C3 and C4 are both in the first 10 for 1 (MDM) and 5 (SPDNet) subjects only. A rank-one pattern of a subject still holds one spatial component, as on BNCI2014_001.
- **On Cho2017, the effect is weaker and is not shown for the motor share.** MDM: the motor share of the pattern is 0.196 against 0.156 for the random patterns (+0.040, Holm p 0.062, or 0.019 before the correction; 34 of 52 subjects above). The C3-C4 share of the MDM is higher than for the random patterns (+0.015, Holm p 0.034). C4 and C3 are the second and fourth electrodes of the pooled pattern map, after AF4. SPDNet: the difference with the random patterns is not different from 0 (+0.021, -0.009 to +0.050), which does not show that the effect is absent (the two intervals overlap), and the pooled pattern map is centro-parietal on the right (CP4, P4, C4, P2), with C3 at rank 22. The best of C3 and C4 is in the first 5 electrodes for 18 (MDM) and 12 (SPDNet) of 52 subjects, against 12 and 14 for the random patterns.
- **The pattern is not more concentrated on the motor areas than the filter.** No difference between the filter and the pattern is shown on BNCI2014_001 and Lee2019_MI SPDNet (this does not show that they are equal), a larger one on Lee2019_MI MDM (0.329 against 0.270, Holm p 0.008), a larger C3-C4 share on Lee2019_MI and on Cho2017 MDM, and a smaller motor share only for the Cho2017 SPDNet (0.151 against 0.176, Holm p 0.013), where the pooled filter map puts its energy first on the edge electrodes P9, P10 and Iz. With this measure (energy share on a fixed list of electrodes), the data do not show that the pattern is easier to read than the filter. The measure does not test the property that makes a pattern interpretable (Haufe et al., 2014): the pattern is the field of the virtual source on the electrodes, and the filter also cancels the activity that the electrodes share. The energy of the filter is less consistent between the trials of a subject (median explained share over the subjects 0.40 to 0.61 for the filter, 0.58 to 0.82 for the pattern, on the two datasets).
- **The random baseline is not uniform.** The energy of the pattern of a random axis follows the correlation structure of the trials: it is largest at AF8 (Lee2019_MI) and POz (Cho2017), and its motor share is near the uniform share (0.155 against 0.161 and 0.156). On BNCI2014_001 it was 0.49 against 0.45. The map also contains the error of the 48 to 80 axes that all the subjects share.
- **Consistency.** The leading pattern of a subject is almost the same for two splits (median `|cos|` 0.98 and 0.91 on Lee2019_MI, 0.96 and 0.89 on Cho2017, MDM and SPDNet), and the leading patterns of two subjects differ (0.34 and 0.35 on Lee2019_MI, 0.38 and 0.32 on Cho2017, against 0.90 to 0.96 for the random patterns), as on BNCI2014_001 (0.62 and 0.38). For the SPDNet, the whitened axes of one trial with two network seeds agree less on Cho2017 (median `|cos|` 0.67, q1 0.11) than on Lee2019_MI (0.87, q1 0.55) and BNCI2014_001 (0.915).
- **Two electrode maps (analysis A).** The diagonal carries 6.3 % (Lee2019_MI MDM), 4.6 % (Lee2019_MI SPDNet), 3.9 % (Cho2017 MDM) and 4.0 % (Cho2017 SPDNet) of the normalised change of a rank-one counterfactual in median (1/62 = 1.6 %). The median Spearman correlation between the Riemannian map and the power map of one counterfactual is 0.25 (Lee2019_MI MDM), 0.10 (Lee2019_MI SPDNet), 0.08 (Cho2017 MDM) and 0.06 (Cho2017 SPDNet), against 0.31 (MDM) and 0.10 (SPDNet) on BNCI2014_001.
- The sign of the axis depends on the target class on Lee2019_MI (the power of the component goes up for 40 % (MDM) and 41 % (SPDNet) of the counterfactuals toward the left hand, 64 % and 60 % toward the right hand) and for the Cho2017 SPDNet (42 % and 58 %), not for the Cho2017 MDM (52 % and 51 %).

### Limits

- The motor share is a fixed list of 10 electrodes, and the test is a paired t test over the subjects of a dataset (with the variance over the shared axes for the comparisons with random axes), with a Holm correction over 8 comparisons (location) and 2 comparisons (laterality) per dataset. The comparisons and the families were added to the code after the Lee2019_MI sweep ran (commit `6b89e07`) and before the Cho2017 sweep ran. The Holm correction is inside each dataset, not across datasets. Also, the question "is the pattern more readable than the filter" has no single measure: the energy share on the motor electrodes is one choice.
- The energy maps of a subject pool its splits and, for the SPDNet, its network seeds. These share test trials, so the trials of a subject are not independent; the subject is the unit of the intervals, with the shared axis as a second cluster for the comparisons with random axes.
- The MDM is near chance for many subjects of both datasets (mean task accuracy 60.7 % and 59.5 %). A counterfactual of a model near chance says little about the motor imagery of the subject. Exploratory, computed from the committed tables after the run: the subject difference "pattern minus random" goes with the test accuracy (Spearman 0.39 and 0.55 on Lee2019_MI, 0.10 and 0.22 on Cho2017, MDM and SPDNet). No subject is excluded for a low accuracy.
- Cho2017 is not re-referenced (the Biosemi system records against a common-mode electrode, and MOABB keeps this reference), and its trials are stacked by MOABB with demeaning and zero buffers before the 7-35 Hz filter. The common mode is large (median electrode variance about 2e4 µV²), and the normalised patterns keep part of it. Another reference (for example the common average) can change the maps.
- The budget is defined by the MDM centres, so the distance ratios to the budget are not comparable between datasets of different dimensions. The ratios to the reference geodesic and to the full gradient are inside one dataset.
- The iterative full-rank counterfactual X* of section 17, the 20 random directions and the dominant axis of sections 1 and 3 are not computed on these datasets. The cost of the rank-one constraint is given against the full gradient only.
- The per-trial columns of the electrodes are not in the repository (size). The summary tables and the compact trial tables are.

## 23. Twenty sensorimotor electrodes on Lee2019_MI and Cho2017 (`*_sensorimotor20_*`, `sensorimotor20_*`, `cho2017_spdnet_cross_validation_*`)

Questions. Sections 21 and 22 left three causes "not tested". Batch 13 computes the protocols of batches 11 and 12 again with 20 sensorimotor electrodes of the same recordings, and compares each subject with itself:

1. The MDM is near chance on Lee2019_MI (57.4 %) and Cho2017 (about 60 %, 80/20 splits). Does this come in part from the 62 and 64 electrodes without selection?
2. The Procrustes rotation makes the SPDNet lose 10.7 points against the recentring on Lee2019_MI. The rotation is estimated in dimension 62 from the class means of 200 trials, and its Grassmann optimisation logs "Convergence not reached". Does the rotation recover in dimension 20?
3. The rank-one constraint costs more on Lee2019_MI and Cho2017 than on BNCI2014_001 (section 22), but the dimension was not separated from the dataset. With the same recordings at 20 and at 62 or 64 electrodes, does the cost change with the dimension?

The section also gives again the comparison of the pattern ṽ and the filter w̃ of section 22 (energy on the motor electrodes). BNCI2014_001, Lee2019_MI and Cho2017 stay the datasets of the earlier sections, and their tables do not change (see "How the tables were produced"). Code: `scripts/sweeps/datasets.py` (the subsets), `scripts/sweeps/select_channels.py` (the covariances of a subset and the exclusion report), `scripts/sweeps/sensorimotor20_summary.py` (the merged tables), `scripts/sweeps/sensorimotor20_figures.py` (figures 33 to 36). The tasks are the modules of jobs 2, 19, 20 and 21 with the dataset of the job.

Electrodes. The 20 electrodes of the 20-channel view of Lee2019_MI ("KU") in Ju et al., "Deep Geodesic Canonical Correlation Analysis for Covariance-Based Neuroimaging Data", ICLR 2024, appendix J.3.1: FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4, CP6. The paper writes the list as "FC-5/3/1/2/4/6, C-5/3/1/z/2/4/5, and CP-5/3/1/z/2/4/6" (also in the caption of its figure 7). C5 appears twice in the C row, and the list has 20 electrodes only with C6, so the last electrode of the row is read as C6. Lee2019_MI and Cho2017 have the 20 names, so the same list is used for both datasets. The 10 motor electrodes of section 18 are in the list, so the uniform motor share (10 / number of electrodes) is 0.5 with 20 electrodes, against 0.161 and 0.156 with all the electrodes.

Covariances. The covariances are the sample covariances (estimator `scm` of `compute_covariances`) of signals that are not re-referenced, after the same 7-35 Hz filter of each electrode. An entry of a sample covariance depends only on the signals of its two electrodes, so the covariance of the 20 electrodes is the principal submatrix of the covariance of all the electrodes. `select_channels` extracts these submatrices from the covariance files of batches 11 and 12, without a new download. Check: subject 1 of each dataset was downloaded again and its 20-electrode covariances computed from the epochs (`prepare_covariances` with the subset); the covariances are identical to the submatrices for Lee2019_MI (400 trials, largest difference 0) and equal to 1.7e-15 relative difference for Cho2017 (200 trials, largest absolute difference 1.0e-10 µV²).

Exclusions. The rule of section 21 (at least one trial with a flat electrode, variance below 1e-6 µV²) is evaluated again on the 20 electrodes. The 6 subjects that batch 11 excluded from Lee2019_MI had their flat electrodes outside the 20 electrodes (TP10 for subject 27, TP9 for subjects 12 and 30, F9 for subject 50, FT9 and FTT10h for subject 51, AF7 for subject 48; section 21 and the diagnosis job of batch 11). Subjects 12 and 48 have subject files of batch 11 with 62 electrodes, so their covariances are submatrices. The preparation of batch 11 stopped for subjects 27, 30, 50 and 51, so their 20-electrode covariances are computed from the raw files of batch 11, which are still on the cluster. No trial of the 54 subjects of Lee2019_MI and of the 52 subjects of Cho2017 has a flat electrode among the 20 electrodes, so no subject is excluded: the smallest eigenvalue of a trial covariance is 0.051 µV² for Lee2019_MI (0.066 to 0.086 µV² for the 6 subjects excluded in batch 11) and 48 µV² for Cho2017. So the Lee2019_MI subset has 54 subjects, 6 more than batch 11, and the results are also given on the 48 subjects of batch 11. Tables `lee2019_mi_sensorimotor20_subjects.csv` and `cho2017_sensorimotor20_subjects.csv` (written by `select_channels --report` from the subject files, not by the merge): for each subject, the trials, the trials with a flat electrode among the 20 electrodes, the smallest eigenvalue of a trial covariance, the median electrode variance, the exclusion by the rule, the exclusion in batch 11 or 12, and the origin of the covariances (submatrix of a file, or computed from the epochs).

Datasets of the jobs (`scripts/sweeps/datasets.py`): `Lee2019_MI-sensorimotor20` (the subjects that pass the rule on the 20 electrodes), `Lee2019_MI-sensorimotor20-batch-11-subjects` (the same electrodes, the 48 subjects of batch 11 only) and `Cho2017-sensorimotor20`. The cross-subject models of the causal alignment train on every other subject of the covariance file. The second Lee2019_MI dataset has only the 48 subjects of batch 11, so its cross-subject models train on the same 47 subjects as in batch 11, and only the number of electrodes changes.

Jobs (grids in "Seeds and splits"), with the protocols, splits, network seeds and trials of batches 11 and 12, unchanged:

- `lee2019-mi-sensorimotor20-spdnet-cross-validation`, `cho2017-sensorimotor20-spdnet-cross-validation`: the 3-fold cross-validation of section 21 (5 network seeds), MDM and SPDNet. The SPDNet reduces the dimension from 20 to 16 (BiMap), against 62 or 64 to 16.
- `cho2017-spdnet-cross-validation`: the same protocol on Cho2017 with its 64 electrodes. Batch 12 did not run it, and it is the reference of the paired comparison on Cho2017.
- `lee2019-mi-sensorimotor20-causal-alignment`, `lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment`: the causal alignment of section 21 (5 models, 3 network seeds).
- `lee2019-mi-sensorimotor20-mdm-electrode-maps`, `lee2019-mi-sensorimotor20-spdnet-electrode-maps`, `cho2017-sensorimotor20-mdm-electrode-maps`, `cho2017-sensorimotor20-spdnet-electrode-maps`: the electrode maps and rank-one counterfactuals of section 22.

Paired comparisons. For each subject, a measure with the 20 electrodes minus the same measure with all the electrodes of the dataset (`sensorimotor20_montage_comparisons.csv`). Lee2019_MI: the 48 subjects of batch 11, and for the causal alignment the dataset `Lee2019_MI-sensorimotor20-batch-11-subjects`. Cho2017: the 52 subjects. The mean difference over the subjects, its standard error, the 95 % Student interval, the subjects above and below 0, and the two-sided p-value of the paired t test with a Holm correction inside each dataset and family. The measures and the families were fixed in the code (commit `a7ffe92`) before any result of batch 13:

- family `montage`, the three questions: the MDM and the SPDNet accuracy of the cross-validation (question 1, both datasets); for Lee2019_MI, the SPDNet balanced accuracy of the rotated model minus the recentred model, with the offline and with the incremental alignment (question 2); the subject median of the ratio "flip distance of the gradient axis / flip distance of the full gradient" of the MDM and of the SPDNet (question 3, both datasets). 6 comparisons on Lee2019_MI, 4 on Cho2017;
- family `montage_other`: the same rotated minus recentred difference for the MDM (Lee2019_MI), the flip share of the gradient axis and the test accuracy of the 80/20 splits, for each model;
- family `subset_against_zero`: for Lee2019_MI, the rotated minus recentred difference with the 20 electrodes against 0 (SPDNet and MDM, offline and incremental).

The comparisons of the pattern and the filter are the comparisons of section 22 (family `pattern_location`, 8 per dataset, and `laterality`, 2 per dataset), computed for the 20-electrode datasets in `sensorimotor20_electrode_maps_comparisons.csv`.

### Readings fixed before the results

This subsection was written and committed (commit `baedc53`) after the preparation of the covariances and before the task jobs ran. No 20-electrode result existed at this commit, and the text of the four readings has not changed since. Before this commit, readings 2 and 3 were compared with the tables of sections 21 and 22 (all the electrodes) to give their reference values. A difference "is shown" when its Holm-corrected p-value is below 0.05; otherwise it is "not shown", which does not show that the two values are equal.

1. **MDM and number of electrodes.** If the MDM accuracy is higher with the 20 electrodes on a dataset (difference above 0, shown), the 62 or 64 electrodes without selection are shown as one cause of the low MDM accuracy on this dataset. The part of the SPDNet minus MDM gap that the subset removes, (gap with all the electrodes − gap with 20) / gap with all the electrodes, is given without an interval. If the difference is not shown, this cause is not shown; if it is below 0, the subset lowers the MDM. The SPDNet difference has no expected sign: the BiMap layer learns its own projection of the electrodes. A higher MDM with 20 electrodes does not separate the number of electrodes from their position: the 20 electrodes are a selection of the electrodes above the motor cortex.
2. **Procrustes rotation in dimension 20.** The rotation "recovers" if, for the SPDNet with the 20 electrodes, the rotated minus recentred difference is not shown below 0 (family `subset_against_zero`) and the change of this difference from 62 to 20 electrodes is shown above 0 (family `montage`), with the offline and with the incremental alignment. If the change is shown above 0 but the difference with 20 electrodes stays shown below 0, the recovery is partial. If the change is not shown, an effect of the dimension is not shown. The number of `rotated` tasks that log "Convergence not reached" is given for both numbers of electrodes, without a test. A recovery shows that the subset helps the rotation; it does not separate the dimension from the removal of the electrodes that do not see the motor cortex.
3. **Cost of the rank one and dimension.** The cost grows with the dimension inside a dataset if the median ratio is lower with the 20 electrodes (difference below 0, shown). The reading is made for each model and dataset; "for both datasets" needs the result on both. If the differences are not shown, an effect of the dimension is not shown. Limits fixed before the results: the correctly classified test trials, the budget (the distance to the opposite MDM centre) and the trained networks change with the electrodes, so the trials of the two medians are not the same.
4. **Pattern and filter.** The comparisons of section 22 are computed for the 20 electrodes. With 20 electrodes, half of the montage is motor electrodes, so the motor share has less room to differ between the pattern and the filter; the share of C3 and C4 (uniform share 0.1) is the more selective measure. The result is compared with section 22 (filter at least as high as the pattern in 5 of 6 pairs) by the signs and the intervals of the differences. "With a better MDM" holds only if reading 1 shows a higher MDM.

The other results of the 20-electrode datasets (cross-validation of all the kept subjects, causal alignment with the non-inferiority test of section 21, rank-one summary, electrode maps) are reported as in sections 21 and 22, without a comparison with all the electrodes.

### Results, question 1: MDM and number of electrodes

3-fold cross-validation, mean over the subjects (`<prefix>_spdnet_cross_validation_summary.csv`) and paired difference "20 electrodes minus all the electrodes" (`sensorimotor20_montage_comparisons.csv`, family `montage`, Holm inside the dataset):

| Dataset, model | Subjects | All electrodes | 20 electrodes | 20 minus all (95 % interval) | Subjects above / below | Holm p |
|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | 48 | 57.4 % | 65.1 % | +7.7 points (+4.9 to +10.5) | 40 / 8 | 6e-6 |
| Lee2019_MI, SPDNet | 48 | 75.7 % | 75.9 % | +0.2 points (-1.8 to +2.2) | | 0.83 |
| Cho2017, MDM | 52 | 57.1 % | 60.9 % | +3.8 points (+1.5 to +6.1) | 40 / 12 | 0.004 |
| Cho2017, SPDNet | 52 | 66.6 % | 65.6 % | -1.0 points (-3.5 to +1.5) | | 0.42 |

The Cho2017 row with all the electrodes comes from the new job `cho2017-spdnet-cross-validation` (64 electrodes). The test accuracy of the 80/20 splits of the electrode map jobs gives the same signs (family `montage_other`): MDM +6.3 points (+4.0 to +8.7; Holm p 1e-5) on Lee2019_MI and +2.4 points (+0.2 to +4.7; Holm p 0.10) on Cho2017, SPDNet -0.2 and -1.1 points.

- **The MDM is more accurate with the 20 electrodes on both datasets (shown).** So the 62 and 64 electrodes without selection are one cause of the low MDM accuracy (reading 1). The 20 electrodes are the electrodes above the motor cortex, so the result does not separate the number of electrodes from their position.
- **The subset removes about 41 % (Lee2019_MI) and 50 % (Cho2017) of the SPDNet minus MDM gap.** The gap goes from 18.3 to 10.8 points on Lee2019_MI (48 subjects) and from 9.5 to 4.7 points on Cho2017. The gap stays above 0: on all 54 subjects of the Lee2019_MI subset, +10.8 points (+8.7 to +12.9), 54 subjects of 54 above; on Cho2017, +4.7 points (+3.4 to +6.0), 45 of 52 above.
- **The MDM stays near chance for many subjects.** With the 20 electrodes, 32 of the 54 Lee2019_MI subjects (median 57.6 %) and 26 of the 52 Cho2017 subjects are below 60 %.
- **No change of the SPDNet is shown.** The intervals do not exclude a change of about 2 points in either direction on Lee2019_MI (-1.8 to +2.2) and a loss of 3.5 points on Cho2017 (-3.5 to +1.5).

### Results, question 2: Procrustes rotation in dimension 20

SPDNet balanced accuracy of the `rotated` cross-subject model minus the `recentred` model (session 2 of each left-out subject, mean of the 3 network seeds), on the 48 subjects of batch 11; the cross-subject models train on the same 47 other subjects with 62 and with 20 electrodes:

| Classifier, alignment | 62 electrodes | 20 electrodes (95 % interval; subjects above / below; Holm p against 0) | Change from 62 to 20 (95 % interval; Holm p) |
|---|---|---|---|
| SPDNet, offline | -11.2 points | -7.8 (-10.0 to -5.7; 5 / 42; 8e-9) | +3.4 (+1.4 to +5.3; 0.004) |
| SPDNet, incremental | -10.7 points | -7.8 (-9.8 to -5.8; 4 / 44; 2e-9) | +2.9 (+0.6 to +5.2; 0.027) |
| MDM, offline | +0.7 points | -0.7 (-2.4 to +1.0; 0.63) | -1.4 (-3.8 to +0.9; 0.88) |
| MDM, incremental | +0.6 points | -0.9 (-2.7 to +0.9; 0.63) | -1.5 (-3.9 to +0.9; 0.88) |

The change of the SPDNet is in family `montage`, the MDM change in `montage_other`, and the differences against 0 in `subset_against_zero` (Holm over the four rows of this family). With all 54 subjects of the subset (the cross-subject models train on 53 other subjects), the SPDNet difference is -7.1 points (-9.0 to -5.1; 7 / 46) with the incremental alignment and -7.1 points offline (from `lee2019_mi_sensorimotor20_causal_alignment_runs.csv.gz`), and the MDM difference is -0.6 points (-2.2 to +1.0).

- **The recovery of the SPDNet is partial (reading 2).** The loss of the rotation against the recentring is about 3 points smaller with the 20 electrodes (shown for both alignments); both models change (offline, 48 subjects: the recentred SPDNet goes from 77.1 % to 75.7 % and the rotated SPDNet from 65.9 % to 67.8 %, not tested), but the rotated SPDNet stays about 7.8 points below the recentred SPDNet (shown). With 20 electrodes, the rotated SPDNet (67.8 %, incremental) is also below the within-subject recentred SPDNet (73.1 %, -5.3 points, Holm p 1e-4) and no difference is shown with the within-subject SPDNet without alignment (67.1 %).
- Both models of the difference change. Offline, on the 48 subjects, the recentred SPDNet goes from 77.1 % to 75.7 % and the rotated SPDNet from 65.9 % to 67.8 % (computed after the results, without a test).
- **The warning of the optimisation does not change.** "Convergence not reached" is logged by every `rotated` task with 20 electrodes (144 of 144 tasks of `lee2019-mi-sensorimotor20-batch-11-subjects-causal-alignment`, 162 of 162 tasks of `lee2019-mi-sensorimotor20-causal-alignment`, twice per task), as with 62 electrodes (144 of 144 tasks of batch 11). So this warning alone does not explain the loss, and the data do not show whether the rotation reaches its optimum.
- **For the MDM, no effect of the rotation and no change is shown,** as with 62 electrodes.
- The subset changes the dimension and removes the electrodes that do not see the motor cortex at the same time, so the result does not separate these two causes (section 24 tests a control montage).

Causal alignment with the 20 electrodes (`lee2019_mi_sensorimotor20_causal_alignment_comparisons.csv`, the test of section 21 with a margin of 1 point): the incremental alignment is not worse than the offline alignment by more than 1 point (non-inferiority shown at the threshold 0.025 of section 21, Holm p 0.015 at most) for every model except the within-subject recentred MDM, on the 54 and on the 48 subjects (-0.6 points, -1.2 to -0.1, Holm p 0.12, and -0.9 points, -1.4 to -0.4, Holm p 0.34). On the 48 subjects, this MDM loses with the incremental alignment (difference below 0, Holm p 0.001). With all the electrodes (section 21), the non-inferiority was shown for 3 of the 6 models. This comparison between the two numbers of electrodes is not a paired test. The recentring gains +4.3 points (SPDNet) and +6.1 points (MDM) against the raw cross-subject model with the incremental alignment (54 subjects, Holm p below 1e-4).

### Results, question 3: cost of the rank one and dimension

Gradient axis (method 1), pooled over the trials of the 20-electrode datasets (`sensorimotor20_rank_one_summary.csv`), with the values of section 22 for all the electrodes:

| Dataset, model | Trials | Flips | Flip share, subject mean (95 % interval) | Lowest subject flip share | Median distance / reference | Median distance / budget | Median distance / full gradient (q1-q3), 20 electrodes | Same, all electrodes (section 22) |
|---|---|---|---|---|---|---|---|---|
| Lee2019_MI (54 subjects), MDM | 28474 | 94.3 % | 94.0 % (90.5-97.5) | 30.5 % | 0.508 | 0.314 | 1.62 (1.46-1.89) | 2.22 (1.86-2.75) |
| Lee2019_MI (54 subjects), SPDNet | 48249 | 100 % | 100 % | 100 % | | 0.146 | 1.84 (1.71-2.05) | 1.91 (1.75-2.12) |
| Cho2017, MDM | 13030 | 98.6 % | 98.5 % (97.5-99.5) | 79.9 % | 0.439 | 0.240 | 1.78 (1.61-1.99) | 2.89 (2.48-3.28) |
| Cho2017, SPDNet | 20764 | 100 % | 100 % | 100 % | | 0.140 | 2.02 (1.85-2.17) | 2.10 (1.93-2.26) |

Paired over the subjects (subject median of the ratio to the full gradient, family `montage`):

| Dataset, model | Subjects | All electrodes | 20 electrodes | 20 minus all (95 % interval) | Subjects above / below | Holm p |
|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | 48 | 2.45 | 1.72 | -0.72 (-0.83 to -0.62) | 0 / 48 | 2e-17 |
| Lee2019_MI, SPDNet | 48 | 1.97 | 1.89 | -0.08 (-0.13 to -0.03) | 19 / 29 | 0.009 |
| Cho2017, MDM | 52 | 2.94 | 1.82 | -1.12 (-1.25 to -0.99) | 1 / 51 | 1e-22 |
| Cho2017, SPDNet | 52 | 2.11 | 2.02 | -0.08 (-0.13 to -0.04) | 14 / 38 | 0.0009 |

(Means of the subject medians, so the values differ from the pooled medians of the first table.)

- **Inside each dataset, the rank-one constraint costs less with 20 electrodes than with 62 or 64, for both models (shown, reading 3).** For the MDM, the change is large (about -0.7 and -1.1) and goes in the same direction for 48 of 48 and 51 of 52 subjects. For the SPDNet, the change is small (-0.08 on both datasets). Descriptive only: with 20 electrodes, the MDM medians pooled over the trials (1.62 and 1.78) are near the BNCI2014_001 value with 22 electrodes (1.68). These medians use different trials and datasets and are not tested. For the SPDNet, the values with all the electrodes (1.91 and 2.10) were already near BNCI2014_001 (1.94).
- The two medians do not use the same trials: the correctly classified test trials, the budget and the trained networks change with the electrodes. For the Lee2019_MI MDM, the flip share of the gradient axis also changes (89.8 % to 94.0 % of the trials, +4.2 points, +1.5 to +6.9, Holm p 0.017, family `montage_other`), so the ratio uses more trials with 20 electrodes. On Cho2017, no change of the MDM flip share is shown (98.9 % to 98.5 %). The SPDNet flips 100 % of the trials in both cases.
- The 20 electrodes change the dimension and the electrodes at the same time. The result shows that the cost depends on the montage inside a dataset; it does not separate the dimension from the position of the electrodes (section 24 tests a control montage).

### Results, pattern and filter

Pattern maps of method 1 with the 20 electrodes (`sensorimotor20_electrode_maps_subjects.csv`, `sensorimotor20_electrode_maps_comparisons.csv`), mean over the subjects of the subject energy shares (uniform motor share 0.5, uniform C3-C4 share 0.1):

| Dataset, model | Subjects | Motor share: pattern / filter / random | Pattern minus random, motor share (95 % interval; Holm p) | Pattern minus filter, motor share (95 % interval; Holm p) | Pattern minus filter, C3-C4 share (95 % interval; Holm p) | Right minus left, pattern (95 % interval; Holm p) |
|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | 54 | 0.603 / 0.622 / 0.498 | +0.105 (+0.075 to +0.135; 3e-8) | -0.019 (-0.057 to +0.018; 0.53) | -0.119 (-0.164 to -0.074; 1e-5) | +0.081 (-0.037 to +0.198; 0.17) |
| Lee2019_MI, SPDNet | 54 | 0.567 / 0.584 / 0.500 | +0.068 (+0.038 to +0.097; 1e-4) | -0.017 (-0.048 to +0.013; 0.53) | -0.084 (-0.118 to -0.050; 4e-5) | +0.100 (+0.004 to +0.197; 0.084) |
| Cho2017, MDM | 52 | 0.533 / 0.524 / 0.506 | +0.027 (-0.000 to +0.054; 0.22) | +0.010 (-0.026 to +0.045; 0.93) | -0.077 (-0.115 to -0.038; 0.002) | +0.044 (-0.026 to +0.114; 0.21) |
| Cho2017, SPDNet | 52 | 0.520 / 0.554 / 0.507 | +0.013 (-0.015 to +0.042; 0.93) | -0.034 (-0.058 to -0.011; 0.031) | -0.057 (-0.086 to -0.029; 0.002) | +0.103 (+0.046 to +0.160; 0.001) |

On the 48 subjects of batch 11, the Lee2019_MI values are near: pattern minus filter -0.018 (MDM, Holm p 0.38) and -0.026 (SPDNet, 0.24) for the motor share, -0.120 and -0.092 (Holm p 5e-5) for the C3-C4 share. Pooled over the trials, the first electrodes of the pattern energy are C4, CP4, C3 (Lee2019_MI MDM), C4, CP4, CP6 (Lee2019_MI SPDNet, C3 at rank 5), CP4, C4, CP2 (Cho2017 MDM, C3 at rank 4) and C4, CP4, CP2 (Cho2017 SPDNet, C3 at rank 14); C4 is the first electrode of the four filter maps. The random patterns put their energy first on FC6 (Lee2019_MI) and CP2 (Cho2017).

- **The pattern is still not more concentrated than the filter (reading 4).** For the motor share, the point estimate of the filter is at least as high as the pattern in 3 of 4 pairs, and the difference is shown only for the Cho2017 SPDNet (filter higher). For the C3-C4 share, the filter is higher than the pattern for both models and both datasets (shown). Section 22 had the filter at least as high in 5 of 6 pairs. So the better MDM of reading 1 does not make the pattern more concentrated on the motor electrodes than the filter, with this measure.
- On Cho2017, the SPDNet pattern had a higher motor share than the filter with 64 electrodes (+0.024, Holm p 0.013, section 22) and has a lower one with 20 electrodes (-0.034, Holm p 0.031). The sign of this difference depends on the montage.
- **The pattern is more concentrated than the random patterns on Lee2019_MI (both models, shown), with the correction of section 22.** On Cho2017, this is not shown for the motor share. For the C3-C4 share, it is shown for the MDM (+0.025, +0.007 to +0.042, Holm p 0.033) and not for the SPDNet, as with all the electrodes. Half of the 20 electrodes are motor electrodes, so these differences have less room than in section 22.
- The pattern energy is more consistent between the trials of a subject than the filter energy (median explained share 0.77 to 0.87 for the pattern, 0.59 to 0.76 for the filter).

Figures: `figures/33-sous-ensemble-20-precision.png` (cross-validation accuracy of each subject, all electrodes against 20), `figures/34-sous-ensemble-20-procrustes.png` (rotated minus recentred of each subject, 62 against 20 electrodes), `figures/35-sous-ensemble-20-cout-rang-un.png` (subject median of the ratio to the full gradient), `figures/36-sous-ensemble-20-motif-filtre.png` (pattern minus filter of each subject, four montages).

### Limits

- The subset changes the number of electrodes and keeps only the electrodes above the motor cortex. No result of this section separates the dimension from the position of the electrodes. Section 24 computes a control montage of 20 electrodes away from the motor cortex (batch 14).
- The list of electrodes comes from one paper and has a probable typing error (the second C5 is read as C6). The list was not selected on these data.
- The covariances are submatrices of signals that are not re-referenced. Another reference (for example the common average of the 20 electrodes) is not a submatrix and can change all the results.
- Lee2019_MI has 54 subjects with 20 electrodes and 48 with 62. The paired comparisons use the 48 subjects of batch 11; the results of the 6 other subjects are in the tables of the 54-subject dataset only.
- The Procrustes result is for the rotation of pyRiemann with the Euclidean distance between class means, as in sections 10 and 21. The rotation with the AIRM distance (section 15) is not computed on Lee2019_MI.
- The paired comparisons, the families and the Holm correction were fixed before the results, but the Holm correction is inside each dataset and family, not across the datasets. Some numbers of this section were computed after the results (the part of the gap, the counts of the warnings, the 54-subject causal alignment values).

## 24. Control montage of 20 electrodes away from the motor cortex (`*_control20_*`, `control20_*`)

Question. Section 23 changed the number of electrodes (62 or 64 to 20) and kept only the electrodes above the motor cortex, so its effects do not separate the number of electrodes (the dimension of the covariances) from their position. Batch 14 computes the same protocols again with a control montage: 20 other electrodes of the same recordings, away from the motor cortex. The dimension is the same as in section 23 and only the position of the electrodes changes. For each measure, the three montages of the same subjects are compared: all the electrodes, the 20 sensorimotor electrodes of section 23 and the 20 control electrodes.

Electrodes. The control montage (`CONTROL20` in `scripts/sweeps/datasets.py`) has 20 electrodes: Fp1, Fp2, AF7, AF3, AF4, AF8, F7, Fz, F8, P7, P1, Pz, P2, P8, PO3, POz, PO4, O1, Oz, O2. It has 8 left-right pairs and 4 midline electrodes, and no electrode of the rows FC, C and CP.

Rule. The list comes from a fixed rule on the electrode names and the template head positions (`scripts/sweeps/control_montage.py`), not from the EEG data or a result. The rule and the list were written and committed before the preparation of the covariances of batch 14. Before this commit, one value of the EEG data was read: subject 48 of Lee2019_MI has one trial with a flat AF7, a fact already given in section 23. It did not change the rule:

1. The candidates are the electrodes of the rows Fp, AF, F, P, PO and O that Lee2019_MI and Cho2017 both have: 24 electrodes. The rows FC, C and CP hold the sensorimotor electrodes. The rows FT, T and TP (T7, T8, TP7, TP8, and the half positions of Lee2019_MI such as FTT9h) are next to the C and CP rows, so they are not candidates. Electrodes of one dataset only (for example Iz, F9 or PO9) are not candidates.
2. The distance of a candidate is the Euclidean distance between its position and the position of the nearest of the 20 sensorimotor electrodes, in the template montage `colin27_1020` of MNE 1.13.2 (the same positions as the deprecated `standard_1020`).
3. The control montage keeps the 20 candidates with the largest distance.

The rule removes F3 (34.7 mm from FC3), P3 (34.9 mm from CP3), P4 (34.9 mm from CP4) and F4 (35.6 mm from FC4). The kept electrodes nearest to the sensorimotor electrodes are P2 (36.8 mm from CP2), P1 (37.5 mm from CP1) and Pz (37.7 mm from CPz), then P7, F7, F8 and P8 (43.5 to 44.4 mm), and Fz (48.7 mm). The other 12 electrodes are at 65 mm or more. The removed electrodes are two left-right pairs, so the montage stays symmetric without a separate symmetry rule. `python -m scripts.sweeps.control_montage` prints the distances.

Decisions and limits of the montage, stated before the results:

- The temporal electrodes T7, T8, TP7 and TP8 are at 38.4 to 38.8 mm from C5, C6, CP5 and CP6, the same distance as P1, Pz and P2. They are excluded by the row rule, not by the distance.
- The montage is away from the motor cortex, but not free of sensorimotor activity. P1, Pz and P2 are the direct neighbours of CP1, CPz and CP2 in the 10-10 grid, and the parietal electrodes can record a part of the sensorimotor rhythms. The signals are not re-referenced, and volume conduction spreads the activity of the motor cortex to all the electrodes. So a small effect of the position can stay hidden.
- The frontal electrodes (Fp, AF) record eye movements and blinks, and the occipital electrodes (O, PO) record the visual alpha rhythm. A difference between the control montage and the sensorimotor montage can come from these signals, not only from the absence of the motor cortex.
- The four electrodes that the rule removes are between 34.7 and 35.6 mm, and P2 is at 36.8 mm. A small change of the template positions could change the last electrodes of the list. The list is fixed by the rule above and is not changed after this commit.

Covariances. As in section 23, the covariances of the 20 control electrodes are the principal submatrices of the sample covariances of all the electrodes (estimator `scm`, signals not re-referenced, 7-35 Hz). `select_channels` extracts them from the covariance file of batch 11 (48 subjects), the subject files of subjects 12 and 48 of batch 11 and the covariance file of batch 12 (52 Cho2017 subjects). Subjects 27, 30, 50 and 51 of Lee2019_MI have no covariance file with all the electrodes, so their 20-electrode covariances are computed from the raw files of batch 11 (`prepare_covariances` with the subset). Section 23 verified the submatrix rule against covariances computed again from the epochs, so this check is not repeated.

Exclusions. The flat electrode rule of section 21 (at least one trial with an electrode variance below 1e-6 µV²) is evaluated on the 20 control electrodes (`lee2019_mi_control20_subjects.csv`, `cho2017_control20_subjects.csv`, written by `select_channels --report`). It excludes one subject: subject 48 of Lee2019_MI, which has one trial of 400 with a flat AF7 (smallest eigenvalue 2.3e-9 µV²). Batch 11 also excluded subject 48 for this trial. The flat electrodes of the 5 other subjects excluded in batch 11 (TP9, TP10, F9, FT9, FTT10h) are not in the control montage, and no trial of these subjects has a flat control electrode (smallest eigenvalue 0.067 to 0.144 µV²). The smallest eigenvalue of a trial covariance is 0.055 µV² over the 53 kept Lee2019_MI subjects and 18.7 µV² over the 52 Cho2017 subjects. So `Lee2019_MI-control20` has 53 subjects, and the 48 subjects of batch 11 all pass the rule: the paired comparisons use the same subjects as in section 23 (48 Lee2019_MI subjects, 52 Cho2017 subjects).

Datasets of the jobs (`scripts/sweeps/datasets.py`): `Lee2019_MI-control20` (53 subjects), `Lee2019_MI-control20-batch-11-subjects` (the 48 subjects of batch 11; its cross-subject models train on the same 47 other subjects as in batches 11 and 13) and `Cho2017-control20` (52 subjects).

Jobs, with the protocols, splits, network seeds and trials of batch 13, unchanged:

- `lee2019-mi-control20-spdnet-cross-validation`, `cho2017-control20-spdnet-cross-validation`: the 3-fold cross-validation of section 21 (5 network seeds), MDM and SPDNet. The SPDNet reduces the dimension from 20 to 16, as in section 23.
- `lee2019-mi-control20-batch-11-subjects-causal-alignment`: the causal alignment of section 21 (5 models, 3 network seeds), on the 48 subjects of batch 11 only. Batch 13 also ran the alignment on all the kept subjects; batch 14 does not.
- `lee2019-mi-control20-mdm-electrode-maps`, `lee2019-mi-control20-spdnet-electrode-maps`, `cho2017-control20-mdm-electrode-maps`, `cho2017-control20-spdnet-electrode-maps`: the modules of section 22, for the rank-one counterfactuals of the gradient axis and the full gradient. The tasks also write the electrode maps, but the merge does not summarise them: the control montage has no motor electrode, so the energy shares of section 22 have no meaning here.

Paired comparisons (`control20_montage_comparisons.csv`, `scripts/sweeps/control20_summary.py`). For each dataset and measure, all the comparisons use the same subjects: the subjects that have the measure with each montage, and for Lee2019_MI only the 48 subjects of batch 11 (for the causal alignment, the three datasets whose cross-subject models train on the same 47 other subjects). The mean difference over the subjects, its standard error, the 95 % Student interval, the subjects above and below 0, and the two-sided p-value of the paired t test with a Holm correction inside each dataset and family. The measures and the families are fixed in the code before the jobs run:

- family `control_montage`, the primary measures, each with two comparisons: control20 minus all the electrodes, and control20 minus sensorimotor20. The primary measures are the measures of the family `montage` of section 23: the MDM and the SPDNet accuracy of the cross-validation (both datasets); for Lee2019_MI, the SPDNet balanced accuracy of the rotated model minus the recentred model, offline and incremental; the subject median of the ratio "flip distance of the gradient axis / flip distance of the full gradient" of the MDM and of the SPDNet (both datasets). 12 comparisons on Lee2019_MI, 8 on Cho2017;
- family `control_montage_other`: the same two comparisons for the measures of the family `montage_other` of section 23 (MDM rotated minus recentred, flip share of the gradient axis, test accuracy of the 80/20 splits);
- family `sensorimotor_same_subjects`: sensorimotor20 minus all the electrodes for the primary measures, on the same subjects as the two other comparisons. With the same subjects, measures and family size as section 23, it is expected to give the values of section 23 again; the results below check it;
- family `control_against_zero`: for Lee2019_MI, the rotated minus recentred difference with the control montage against 0 (SPDNet and MDM, offline and incremental).

`control20_readings.csv` applies the rule of the readings below to the three differences of each primary measure.

### Readings fixed before the results

This subsection was written and committed (commit `8d8e7df`) before the task jobs of batch 14 ran, after the preparation of the covariances (which gives the exclusions above and no accuracy or distance). A difference "is shown" when its Holm-corrected p-value is below 0.05 in its family; otherwise it is "not shown", which does not show that the two values are equal.

For each dataset and primary measure, three differences are read: S, sensorimotor20 minus all the electrodes (family `sensorimotor_same_subjects`); C, control20 minus all the electrodes; and B, control20 minus sensorimotor20 (both in family `control_montage`). The sign of a difference is counted only when it is shown.

1. **No effect to separate.** If S is not shown, the sensorimotor montage has no shown effect on this measure, and the control montage cannot separate its causes. C and B are reported, without a reading on the dimension or the position.
2. **Dimension.** If C is shown with the sign of S, and B is not shown with the opposite sign, the control montage moves like the sensorimotor montage against all the electrodes. The effect follows the number of electrodes (the dimension), not their position above the motor cortex. A B shown with the sign of S means that the control montage moves more than the sensorimotor montage; the reading stays "dimension".
3. **Position.** If C is not shown or is shown with the opposite sign of S, and B is shown with the opposite sign of S, the control montage does not move like the sensorimotor montage. The effect follows the position of the electrodes.
4. **Intermediate.** If C is shown with the sign of S and B is shown with the opposite sign of S, the control montage moves in the same direction, but less than the sensorimotor montage. Both the dimension and the position contribute. The ratio C / S is given without an interval.
5. **Not shown.** In the other cases (for example C and B both not shown), neither reading is shown. This is reported as "not shown", not as "equal".

Questions of section 23 and their reading:

- MDM accuracy (question 1 of section 23): if the reading is "dimension", the low MDM accuracy with 62 or 64 electrodes comes from the number of electrodes, and a selection at other positions helps the MDM as much. If it is "position", it comes from the electrodes above the motor cortex.
- SPDNet accuracy: section 23 did not show an effect (S not shown), so reading 1 applies if S stays not shown on the same subjects.
- Procrustes rotation (question 2): only the SPDNet rows are read. The rotated minus recentred difference with the control montage against 0 (family `control_against_zero`) is also reported.
- Cost of the rank one (question 3): the subject medians of the ratio use different trials in the three montages. The correctly classified test trials, the budget (distance to the opposite MDM centre) and the trained networks change with the electrodes. If the control montage classifies fewer trials correctly, its medians use fewer trials. The flip share of the gradient axis (family `control_montage_other`) is reported with the ratio.

Limits fixed before the results: the control montage has frontal electrodes, which record eye artefacts, and occipital electrodes, which record the visual alpha rhythm; a difference between the two montages of 20 electrodes can come from these signals. A result "position" shows that the position matters for this measure; it does not show which property of the sensorimotor electrodes matters. The accuracies with the control montage can be near chance, and a model near chance can give rank-one ratios that are not comparable with the other montages.

### Results, check of the same subjects

The family `sensorimotor_same_subjects` gives the values of section 23 again: for example, the MDM accuracy with the sensorimotor montage minus all the electrodes is +7.7 points (+4.9 to +10.5, Holm p 6e-6) on Lee2019_MI and +3.8 points (+1.5 to +6.1, Holm p 0.004) on Cho2017, and the SPDNet rotated minus recentred change is +3.4 points (offline, Holm p 0.004) and +2.9 points (incremental, Holm p 0.027). So the three montages are compared on the subjects of section 23. Each value below is a mean over these subjects (48 Lee2019_MI, 52 Cho2017).

### Results, cross-validation accuracy

3-fold cross-validation, mean over the subjects (`<prefix>_spdnet_cross_validation_subjects.csv`), and the two paired differences of the control montage (`control20_montage_comparisons.csv`, family `control_montage`):

| Dataset, model | All electrodes | 20 sensorimotor | 20 control | Control minus all (95 % interval; Holm p) | Control minus sensorimotor (95 % interval; Holm p) | Reading |
|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | 57.4 % | 65.1 % | 57.5 % | +0.0 points (-1.5 to +1.6; 0.97) | -7.7 points (-11.1 to -4.3; 3e-4) | position |
| Lee2019_MI, SPDNet | 75.7 % | 75.9 % | 70.2 % | -5.5 points (-7.8 to -3.2; 2e-4) | -5.7 points (-9.0 to -2.4; 0.007) | no effect to separate |
| Cho2017, MDM | 57.1 % | 60.9 % | 56.4 % | -0.7 points (-2.6 to +1.1; 1.0) | -4.5 points (-7.8 to -1.3; 0.044) | position |
| Cho2017, SPDNet | 66.6 % | 65.6 % | 63.4 % | -3.2 points (-4.9 to -1.6; 0.002) | -2.2 points (-5.4 to +1.0; 0.68) | no effect to separate |

The test accuracy of the 80/20 splits gives the same pattern (family `control_montage_other`): MDM, control minus sensorimotor -7.7 points (Holm p 2e-4) on Lee2019_MI and -3.2 points (Holm p 0.15) on Cho2017, control minus all -1.3 and -0.8 points (not shown); SPDNet, control minus all -6.1 points (Holm p 8e-6) and -2.6 points (Holm p 0.017).

- **MDM: the gain of the sensorimotor montage follows the position of the electrodes (reading 3, both datasets).** With 20 control electrodes, no difference of the MDM accuracy with all the electrodes is shown (the interval excludes a gain of more than 1.6 points on Lee2019_MI and 1.1 points on Cho2017), and the MDM is less accurate than with the 20 sensorimotor electrodes (shown). On Cho2017, the Holm p-value of this last difference is 0.044, near the threshold, and the 80/20 splits do not show it (-3.2 points, Holm p 0.15): on Cho2017 the reading rests on one protocol. So the low MDM accuracy with 62 or 64 electrodes does not come from the number of electrodes alone: 20 electrodes away from the motor cortex do not help the MDM.
- **SPDNet: the control montage lowers the accuracy (shown on both datasets against all the electrodes, and on Lee2019_MI against the sensorimotor montage).** Section 23 did not show an effect of the sensorimotor montage on the SPDNet, so the rule gives no reading on the dimension or the position. Reading made after the results, outside the rule: on Lee2019_MI only, the SPDNet loses accuracy when the sensorimotor electrodes are removed (against the sensorimotor montage, shown), and a loss when the other electrodes are removed is not shown (section 23). On Cho2017, the difference with the sensorimotor montage is not shown (-2.2 points, Holm p 0.68).
- The SPDNet minus MDM gap with the control montage is 12.7 points on Lee2019_MI and 7.0 points on Cho2017 (18.3 and 9.5 with all the electrodes, 10.8 and 4.7 with the sensorimotor montage; computed after the results, without a test). On all the kept subjects, the SPDNet is more accurate than the MDM for 52 of 53 Lee2019_MI subjects (+12.6 points, +11.0 to +14.2) and 48 of 52 Cho2017 subjects (+7.0 points, +5.3 to +8.7). With the control montage, 38 of 53 Lee2019_MI subjects and 38 of 52 Cho2017 subjects have an MDM below 60 %.

### Results, Procrustes rotation

Lee2019_MI, balanced accuracy of session 2 (mean of the 3 network seeds), 48 subjects of batch 11; the cross-subject models train on the same 47 other subjects with the three montages:

| Classifier, alignment | All electrodes | 20 sensorimotor | 20 control (95 % interval; Holm p against 0) | Control minus all (95 % interval; Holm p) | Control minus sensorimotor (95 % interval; Holm p) | Reading |
|---|---|---|---|---|---|---|
| SPDNet, offline | -11.2 points | -7.8 points | -4.3 (-7.2 to -1.4; 0.012) | +6.9 (+4.1 to +9.6; 8e-5) | +3.5 (+0.4 to +6.6; 0.14) | dimension |
| SPDNet, incremental | -10.7 points | -7.8 points | -4.6 (-7.5 to -1.7; 0.009) | +6.1 (+3.5 to +8.8; 3e-4) | +3.2 (+0.3 to +6.2; 0.14) | dimension |
| MDM, offline | +0.7 points | -0.7 points | +2.7 (-0.2 to +5.7; 0.14) | +2.0 (-0.8 to +4.8; 0.71) | +3.4 (+0.2 to +6.7; 0.30) | |
| MDM, incremental | +0.6 points | -0.9 points | +2.4 (-0.6 to +5.4; 0.14) | +1.8 (-1.0 to +4.6; 0.71) | +3.3 (+0.2 to +6.4; 0.30) | |

Balanced accuracy of each model, offline alignment (computed after the results, without a test), all / sensorimotor / control: recentred SPDNet 77.1 / 75.7 / 65.7 %, rotated SPDNet 65.9 / 67.8 / 61.4 %, recentred MDM 66.5 / 69.7 / 58.9 %, rotated MDM 67.3 / 69.0 / 61.7 %.

- **By the rule, the reading is "dimension" (reading 2); this is not an established result.** The loss of the rotated SPDNet is smaller with the control montage than with all the electrodes (shown). No difference with the sensorimotor montage is shown, but this is an absence of evidence, not an equality: the point estimate is 3.5 points smaller still, its interval without the correction is +0.4 to +6.6 points (Holm p 0.14), and the control montage moves about twice as far as the sensorimotor montage (C / S = 2.05 offline, 2.11 incremental).
- **This reading must be qualified.** With the control montage, the recentred SPDNet loses 11.4 points against all the electrodes, and the rotated SPDNet 4.5 points. The difference becomes smaller because the recentred model loses more than the rotated model. The loss of the rotation is bounded by the distance to chance (50 % balanced accuracy): near a lower accuracy, it can be smaller without a better rotation (floor effect). Check computed after the results, without a test: the rotated model keeps 58.6 % (all electrodes), 69.5 % (sensorimotor) and 72.5 % (control) of the advance of the recentred model over chance. Relative to this advance, the two 20-electrode montages are similar, which agrees with the reading "dimension", but only through a normalisation chosen after the results.
- The rotated SPDNet stays below the recentred SPDNet with the control montage (-4.3 and -4.6 points, shown). So no montage of this batch removes the loss.
- "Convergence not reached" is logged by all 144 `rotated` tasks (twice per task), as with the two other montages.
- For the MDM, no effect of the rotation and no change between the montages are shown.

Causal alignment with the control montage (`lee2019_mi_control20_batch_11_subjects_causal_alignment_comparisons.csv`, margin of 1 point): the incremental alignment is not worse than the offline alignment by more than 1 point for all 6 models (non-inferiority Holm p 0.017 at most, below the threshold 0.025 of section 21). The recentring gains +3.6 points (SPDNet) and +4.8 points (MDM) against the raw cross-subject model with the incremental alignment (Holm p 1e-4).

### Results, cost of the rank one

Gradient axis (method 1), pooled over the trials of the control datasets (`control20_rank_one_summary.csv`):

| Dataset, model | Trials | Flips | Flip share, subject mean (95 % interval) | Lowest subject flip share | Median distance / reference | Median distance / budget | Median distance / full gradient (q1-q3) |
|---|---|---|---|---|---|---|---|
| Lee2019_MI (53 subjects), MDM | 25027 | 91.8 % | 91.3 % (88.0-94.6) | 51.3 % | 0.493 | 0.341 | 1.85 (1.59-2.07) |
| Lee2019_MI (53 subjects), SPDNet | 44269 | 100 % | 100 % | 100 % | | 0.112 | 1.94 (1.77-2.09) |
| Cho2017, MDM | 12351 | 97.8 % | 97.8 % (96.6-99.0) | 79.8 % | 0.442 | 0.259 | 1.85 (1.62-2.05) |
| Cho2017, SPDNet | 20280 | 100 % | 100 % | 100 % | | 0.127 | 2.05 (1.91-2.18) |

Paired over the subjects (subject median of the ratio to the full gradient):

| Dataset, model | All electrodes | 20 sensorimotor | 20 control | Control minus all (95 % interval; Holm p) | Control minus sensorimotor (95 % interval; Holm p) | Reading |
|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | 2.45 | 1.72 | 1.87 | -0.58 (-0.71 to -0.44; 6e-10) | +0.15 (+0.05 to +0.24; 0.023) | intermediate |
| Lee2019_MI, SPDNet | 1.97 | 1.89 | 1.92 | -0.04 (-0.09 to -0.00; 0.14) | +0.03 (-0.03 to +0.09; 0.55) | not shown |
| Cho2017, MDM | 2.94 | 1.82 | 1.86 | -1.08 (-1.23 to -0.94; 1e-19) | +0.04 (-0.05 to +0.13; 1.0) | dimension |
| Cho2017, SPDNet | 2.11 | 2.02 | 2.04 | -0.06 (-0.11 to -0.02; 0.045) | +0.02 (-0.04 to +0.08; 1.0) | dimension |

- **For the MDM, most of the lower cost with 20 electrodes follows the number of electrodes.** The control montage lowers the ratio by 80 % (Lee2019_MI) and 97 % (Cho2017) of the change of the sensorimotor montage (C / S, without an interval). On Lee2019_MI, the sensorimotor montage still costs less than the control montage (+0.15, shown), so the reading is "intermediate"; on Cho2017, no difference between the two montages of 20 electrodes is shown ("dimension").
- **For the SPDNet, the effects are small.** On Cho2017, the control montage lowers the ratio by 0.06 (Holm p 0.045, near the threshold), as the sensorimotor montage does (by 0.08); on Lee2019_MI, neither difference of the control montage is shown.
- The medians do not use the same trials. On the same 48 Lee2019_MI subjects, the MDM classifies 22805 test trials correctly with the control montage, 23322 with all the electrodes and 25745 with the sensorimotor montage (2 % and 11 % fewer). So C compares two MDM models of the same accuracy (57.5 % and 57.4 %) on similar trial counts, and B compares a 57 % MDM with a 65 % MDM: the "intermediate" reading of the MDM on Lee2019_MI (B = +0.15, Holm p 0.023) is the most exposed to the change of trials. The flip share of the gradient axis of the MDM does not change in a shown way (subject means, 48 Lee2019_MI and 52 Cho2017 subjects; Lee2019_MI: 91.0 % with the control montage, 89.8 % with all the electrodes, 94.0 % with the sensorimotor montage; Cho2017: 97.8 %, 98.9 % and 98.5 %).

Figures: `figures/37-montage-temoin-precision.png` (cross-validation accuracy of each subject with the three montages), `figures/38-montage-temoin-procrustes.png` (rotated minus recentred of each subject), `figures/39-montage-temoin-cout-rang-un.png` (subject median of the ratio to the full gradient), `figures/40-montage-temoin-ecarts.png` (the three differences of each primary measure, with the reading).

### Limits

- The control montage is one montage, chosen by one rule. Another montage away from the motor cortex (for example with the temporal electrodes) can give other results. The result "position" for the MDM shows that the electrodes of this control montage do not help the MDM; it does not show which property of the sensorimotor electrodes helps it.
- The control montage records eye artefacts (Fp, AF) and the visual alpha rhythm (O, PO). Its lower accuracies can come in part from these signals, not only from the absence of the motor cortex.
- Parietal electrodes (P1, Pz, P2, P7, P8) are near the sensorimotor electrodes, and the signals are not re-referenced, so the control montage still records a part of the sensorimotor activity.
- The Procrustes reading "dimension" comes with a lower recentred SPDNet. A smaller loss of the rotation near a lower accuracy is not tested against a floor effect (the loss is bounded by the distance to chance).
- The rank-one medians use different trials and networks in the three montages, and the MDM is near chance for many subjects with the control montage.
- The Holm correction is inside each dataset and family, not across the datasets. The SPDNet minus MDM gaps, the accuracies of each model of the causal alignment and the ratios C / S were computed after the results.

## 25. Explanation checks of the counterfactuals (`*_explanation_checks_*`, `*_electrode_removal_*`, `explanation_checks_*`)

The criteria were fixed before the computation. The rule of the numerical limit was added after the first merge failed and before a verdict was read.

Questions:

1. **Plausibility.** Is a counterfactual inside the data, and is it like the trials of the target class?
2. **Left and right contrast.** Does a counterfactual change the power of the two sides as hand motor imagery does?
3. **Visual cue.** Is the posterior energy of the gradient higher in the time window that contains the arrow cue?
4. **Electrode removal.** Do the energy maps agree with the electrode importance from removal (de Surrel et al., MLSP 2025)?

BNCI2014_001 is the main data set. Lee2019_MI and Cho2017 are replications of questions 1, 2 and 4. Question 3 uses BNCI2014_001 only. Code: `scripts/sweeps/explanation_check_rows.py` (the rows of a task), `scripts/sweeps/mdm_explanation_checks.py`, `scripts/sweeps/spdnet_explanation_checks.py`, `scripts/sweeps/mdm_electrode_removal.py` and `scripts/sweeps/explanation_checks_summary.py` (the tables and verdicts).

### Definitions

`C` is the covariance of a correctly classified test trial of class c, and `t` is the other class. `G` is the whitened margin gradient at `C`, with eigenpairs (λ_j, u_j) sorted by |λ|. `M_t` is the MDM mean of class t. δ is the AIRM distance. A ray is `X(r) = C^1/2 exp(r S) C^1/2` with `||S||_F = 1`. The MDM and the SPDNet use the splits, network seeds and trials of the electrode map jobs.

Directions: `gradient_rank1` (the strongest component of `G`), `gradient_rank3` (the 3 strongest), `gradient` (`G`), `reference` (the geodesic to `M_t`) and the control `random_rank1`. The control is a random unit axis u with the sign s of `s u^T G u > 0`. The axis has one draw per subject and trial (`control_axis`), so the subjects do not share the errors of the control. The earlier jobs use the same axes for all the subjects. It does no search: it moves by the distance of `gradient_rank1` of the same trial and stop, and it fails when `gradient_rank1` fails.

Stops: `boundary` is the first margin above 0, within 1 δ(C, M_t). `typical` is the first margin above κ_typical, within 3 δ(C, M_t). For one model, split and target class, κ_typical is the median margin toward t of the test trials of class t that the model classifies correctly. A counterfactual on the boundary is at equal distance from the two classes, and a typical real trial is not there. A rank-one ray of the MDM has a finite margin limit, so it can fail to reach κ_typical (`success` is False). Each comparison gives the failure rate (`failure_rate`, mean over the subjects).

**Numerical limit.** A long rank-one ray leaves the range of double precision. So a search and the control stop when the condition number of `X` passes 1e13 (`MAXIMUM_CONDITION`). A search that reaches this limit without a crossing is a failed search, and its column `error` is `numerical limit`. The limit comes from a comparison with 40-digit arithmetic on 36 cases (Lee2019_MI, subjects 17, 29 and 34, gradient axis and random axis). At a condition number of 1e13, the error is at most 4.3e-5 on the margin and 1.6e-3 on the AIRM distance. At 1e15, it is 1e-3 and 0.17.

The unit is the subject. A value of a subject pools its counterfactuals over the splits and network seeds. A failed search has no counterfactual. Intervals are 95 % Student intervals over the subjects. A Holm family is inside one model and one data set. A difference is significant when its Holm p-value is below 0.05.

### Criteria

**Question 1.** d5(Z) is the mean AIRM distance from Z to its 5 nearest training trials of class t. The reference values are d5 of all the test trials of class t. The percentile of Z is the share of the reference values that are at most d5(Z). `target_neighbour_share` is the share of class t among the 10 nearest training trials of both classes. The criteria apply to `gradient_rank1` and `gradient_rank3`, at both stops.

- **Inside the data.** Value of a subject: the share of its counterfactuals with a percentile of at most 0.95. The expected share of real trials is slightly lower with few reference trials: 27/29 = 0.93 for 29 trials. `inside` if the lower bound of the interval is at least 0.85, `outside` if the upper bound is below 0.85, else `inconclusive`.
- **Like the target class.** Value of a subject: the mean of `target_neighbour_share` of the counterfactual minus the mean `target_neighbour_share` of the real test trials of class t of the same split. `like_target` if the lower bound is above -0.10, `not_like_target` if the upper bound is below -0.10, else `inconclusive`.

`gradient`, `reference`, `random_rank1`, the original trial `C` and the real trials are descriptive.

**Question 2.** `L(X) = 10 log10(X_C3,C3 / C_C3,C3) - 10 log10(X_C4,C4 / C_C4,C4)`. Hand motor imagery decreases the power on the other side of the motor cortex. So L is expected positive for t = `left_hand` and negative for t = `right_hand`. `expected_contrast` is L with this sign, and `contrast_agrees` is `expected_contrast > 0`. `D_i` is the mean of `10 log10 C_ii` over the `left_hand` training trials minus the mean over the `right_hand` training trials. `map_correlation` is the Pearson correlation over the electrodes between `D` and the power change of X in dB, multiplied by +1 for `left_hand` and -1 for `right_hand`. The split table gives `D_C3 - D_C4`.

- **Criterion.** Value of a subject: the share of `contrast_agrees` of a direction minus the share of `random_rank1` at the same stop, on the trials where both searches succeed. Holm over {`gradient_rank1`, `gradient_rank3`} x {`boundary`, `typical`}: `above_control`, `below_control` or `not_shown`.
- The same comparison for `map_correlation` is a second Holm family.
- Secondary, descriptive: `group_contrast_agrees`, with the mean dB change over C3, FC3, C5, C1, CP3 on the left and C4, FC4, C2, C6, CP4 on the right.

**Question 3.** MOABB 1.7.2 gives BNCI2014_001 the interval `[2, 6]` in trial time, and the arrow cue appears at t = 2 s and stays 1.25 s (docstring of `moabb.datasets.BNCI2014_001`). So the epoch is 0 to 4 s after the cue onset, and the arrow is on the screen from 0 to 1.25 s. The data sets `BNCI2014_001-early-window` (0 to 2 s, with the cue) and `BNCI2014_001-late-window` (2 to 4 s) keep 500 samples each of the 1001 samples at 250 Hz, with no shared sample. The sample at 4 s is not used.

- Quantity: the energy of a map is the squared entries of the normalised pattern or filter (sum 1). The posterior energy is its sum over P1, Pz, P2 and POz, for components 1, 2 and 3 of `G` and their mean weighted by λ_j². The uniform share is 4/22.
- **Criterion.** Value of a subject: the weighted posterior energy in the early window minus the late window. Holm over {pattern, filter} for each model: `cue_supported` if the difference is significant and positive, else `not_shown`. Components 1 to 3 and the accuracy of each window are descriptive.

**Question 4.** MDM only. For each subject, split and electrode c, the MDM is trained again without row and column c. `accuracy_importance` is the accuracy with all the electrodes minus the accuracy without c, on the same test trials. `margin_importance` is the same difference of the mean margin toward the true class (secondary). The importance of a subject is the mean over its splits. The maps of a subject are the mean energy maps of the components of `G` over its correctly classified test trials (they do not depend on a stop or on a search).

- **Criterion.** Value of a subject: the Spearman correlation over the electrodes of `accuracy_importance` with a map, minus the same correlation with the map of the random axis. Holm over {pattern, filter}, once for the weighted map of components 1 to 3 and once for component 1: `above_random`, `below_random` or `not_shown`.
- A constant importance map gives no correlation. The subject leaves the comparison, and `subjects_without_value` counts it. With no subject left, the verdict is `not_available`.

### Results, question 1: plausibility

Mean of the subjects and 95 % interval. The verdicts use the unrounded values.

| Data set, model | Direction, stop | Failed searches | Share inside the data | Verdict | Target neighbours, difference from the real trials | Verdict |
|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | `gradient_rank1`, `boundary` | 2.3 % | 0.69 [0.56; 0.83] | `outside` | −0.14 [−0.26; −0.03] | `inconclusive` |
| BNCI2014_001, MDM | `gradient_rank3`, `boundary` | 0.1 % | 0.80 [0.70; 0.90] | `inconclusive` | −0.14 [−0.25; −0.02] | `inconclusive` |
| BNCI2014_001, MDM | `gradient_rank1`, `typical` | 5.3 % | 0.41 [0.22; 0.61] | `outside` | +0.07 [+0.03; +0.11] | `like_target` |
| BNCI2014_001, MDM | `gradient_rank3`, `typical` | 0.6 % | 0.63 [0.46; 0.80] | `outside` | +0.08 [+0.05; +0.11] | `like_target` |
| BNCI2014_001, SPDNet | `gradient_rank1`, `boundary` | 0.0 % | 0.82 [0.74; 0.90] | `inconclusive` | −0.21 [−0.37; −0.06] | `inconclusive` |
| BNCI2014_001, SPDNet | `gradient_rank3`, `boundary` | 0.0 % | 0.88 [0.82; 0.93] | `inconclusive` | −0.22 [−0.38; −0.06] | `inconclusive` |
| BNCI2014_001, SPDNet | `gradient_rank1`, `typical` | 2.0 % | 0.71 [0.56; 0.87] | `inconclusive` | −0.11 [−0.20; −0.02] | `inconclusive` |
| BNCI2014_001, SPDNet | `gradient_rank3`, `typical` | 2.0 % | 0.86 [0.79; 0.93] | `inconclusive` | −0.12 [−0.21; −0.02] | `inconclusive` |
| Lee2019_MI, MDM | `gradient_rank1`, `boundary` | 10.2 % | 0.70 [0.66; 0.74] | `outside` | −0.06 [−0.09; −0.03] | `like_target` |
| Lee2019_MI, MDM | `gradient_rank3`, `boundary` | 3.7 % | 0.79 [0.75; 0.83] | `outside` | −0.05 [−0.09; −0.02] | `like_target` |
| Lee2019_MI, MDM | `gradient_rank1`, `typical` | 15.9 % | 0.36 [0.30; 0.42] | `outside` | +0.05 [+0.04; +0.07] | `like_target` |
| Lee2019_MI, MDM | `gradient_rank3`, `typical` | 6.9 % | 0.56 [0.50; 0.62] | `outside` | +0.06 [+0.05; +0.08] | `like_target` |
| Lee2019_MI, SPDNet | `gradient_rank1`, `boundary` | 0.0 % | 0.91 [0.88; 0.95] | `inside` | −0.13 [−0.17; −0.08] | `inconclusive` |
| Lee2019_MI, SPDNet | `gradient_rank3`, `boundary` | 0.0 % | 0.92 [0.88; 0.95] | `inside` | −0.13 [−0.17; −0.09] | `inconclusive` |
| Lee2019_MI, SPDNet | `gradient_rank1`, `typical` | 1.0 % | 0.90 [0.85; 0.94] | `inside` | −0.10 [−0.14; −0.07] | `inconclusive` |
| Lee2019_MI, SPDNet | `gradient_rank3`, `typical` | 0.4 % | 0.91 [0.88; 0.95] | `inside` | −0.11 [−0.15; −0.07] | `inconclusive` |
| Cho2017, MDM | `gradient_rank1`, `boundary` | 1.1 % | 0.82 [0.78; 0.86] | `inconclusive` | −0.01 [−0.03; +0.01] | `like_target` |
| Cho2017, MDM | `gradient_rank3`, `boundary` | 0.1 % | 0.89 [0.87; 0.92] | `inside` | −0.01 [−0.03; +0.01] | `like_target` |
| Cho2017, MDM | `gradient_rank1`, `typical` | 2.3 % | 0.60 [0.53; 0.67] | `outside` | +0.07 [+0.06; +0.08] | `like_target` |
| Cho2017, MDM | `gradient_rank3`, `typical` | 0.2 % | 0.78 [0.73; 0.83] | `outside` | +0.07 [+0.06; +0.08] | `like_target` |
| Cho2017, SPDNet | `gradient_rank1`, `boundary` | 0.0 % | 0.93 [0.91; 0.95] | `inside` | −0.06 [−0.08; −0.03] | `like_target` |
| Cho2017, SPDNet | `gradient_rank3`, `boundary` | 0.0 % | 0.94 [0.92; 0.96] | `inside` | −0.06 [−0.09; −0.03] | `like_target` |
| Cho2017, SPDNet | `gradient_rank1`, `typical` | 0.0 % | 0.92 [0.89; 0.94] | `inside` | −0.04 [−0.07; −0.01] | `like_target` |
| Cho2017, SPDNet | `gradient_rank3`, `typical` | 0.0 % | 0.93 [0.91; 0.96] | `inside` | −0.04 [−0.07; −0.01] | `like_target` |

Descriptive values of the same two measures (means of the subjects):

| Data set, model | Inside: original trial | `reference`, `boundary` | `reference`, `typical` | `random_rank1`, `boundary` | `random_rank1`, `typical` | Neighbours: original trial | `reference`, `boundary` | `reference`, `typical` | `random_rank1`, `boundary` | `random_rank1`, `typical` |
|---|---|---|---|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | 0.81 | 1.00 | 1.00 | 0.58 | 0.30 | −0.35 | −0.14 | −0.02 | −0.33 | −0.29 |
| BNCI2014_001, SPDNet | 0.82 | 0.99 | 0.98 | 0.72 | 0.57 | −0.32 | −0.13 | +0.12 | −0.31 | −0.30 |
| Lee2019_MI, MDM | 0.91 | 1.00 | 0.99 | 0.64 | 0.28 | −0.17 | −0.06 | −0.00 | −0.16 | −0.14 |
| Lee2019_MI, SPDNet | 0.91 | 1.00 | 0.98 | 0.90 | 0.87 | −0.15 | −0.07 | +0.07 | −0.15 | −0.15 |
| Cho2017, MDM | 0.93 | 1.00 | 1.00 | 0.78 | 0.53 | −0.09 | −0.01 | +0.04 | −0.09 | −0.08 |
| Cho2017, SPDNet | 0.94 | 1.00 | 1.00 | 0.93 | 0.90 | −0.07 | +0.02 | +0.14 | −0.07 | −0.07 |

- **MDM: the counterfactual gets target neighbours and leaves the data.** From the boundary to the typical margin, the neighbours become those of the target class, and the share inside the data falls. `gradient_rank1` is `outside` in 5 of 6 rows, and `inconclusive` in the sixth (Cho2017, boundary). Three components stay inside more often than one in every row.
- **SPDNet on Lee2019_MI and Cho2017: the counterfactual stays inside the data, but its neighbours change little.** The share inside the data at the boundary is the share of the original trial within 0.01. The share of target neighbours increases by 0.02 only. So `inside` does not show that the counterfactual became a trial of the target class.
- **Three components do not change the neighbours**: the difference between `gradient_rank3` and `gradient_rank1` is at most 0.02.
- **The failed searches are concentrated.** Subject 29 of Lee2019_MI has no successful `gradient_rank1` search at the typical margin (MDM), so these rows have 47 subjects. Subjects 15, 17 and 34 fail for 57 % to 72 % of their trials.
- **The two verdicts `inside` and `like_target` are together only on Cho2017** (SPDNet, 4 rows; MDM, `gradient_rank3` at the boundary). There, the original trials already have almost the share of target neighbours of the real trials (−0.09 and −0.07). No row of BNCI2014_001 or Lee2019_MI has the two verdicts.
- The geodesic to the class mean (`reference`) stays inside the data (0.98 to 1.00), but it is of full rank. At the boundary, it is also longer. At the typical margin on BNCI2014_001 (MDM), its length is close to the length of `gradient_rank1`. For the SPDNet at the boundary, the geodesic fails for 14 % (BNCI2014_001) and 11 % (Lee2019_MI) of the trials. This share is higher than the share of the real trials (0.93 to 0.95): a point near the mean is more central than a real trial, and the measure does not detect this.
- On BNCI2014_001, the original trials are inside the data of the target class with a share of only 0.81 to 0.82. A share of 0.85 there needs a counterfactual that is more central than its original trial.

### Results, question 2: left and right contrast

Difference from the random axis at the stop `boundary`: mean of the subjects and 95 % interval, with the Holm p-value. The rows of the stop `typical` have the same verdicts, and their means differ by at most 0.03.

| Data set, model | Direction | `contrast_agrees` minus control | Holm p | Verdict | `map_correlation` minus control | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| BNCI2014_001, MDM | `gradient_rank1` | +0.34 [+0.16; +0.53] | 0.005 | `above_control` | +0.67 [+0.59; +0.75] | 9e-08 | `above_control` |
| BNCI2014_001, MDM | `gradient_rank3` | +0.41 [+0.26; +0.55] | 0.00069 | `above_control` | +0.79 [+0.71; +0.87] | 4.1e-08 | `above_control` |
| BNCI2014_001, SPDNet | `gradient_rank1` | +0.13 [−0.15; +0.40] | 0.83 | `not_shown` | +0.50 [+0.34; +0.67] | 0.00017 | `above_control` |
| BNCI2014_001, SPDNet | `gradient_rank3` | +0.17 [−0.11; +0.45] | 0.83 | `not_shown` | +0.63 [+0.47; +0.79] | 8.5e-05 | `above_control` |
| Lee2019_MI, MDM | `gradient_rank1` | +0.25 [+0.16; +0.33] | 8.5e-07 | `above_control` | +0.51 [+0.46; +0.57] | 9.6e-23 | `above_control` |
| Lee2019_MI, MDM | `gradient_rank3` | +0.32 [+0.23; +0.41] | 5.3e-09 | `above_control` | +0.66 [+0.62; +0.71] | 3.5e-31 | `above_control` |
| Lee2019_MI, SPDNet | `gradient_rank1` | +0.26 [+0.19; +0.33] | 6e-09 | `above_control` | +0.36 [+0.31; +0.42] | 2.5e-17 | `above_control` |
| Lee2019_MI, SPDNet | `gradient_rank3` | +0.28 [+0.20; +0.35] | 5.5e-09 | `above_control` | +0.48 [+0.42; +0.54] | 2.5e-20 | `above_control` |
| Cho2017, MDM | `gradient_rank1` | +0.13 [+0.04; +0.22] | 0.014 | `above_control` | +0.41 [+0.35; +0.47] | 3.8e-17 | `above_control` |
| Cho2017, MDM | `gradient_rank3` | +0.19 [+0.11; +0.28] | 0.00015 | `above_control` | +0.65 [+0.61; +0.69] | 3.9e-35 | `above_control` |
| Cho2017, SPDNet | `gradient_rank1` | +0.12 [+0.05; +0.18] | 0.003 | `above_control` | +0.35 [+0.30; +0.40] | 2.7e-18 | `above_control` |
| Cho2017, SPDNet | `gradient_rank3` | +0.15 [+0.07; +0.22] | 0.00096 | `above_control` | +0.49 [+0.45; +0.53] | 1.8e-27 | `above_control` |

- **The counterfactual changes the two sides in the expected direction more often than a random axis**, for the two models on Lee2019_MI and Cho2017 and for the MDM on BNCI2014_001. The share of `contrast_agrees` of `gradient_rank1` at the boundary is 0.86 (BNCI2014_001, MDM), 0.65 (BNCI2014_001, SPDNet), 0.76 and 0.78 (Lee2019_MI, MDM and SPDNet) and 0.62 (Cho2017, the two models).
- For the SPDNet on BNCI2014_001, `contrast_agrees` is `not_shown` (9 subjects, wide intervals), but `map_correlation` is `above_control`.
- `map_correlation` compares the counterfactual with the class difference of the training trials. The models learn from the same trials. So this measure shows agreement with the data of the subject, not a physiological cause.

### Results, question 3: visual cue

| Model | Map | Early minus late window, weighted posterior energy | Holm p | Verdict |
|---|---|---|---|---|
| MDM | pattern | −0.001 [−0.065; +0.063] | 0.97 | `not_shown` |
| MDM | filter | +0.029 [−0.031; +0.089] | 0.59 | `not_shown` |
| SPDNet | pattern | +0.024 [−0.025; +0.072] | 0.59 | `not_shown` |
| SPDNet | filter | +0.022 [−0.034; +0.078] | 0.59 | `not_shown` |

**No effect of the cue is shown.** The intervals include differences up to 0.09, about half of the uniform share (0.18), so the test does not exclude an effect. The accuracy is 0.74 (early) and 0.69 (late) for the MDM, 0.75 and 0.71 for the SPDNet.

### Results, question 4: electrode removal

Spearman correlation with the importance, minus the same correlation for the random axis (MDM). The importance of the margin is descriptive.

| Data set | Components | Map | Importance of the accuracy | Holm p | Verdict | Importance of the margin |
|---|---|---|---|---|---|---|
| BNCI2014_001 | 1 to 3, weighted | pattern | −0.18 [−0.52; +0.15] | 0.24 | `not_shown` | +0.34 [+0.15; +0.53] |
| BNCI2014_001 | 1 to 3, weighted | filter | +0.26 [+0.02; +0.49] | 0.075 | `not_shown` | +0.82 [+0.64; +1.00] |
| BNCI2014_001 | 1 | pattern | −0.13 [−0.51; +0.25] | 0.63 | `not_shown` | +0.33 [+0.18; +0.47] |
| BNCI2014_001 | 1 | filter | +0.14 [−0.16; +0.44] | 0.63 | `not_shown` | +0.66 [+0.45; +0.87] |
| Lee2019_MI | 1 to 3, weighted | pattern | +0.19 [+0.10; +0.28] | 6.8e-05 | `above_random` | +0.41 [+0.31; +0.52] |
| Lee2019_MI | 1 to 3, weighted | filter | +0.23 [+0.17; +0.29] | 5.1e-09 | `above_random` | +0.48 [+0.42; +0.55] |
| Lee2019_MI | 1 | pattern | +0.14 [+0.07; +0.22] | 0.00037 | `above_random` | +0.34 [+0.23; +0.44] |
| Lee2019_MI | 1 | filter | +0.19 [+0.14; +0.25] | 1.6e-08 | `above_random` | +0.39 [+0.32; +0.45] |
| Cho2017 | 1 to 3, weighted | pattern | +0.05 [−0.01; +0.10] | 0.096 | `not_shown` | +0.20 [+0.12; +0.27] |
| Cho2017 | 1 to 3, weighted | filter | +0.12 [+0.07; +0.18] | 0.00014 | `above_random` | +0.45 [+0.39; +0.51] |
| Cho2017 | 1 | pattern | +0.02 [−0.04; +0.07] | 0.60 | `not_shown` | +0.12 [+0.04; +0.21] |
| Cho2017 | 1 | filter | +0.10 [+0.05; +0.16] | 0.00047 | `above_random` | +0.34 [+0.28; +0.40] |

- **The filter agrees with the electrode importance on Lee2019_MI and Cho2017. The pattern agrees on Lee2019_MI only.** On BNCI2014_001, no agreement is shown (weighted filter: Holm p = 0.075).
- For the importance of the accuracy, the differences from the random axis are small (at most 0.26): the map of a counterfactual does not replace the removal of electrodes.
- The mean of the filter is above the mean of the pattern in every row. This is the expected order (the removal of an electrode follows the filter, section 18), but no test compares the two maps here.

### Computed after the results

These values are not in the protocol and have no correction. They are the change from the original trials to the counterfactuals `gradient_rank1`, paired by subject (the original trials include the trials with a failed search), mean of the subjects and 95 % interval, computed from `explanation_checks_subjects.csv`.

| Data set, model | Inside, `boundary` | Inside, `typical` | Neighbours, `boundary` | Neighbours, `typical` |
|---|---|---|---|---|
| BNCI2014_001, MDM | −0.12 [−0.19; −0.04] | −0.39 [−0.51; −0.28] | +0.20 [+0.12; +0.29] | +0.42 [+0.23; +0.60] |
| BNCI2014_001, SPDNet | −0.00 [−0.03; +0.03] | −0.11 [−0.16; −0.06] | +0.10 [+0.05; +0.15] | +0.21 [+0.09; +0.33] |
| Lee2019_MI, MDM | −0.21 [−0.25; −0.17] | −0.57 [−0.63; −0.51] | +0.11 [+0.09; +0.12] | +0.20 [+0.17; +0.24] |
| Lee2019_MI, SPDNet | −0.00 [−0.00; +0.00] | −0.02 [−0.02; −0.01] | +0.02 [+0.02; +0.03] | +0.05 [+0.03; +0.06] |
| Cho2017, MDM | −0.11 [−0.14; −0.08] | −0.33 [−0.39; −0.27] | +0.08 [+0.07; +0.10] | +0.17 [+0.13; +0.20] |
| Cho2017, SPDNet | −0.00 [−0.01; −0.00] | −0.02 [−0.03; −0.01] | +0.02 [+0.01; +0.02] | +0.03 [+0.03; +0.04] |

The mean of the subject medians of the flip distance (`gradient_rank1`, `boundary`) is 0.95, 2.42 and 1.41 for the MDM and 0.59, 0.62 and 0.43 for the SPDNet (BNCI2014_001, Lee2019_MI, Cho2017).

Figure: `figures/41-plausibilite-contrefactuels.png` (path from the original trial to the boundary and to the typical margin, for the two measures of question 1).

### Confounds and limits

- Question 1: `d5` and the neighbours use the AIRM distance, which is the distance of the MDM. The measure is not neutral between the two models.
- Question 1: the percentile of a real test trial is inside its own reference, so the share of the real trials is fixed by construction (0.93 for 29 trials). A counterfactual starts at a real trial, so a short move stays inside the data: read it with the `original` rows. One split has few reference trials (about 29 per class on BNCI2014_001).
- Question 2: the control has the sign of the gradient, so it is not a neutral direction. It moves by the distance of `gradient_rank1`, also in the comparison with `gradient_rank3`. The comparison uses the trials where both searches succeed, which is a selection at the `typical` stop.
- Question 3: the motor imagery also changes between the two windows. So a positive difference supports the explanation by the cue and does not prove it. The band-pass filter has zero phase and runs before the cut, so samples near 2 s mix the two windows. The two windows have different models and different correctly classified trials.
- Question 4: one electrode among 22 to 64 changes few predictions, and neighbouring electrodes are redundant. So `accuracy_importance` can be mostly noise, and its step is one test trial.
- The interval and verdict of a data set do not correct for the number of models, data sets and questions.

### Jobs and tables

The grids are those of the electrode map jobs (10 splits for the MDM, 5 splits x network seeds 42, 0, 1 for the SPDNet). `mdm-electrode-removal` uses the 10 MDM splits.

| Job | BNCI2014_001 | Early window | Late window | Lee2019_MI | Cho2017 |
|---|---|---|---|---|---|
| Prefix of the job name | none | `early-window-` | `late-window-` | `lee2019-mi-` | `cho2017-` |
| `mdm-explanation-checks` | 90 | 90 | 90 | 480 | 520 |
| `spdnet-explanation-checks` | 135 | 135 | 135 | 720 | 780 |
| `mdm-electrode-removal` | 90 | none | none | 480 | 520 |

The 13 jobs have 4265 tasks. A task writes one CSV file, and the column `row_kind` gives the kind of a row: `counterfactual` (one row per trial, direction and stop), `real` (the reference values of the real test trials), `map` (mean energy maps of the task) or `split` (accuracy, κ_typical, `D_C3 - D_C4`). The merge writes one table per kind, `<prefix>_<model>_explanation_checks_{trials,real,maps,splits}`, and `<prefix>_mdm_electrode_removal_electrodes.csv`. The summary writes `explanation_checks_subjects.csv`, `explanation_checks_comparisons.csv` and `explanation_checks_verdicts.csv`. The trial tables of Lee2019_MI and Cho2017 (`{lee2019_mi,cho2017}_{mdm,spdnet}_explanation_checks_trials.csv.gz`, 48 MB) are too large for the repository. They are on the cluster in `<batch 15 directory>/merge-output/`, and `explanation_checks_summary` needs them. All the other tables are in the repository.

Commands. `SWEEP_DATA` needs `covariances.npz`, `lee2019-mi-covariances.npz` (batch 11), `cho2017-covariances.npz` (batch 12) and the raw files of BNCI2014_001 in `MNE_DATA`:

```bash
source scripts/sweeps/slurm/environment.sh
for window in early late; do
    srun --account=m25206 --partition=ar_fin --cpus-per-task=2 --mem=8G --time=00:30:00 \
        "$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --dataset "BNCI2014_001-$window-window"
done
jobs=""
for prefix in "" early-window- late-window- lee2019-mi- cho2017-; do
    jobs="$jobs ${prefix}mdm-explanation-checks ${prefix}spdnet-explanation-checks"
done
jobs="$jobs mdm-electrode-removal lee2019-mi-mdm-electrode-removal cho2017-mdm-electrode-removal"
mkdir -p sweep-logs
sbatch --job-name=sweeps-batch-15 --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch $jobs
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-15-resume --time=03:00:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch $jobs
python -m scripts.sweeps.merge_results --results-directory <results> --output-directory results/sweeps
python -m scripts.sweeps.explanation_checks_summary --results-directory results/sweeps
```

**Superseded runs.** The first merge (3538235) stopped, because 1638 trials had a numerical error: 1286 (MDM) and 342 (SPDNet) of Lee2019_MI, and 10 (MDM) of Cho2017. A first rule (`664f38b`, 168 tasks computed again, job 3540731) left 137 errors. The final rule (`413dbc0`) replaced it, and 856 tasks were computed again. They are all the tasks with a ray that can pass the limit: the condition number of `X(r)` is at most the condition number of `C` multiplied by exp(√2 r), and a task is selected if this bound passes 1e13 for one of its rows. A row of these 856 tasks that did not reach the numerical limit is identical before and after the final rule, except 507 rows of `random_rank1` at the stop `typical`: they fail because `gradient_rank1` now fails. After the final run, the searches at the numerical limit are at the stop `typical`, except 5 rows at the boundary. For `gradient_rank1`, they are 2998 of the 23322 trials of Lee2019_MI (MDM), 346 of 43708 (Lee2019_MI, SPDNet) and 162 of 12504 (Cho2017, MDM). BNCI2014_001 has none.

`<results>` must hold the result directories of all the earlier jobs (symbolic links, as in the earlier batches) and of batch 15. Else the merge writes `manifest.json` without the earlier jobs.

## 26. Counterfactuals that follow the gradient and the data (`*_mixed_directions_*`)

The criteria were fixed before the computation on Lee2019_MI and Cho2017, and completed before a result of these data sets was read (see Criteria).

Section 25 shows that the rank-one counterfactuals of the MDM leave the data of the target class. The gradient knows the model and not the data. Questions:

1. Does a direction that also points to the target class keep the counterfactual inside the data, at the same rank?
2. What does this cost: distance, failed searches, agreement with the gradient, left and right contrast?
3. Does the montage of 20 sensorimotor electrodes (section 23) keep the counterfactuals of the MDM inside the data?

### Definitions

The notation, the models, the splits, the trials, the stops, the numerical limit and the plausibility measures are those of section 25, except `L` and `D`: here, they are directions and not the contrast and the class difference. `L` is the direction of the geodesic from `C` to `M_t` in the whitened coordinates of `C`. The mixed direction is

`D = G / ||G||_F + L / ||L||_F`.

For the MDM, `G` is the difference of the unit directions to the two class means. So `D` gives more weight to the target mean, and it adds no other direction.

`mixed` is `D`. `mixed_rank1` and `mixed_rank3` keep the 1 or 3 components of `D` with the largest absolute eigenvalue. Each component has a filter, a pattern and a sign, as a component of `G`. For the SPDNet, `M_t` is the MDM mean of the training trials: the network does not use it. The jobs compute `gradient_rank1`, `gradient_rank3` and `random_rank1` again, with the values of section 25.

**Held-out plausibility.** The measure of section 25 uses the distances to the training trials, and `M_t` is the mean of the same trials. So `held_out_inside_share` uses the test trials of class t, which no direction uses: d5 is the mean distance to the 5 nearest test trials of class t, and a real trial does not count itself.

`gradient_cosine` is `<S, G> / (||S||_F ||G||_F)`. It is the first-order efficiency of a direction for the margin (1 for `G`).

### Development on BNCI2014_001

BNCI2014_001 is the development data set. So its results select the direction and do not confirm it. A prototype (MDM, 9 subjects, splits 0 to 2, job 3544897) compared these candidates, at ranks 1 and 3:

- the axis that maximises `|u^T G u| sqrt(v(u) + a v0)`, where `v(u)` is the variance of the target training trials along u and `v0` is its mean over the electrodes, for `a` = 0, 0.3 and 3. For rank 3, the next axes are orthogonal to the first ones;
- `G / ||G|| + b L / ||L||` for `b` = 0.5, 1 and 2;
- the 3 strongest components of `L`.

Means of the subjects at the stops `boundary` / `typical`:

| Direction | Successful searches | Distance (median) | Inside, training trials | Inside, test trials |
|---|---|---|---|---|
| `gradient_rank1` | 0.979 / 0.963 | 0.91 / 2.30 | 0.72 / 0.45 | 0.75 / 0.50 |
| variance, `a` = 0, rank 1 | 0.960 / 0.946 | 1.01 / 2.56 | 0.69 / 0.37 | 0.74 / 0.41 |
| variance, `a` = 0.3, rank 1 | 0.963 / 0.946 | 1.00 / 2.48 | 0.70 / 0.40 | 0.74 / 0.43 |
| variance, `a` = 3, rank 1 | 0.970 / 0.953 | 0.91 / 2.29 | 0.73 / 0.48 | 0.77 / 0.51 |
| mixed, `b` = 0.5, rank 1 | 0.993 / 0.995 | 0.90 / 2.07 | 0.81 / 0.59 | 0.84 / 0.62 |
| mixed, `b` = 1, rank 1 | 0.994 / 0.995 | 0.96 / 2.12 | 0.84 / 0.63 | 0.87 / 0.66 |
| mixed, `b` = 2, rank 1 | 0.968 / 0.959 | 1.16 / 2.53 | 0.87 / 0.59 | 0.89 / 0.62 |
| `gradient_rank3` | 0.999 / 0.999 | 0.66 / 1.46 | 0.82 / 0.67 | 0.84 / 0.71 |
| variance, `a` = 0, rank 3 | 0.997 / 0.999 | 0.77 / 1.70 | 0.79 / 0.57 | 0.83 / 0.64 |
| variance, `a` = 0.3, rank 3 | 0.997 / 0.999 | 0.75 / 1.66 | 0.80 / 0.60 | 0.83 / 0.65 |
| variance, `a` = 3, rank 3 | 0.999 / 1.000 | 0.69 / 1.51 | 0.82 / 0.67 | 0.84 / 0.71 |
| mixed, `b` = 0.5, rank 3 | 1.000 / 1.000 | 0.66 / 1.35 | 0.91 / 0.86 | 0.92 / 0.89 |
| mixed, `b` = 1, rank 3 | 1.000 / 1.000 | 0.71 / 1.40 | 0.95 / 0.93 | 0.95 / 0.95 |
| mixed, `b` = 2, rank 3 | 1.000 / 1.000 | 0.85 / 1.60 | 0.98 / 0.96 | 0.98 / 0.98 |
| geodesic, rank 3 | 0.811 / 0.746 | 1.65 / 3.35 | 0.97 / 0.64 | 0.99 / 0.73 |

The variance criterion gives no clear gain, and `a` = 0 is worse than the gradient. One possible reason: at first order, the mean change of the squared distance to all the target trials depends on their mean position only. This does not describe d5 or a long step. The mixed direction with `b` = 1 (equal weights) goes to the confirmation. `b` = 2 is more often inside at rank 3, but not at rank 1 at the typical margin. It is also longer, and it fails more often at rank 1. The prototype script is not in the repository.

### Criteria

The unit is the subject. The criteria apply to Lee2019_MI and Cho2017, for each model. The same rows of BNCI2014_001 are development results. Each Holm family has 4 rows ({rank 1, rank 3} x {`boundary`, `typical`}) inside one data set, model and measure.

A review of this section completed the criteria during the computation and before a confirmation result was read: the rule of `held_out_inside_share`, the unit of a confirmation and the role of the montages.

- **Absolute.** `inside` / `outside` and `like_target` / `not_like_target` for `mixed_rank1` and `mixed_rank3`, with the rules and thresholds of section 25. `held_out_inside_share` has the rule of `inside_share`. A row (rank and stop) is inside the data only if the two measures are `inside`. The gradient rows have the same verdicts, for the comparison. `like_target` uses the training trials only.
- **Gain.** `inside_share` and `held_out_inside_share` of `mixed` minus `gradient` at the same rank and stop, on the trials where both searches succeed: `higher`, `lower` or `not_shown` (Holm p below 0.05). A row has a gain on a data set only if the two measures are `higher`. The gain of a model at one rank and stop is confirmed if the row has a gain on Lee2019_MI and on Cho2017.
- **Contrast.** The same comparison for `contrast_agrees`. `lower` means that the mixed direction loses a part of the expected left and right contrast.
- **Montage.** `inside_share` with the 20 sensorimotor electrodes minus all the electrodes, MDM, paired by subject (the trials are not the same). The 8 rows ({gradient, mixed} x rank x stop) of one data set are one Holm family. For Lee2019_MI, this comparison uses the 48 subjects of the two montages, and the other rows with 20 electrodes use 54 subjects. The absolute and gain verdicts with 20 electrodes are secondary: they do not enter in the confirmation.

Descriptive: the distance ratio mixed / gradient (median of a subject), the difference of the success rates, `gradient_cosine`, `map_correlation`, the median `held_out_d5_percentile` and the values of `mixed`.

### Results: gain and cost of the mixed direction

`mixed` minus `gradient` at the same rank and stop, on the trials where both searches succeed: mean of the subjects and 95 % interval. `Gain` is `yes` if the two measures are `higher`. The last four columns are descriptive.

| Data set, model | Rank, stop | Inside, training trials | Holm p | Inside, held-out trials | Holm p | Gain | `contrast_agrees` | Holm p | Verdict | Distance ratio | Success rate | `gradient_cosine` | `map_correlation` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | rank 1, `boundary` | +0.046 [+0.036; +0.057] | 1.5e-11 | +0.047 [+0.034; +0.060] | 2.4e-09 | yes | +0.006 [−0.023; +0.035] | 1 | `not_shown` | 1.03 | +0.016 | −0.06 | −0.02 |
| Lee2019_MI, MDM | rank 3, `boundary` | +0.072 [+0.060; +0.085] | 1.7e-14 | +0.063 [+0.049; +0.077] | 8.7e-12 | yes | −0.016 [−0.044; +0.012] | 0.98 | `not_shown` | 1.10 | +0.021 | −0.11 | −0.06 |
| Lee2019_MI, MDM | rank 1, `typical` | +0.061 [+0.048; +0.075] | 8.8e-12 | +0.071 [+0.056; +0.086] | 8.7e-12 | yes | +0.013 [−0.020; +0.045] | 1 | `not_shown` | 0.95 | +0.036 | −0.06 | −0.02 |
| Lee2019_MI, MDM | rank 3, `typical` | +0.119 [+0.102; +0.135] | 2.7e-18 | +0.126 [+0.102; +0.150] | 2.6e-13 | yes | −0.008 [−0.031; +0.015] | 1 | `not_shown` | 1.02 | +0.028 | −0.11 | −0.02 |
| Lee2019_MI, SPDNet | rank 1, `boundary` | +0.011 [+0.007; +0.016] | 3.1e-06 | +0.007 [+0.005; +0.009] | 7.4e-09 | yes | −0.011 [−0.035; +0.013] | 1 | `not_shown` | 1.07 | −0.005 | −0.05 | −0.00 |
| Lee2019_MI, SPDNet | rank 3, `boundary` | +0.012 [+0.008; +0.017] | 3.1e-06 | +0.007 [+0.005; +0.009] | 4.2e-08 | yes | −0.005 [−0.023; +0.013] | 1 | `not_shown` | 1.11 | +0.000 | −0.09 | −0.04 |
| Lee2019_MI, SPDNet | rank 1, `typical` | +0.019 [+0.013; +0.026] | 4.1e-07 | +0.013 [+0.008; +0.017] | 2.5e-07 | yes | −0.015 [−0.036; +0.005] | 0.57 | `not_shown` | 1.07 | −0.012 | −0.05 | −0.00 |
| Lee2019_MI, SPDNet | rank 3, `typical` | +0.020 [+0.013; +0.027] | 3.1e-06 | +0.012 [+0.009; +0.015] | 8.3e-10 | yes | −0.003 [−0.022; +0.016] | 1 | `not_shown` | 1.11 | −0.000 | −0.09 | −0.04 |
| Cho2017, MDM | rank 1, `boundary` | +0.065 [+0.053; +0.077] | 7.3e-15 | +0.050 [+0.038; +0.061] | 2.3e-11 | yes | −0.019 [−0.055; +0.017] | 0.61 | `not_shown` | 1.11 | +0.003 | −0.06 | −0.03 |
| Cho2017, MDM | rank 3, `boundary` | +0.066 [+0.052; +0.079] | 2.4e-13 | +0.046 [+0.032; +0.059] | 7.4e-09 | yes | −0.030 [−0.063; +0.004] | 0.32 | `not_shown` | 1.18 | +0.001 | −0.11 | −0.10 |
| Cho2017, MDM | rank 1, `typical` | +0.107 [+0.090; +0.124] | 1.1e-16 | +0.095 [+0.078; +0.112] | 7.4e-15 | yes | −0.019 [−0.056; +0.017] | 0.61 | `not_shown` | 1.03 | +0.015 | −0.06 | −0.02 |
| Cho2017, MDM | rank 3, `typical` | +0.131 [+0.109; +0.153] | 1.3e-15 | +0.105 [+0.082; +0.129] | 8.6e-12 | yes | −0.021 [−0.053; +0.012] | 0.61 | `not_shown` | 1.11 | +0.001 | −0.11 | −0.07 |
| Cho2017, SPDNet | rank 1, `boundary` | +0.016 [+0.011; +0.022] | 1.6e-06 | +0.013 [+0.006; +0.020] | 0.0013 | yes | −0.018 [−0.048; +0.011] | 0.84 | `not_shown` | 1.08 | −0.000 | −0.05 | −0.04 |
| Cho2017, SPDNet | rank 3, `boundary` | +0.016 [+0.008; +0.023] | 0.00015 | +0.013 [+0.005; +0.021] | 0.0027 | yes | −0.009 [−0.032; +0.013] | 0.84 | `not_shown` | 1.12 | +0.000 | −0.09 | −0.04 |
| Cho2017, SPDNet | rank 1, `typical` | +0.028 [+0.021; +0.034] | 4.4e-10 | +0.021 [+0.013; +0.029] | 4.2e-06 | yes | −0.018 [−0.046; +0.011] | 0.84 | `not_shown` | 1.07 | −0.005 | −0.05 | −0.04 |
| Cho2017, SPDNet | rank 3, `typical` | +0.027 [+0.014; +0.040] | 0.00015 | +0.022 [+0.009; +0.035] | 0.0024 | yes | −0.010 [−0.031; +0.012] | 0.84 | `not_shown` | 1.12 | +0.000 | −0.09 | −0.03 |

- **The gain is confirmed for the two models, at the two ranks and the two stops** (16 differences, all `higher`). For the MDM, the mixed direction adds 0.05 to 0.13 to the share inside the data. For the SPDNet, it adds 0.01 to 0.03 only, because the gradient is already inside.
- **Cost.** The flip distance is 0.95 to 1.18 times the distance of the gradient. `gradient_cosine` decreases by 0.05 to 0.11. The MDM fails less often (the success rate increases by up to 0.036), and the SPDNet fails a little more often at rank one (by up to 0.012).
- **Contrast.** No loss of the left and right contrast is shown. The intervals include a loss of up to 0.06, so a small loss is not excluded.
- `map_correlation` decreases in each row (by 0.00 to 0.10). The limits below expected an increase by construction, and the results do not show it.

### Results: plausibility of the mixed direction

| Data set, model | Direction, stop | Failed searches | Inside, training trials | Verdict | Inside, held-out trials | Verdict | Target neighbours, difference from the real trials | Verdict |
|---|---|---|---|---|---|---|---|---|
| Lee2019_MI, MDM | `mixed_rank1`, `boundary` | 8.7 % | 0.73 [0.69; 0.78] | `outside` | 0.82 [0.78; 0.86] | `inconclusive` | −0.06 [−0.09; −0.03] | `like_target` |
| Lee2019_MI, MDM | `mixed_rank3`, `boundary` | 1.6 % | 0.85 [0.80; 0.89] | `inconclusive` | 0.89 [0.85; 0.93] | `inside` | −0.05 [−0.09; −0.02] | `like_target` |
| Lee2019_MI, MDM | `mixed_rank1`, `typical` | 12.3 % | 0.41 [0.34; 0.47] | `outside` | 0.51 [0.45; 0.58] | `outside` | +0.06 [+0.04; +0.08] | `like_target` |
| Lee2019_MI, MDM | `mixed_rank3`, `typical` | 4.1 % | 0.65 [0.58; 0.72] | `outside` | 0.73 [0.68; 0.79] | `outside` | +0.07 [+0.05; +0.08] | `like_target` |
| Lee2019_MI, SPDNet | `mixed_rank1`, `boundary` | 0.5 % | 0.92 [0.89; 0.96] | `inside` | 0.93 [0.90; 0.97] | `inside` | −0.12 [−0.17; −0.08] | `inconclusive` |
| Lee2019_MI, SPDNet | `mixed_rank3`, `boundary` | 0.0 % | 0.93 [0.89; 0.96] | `inside` | 0.94 [0.90; 0.97] | `inside` | −0.13 [−0.17; −0.08] | `inconclusive` |
| Lee2019_MI, SPDNet | `mixed_rank1`, `typical` | 2.2 % | 0.92 [0.88; 0.95] | `inside` | 0.93 [0.90; 0.97] | `inside` | −0.09 [−0.13; −0.06] | `inconclusive` |
| Lee2019_MI, SPDNet | `mixed_rank3`, `typical` | 0.4 % | 0.93 [0.90; 0.97] | `inside` | 0.94 [0.90; 0.98] | `inside` | −0.10 [−0.14; −0.06] | `inconclusive` |
| Cho2017, MDM | `mixed_rank1`, `boundary` | 0.8 % | 0.88 [0.85; 0.91] | `inconclusive` | 0.92 [0.89; 0.94] | `inside` | −0.01 [−0.03; +0.01] | `like_target` |
| Cho2017, MDM | `mixed_rank3`, `boundary` | 0.0 % | 0.96 [0.94; 0.97] | `inside` | 0.97 [0.97; 0.98] | `inside` | −0.01 [−0.03; +0.01] | `like_target` |
| Cho2017, MDM | `mixed_rank1`, `typical` | 0.8 % | 0.70 [0.64; 0.77] | `outside` | 0.78 [0.71; 0.84] | `outside` | +0.07 [+0.06; +0.08] | `like_target` |
| Cho2017, MDM | `mixed_rank3`, `typical` | 0.1 % | 0.91 [0.88; 0.95] | `inside` | 0.94 [0.91; 0.97] | `inside` | +0.08 [+0.07; +0.09] | `like_target` |
| Cho2017, SPDNet | `mixed_rank1`, `boundary` | 0.0 % | 0.95 [0.93; 0.97] | `inside` | 0.96 [0.94; 0.97] | `inside` | −0.05 [−0.08; −0.03] | `like_target` |
| Cho2017, SPDNet | `mixed_rank3`, `boundary` | 0.0 % | 0.95 [0.94; 0.97] | `inside` | 0.96 [0.95; 0.97] | `inside` | −0.05 [−0.08; −0.03] | `like_target` |
| Cho2017, SPDNet | `mixed_rank1`, `typical` | 0.5 % | 0.95 [0.92; 0.97] | `inside` | 0.95 [0.94; 0.97] | `inside` | −0.03 [−0.06; −0.01] | `like_target` |
| Cho2017, SPDNet | `mixed_rank3`, `typical` | 0.0 % | 0.96 [0.95; 0.97] | `inside` | 0.97 [0.96; 0.97] | `inside` | −0.04 [−0.06; −0.01] | `like_target` |

- **MDM on Cho2017: `mixed_rank3` is inside the data and `like_target` at the two stops.** At the boundary, `gradient_rank3` has the same verdicts already. At the typical margin, `gradient_rank3` is `outside` for the training trials and `inconclusive` for the held-out trials.
- **MDM on Lee2019_MI: the mixed direction is not enough.** `mixed_rank3` is `inconclusive` at the boundary for the training trials (`inside` for the held-out trials) and `outside` at the typical margin.
- **One component is not enough for the MDM.** `mixed_rank1` is `outside` at the typical margin on the two data sets. At the boundary, no data set has the two measures `inside`.
- **SPDNet: all the rows are `inside`, as for the gradient** (section 25). The neighbours have the same verdicts as for the gradient: `like_target` on Cho2017, `inconclusive` on Lee2019_MI.

Median percentile of the held-out distance (`held_out_d5_percentile`, median of a subject, then mean of the subjects). A typical real trial has 0.5, and a smaller value is more central:

| Data set, model | Stop | `original` | `gradient_rank1` | `mixed_rank1` | `gradient_rank3` | `mixed_rank3` | `mixed` | `mixed`: inside, held-out trials |
|---|---|---|---|---|---|---|---|---|
| BNCI2014_001 (development), MDM | `boundary` | 0.68 | 0.78 | 0.64 | 0.70 | 0.42 | 0.23 | 0.98 |
| BNCI2014_001 (development), MDM | `typical` | 0.68 | 0.92 | 0.83 | 0.82 | 0.38 | 0.04 | 0.99 |
| BNCI2014_001 (development), SPDNet | `boundary` | 0.68 | 0.70 | 0.57 | 0.64 | 0.46 | 0.33 | 0.95 |
| BNCI2014_001 (development), SPDNet | `typical` | 0.68 | 0.78 | 0.61 | 0.65 | 0.32 | 0.09 | 0.98 |
| Lee2019_MI, MDM | `boundary` | 0.55 | 0.77 | 0.73 | 0.69 | 0.59 | 0.26 | 0.97 |
| Lee2019_MI, MDM | `typical` | 0.55 | 0.95 | 0.92 | 0.86 | 0.76 | 0.16 | 0.97 |
| Lee2019_MI, SPDNet | `boundary` | 0.55 | 0.55 | 0.52 | 0.53 | 0.50 | 0.40 | 0.95 |
| Lee2019_MI, SPDNet | `typical` | 0.55 | 0.58 | 0.53 | 0.54 | 0.48 | 0.29 | 0.96 |
| Cho2017, MDM | `boundary` | 0.47 | 0.64 | 0.49 | 0.54 | 0.30 | 0.08 | 0.99 |
| Cho2017, MDM | `typical` | 0.47 | 0.85 | 0.70 | 0.69 | 0.31 | 0.00 | 0.99 |
| Cho2017, SPDNet | `boundary` | 0.51 | 0.52 | 0.46 | 0.50 | 0.44 | 0.26 | 0.97 |
| Cho2017, SPDNet | `typical` | 0.51 | 0.56 | 0.45 | 0.51 | 0.40 | 0.10 | 0.98 |

- On Cho2017 (MDM), `mixed_rank3` is more central than a typical real trial (0.30 and 0.31, and 0.47 for the original trials). On Lee2019_MI (MDM), it is less central (0.59 and 0.76).
- `mixed` (full rank) has a share of 0.95 to 0.99 inside the data, but its median percentile is 0.00 to 0.40. It is thus more central than the real trials.

### Results: 20 sensorimotor electrodes (MDM)

`inside_share` with 20 electrodes minus all the electrodes, paired by subject:

| Data set | Direction, stop | Subjects | 20 minus all electrodes | Holm p | Verdict |
|---|---|---|---|---|---|
| Lee2019_MI | `gradient_rank1`, `boundary` | 48 | +0.068 [+0.030; +0.107] | 0.0016 | `higher` |
| Lee2019_MI | `gradient_rank1`, `typical` | 47 | +0.132 [+0.069; +0.196] | 0.00045 | `higher` |
| Lee2019_MI | `gradient_rank3`, `boundary` | 48 | +0.038 [+0.004; +0.072] | 0.029 | `higher` |
| Lee2019_MI | `gradient_rank3`, `typical` | 47 | +0.120 [+0.062; +0.178] | 0.00045 | `higher` |
| Lee2019_MI | `mixed_rank1`, `boundary` | 48 | +0.105 [+0.070; +0.140] | 1.4e-06 | `higher` |
| Lee2019_MI | `mixed_rank1`, `typical` | 47 | +0.189 [+0.127; +0.252] | 1.4e-06 | `higher` |
| Lee2019_MI | `mixed_rank3`, `boundary` | 48 | +0.075 [+0.048; +0.102] | 7.5e-06 | `higher` |
| Lee2019_MI | `mixed_rank3`, `typical` | 48 | +0.203 [+0.158; +0.249] | 6e-11 | `higher` |
| Cho2017 | `gradient_rank1`, `boundary` | 52 | +0.050 [+0.021; +0.079] | 0.0064 | `higher` |
| Cho2017 | `gradient_rank1`, `typical` | 52 | +0.085 [+0.031; +0.139] | 0.01 | `higher` |
| Cho2017 | `gradient_rank3`, `boundary` | 52 | +0.006 [−0.010; +0.021] | 0.47 | `not_shown` |
| Cho2017 | `gradient_rank3`, `typical` | 52 | +0.029 [−0.009; +0.068] | 0.27 | `not_shown` |
| Cho2017 | `mixed_rank1`, `boundary` | 52 | +0.052 [+0.029; +0.075] | 0.00021 | `higher` |
| Cho2017 | `mixed_rank1`, `typical` | 52 | +0.123 [+0.071; +0.175] | 0.00013 | `higher` |
| Cho2017 | `mixed_rank3`, `boundary` | 52 | +0.008 [+0.001; +0.015] | 0.077 | `not_shown` |
| Cho2017 | `mixed_rank3`, `typical` | 52 | +0.048 [+0.019; +0.076] | 0.0069 | `higher` |

- **The montage of 20 electrodes keeps the counterfactuals inside the data more often**: 8 rows of 8 on Lee2019_MI, 5 of 8 on Cho2017.

Secondary verdicts with 20 electrodes (they do not enter in the confirmation):

| Data set, model | Direction, stop | Failed searches | Inside, training trials | Verdict | Inside, held-out trials | Verdict | Target neighbours, difference from the real trials | Verdict |
|---|---|---|---|---|---|---|---|---|
| Lee2019_MI, 20 electrodes, MDM | `mixed_rank1`, `boundary` | 3.7 % | 0.84 [0.81; 0.88] | `inconclusive` | 0.90 [0.87; 0.92] | `inside` | −0.10 [−0.14; −0.06] | `inconclusive` |
| Lee2019_MI, 20 electrodes, MDM | `mixed_rank3`, `boundary` | 0.2 % | 0.92 [0.89; 0.95] | `inside` | 0.95 [0.93; 0.97] | `inside` | −0.10 [−0.14; −0.06] | `inconclusive` |
| Lee2019_MI, 20 electrodes, MDM | `mixed_rank1`, `typical` | 5.2 % | 0.60 [0.54; 0.66] | `outside` | 0.69 [0.64; 0.74] | `outside` | +0.05 [+0.04; +0.06] | `like_target` |
| Lee2019_MI, 20 electrodes, MDM | `mixed_rank3`, `typical` | 1.2 % | 0.85 [0.81; 0.90] | `inconclusive` | 0.90 [0.87; 0.94] | `inside` | +0.06 [+0.05; +0.07] | `like_target` |
| Cho2017, 20 electrodes, MDM | `mixed_rank1`, `boundary` | 0.7 % | 0.93 [0.92; 0.95] | `inside` | 0.96 [0.95; 0.97] | `inside` | −0.04 [−0.06; −0.01] | `like_target` |
| Cho2017, 20 electrodes, MDM | `mixed_rank3`, `boundary` | 0.0 % | 0.96 [0.95; 0.97] | `inside` | 0.98 [0.97; 0.98] | `inside` | −0.04 [−0.06; −0.01] | `like_target` |
| Cho2017, 20 electrodes, MDM | `mixed_rank1`, `typical` | 1.1 % | 0.83 [0.78; 0.88] | `inconclusive` | 0.88 [0.84; 0.91] | `inconclusive` | +0.07 [+0.06; +0.08] | `like_target` |
| Cho2017, 20 electrodes, MDM | `mixed_rank3`, `typical` | 0.0 % | 0.96 [0.94; 0.98] | `inside` | 0.97 [0.97; 0.98] | `inside` | +0.07 [+0.06; +0.08] | `like_target` |

| Data set, model | Rank, stop | Inside, training trials | Holm p | Inside, held-out trials | Holm p | Gain | `contrast_agrees` | Holm p | Verdict | Distance ratio | Success rate | `gradient_cosine` | `map_correlation` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Lee2019_MI, 20 electrodes, MDM | rank 1, `boundary` | +0.083 [+0.065; +0.102] | 4.7e-12 | +0.069 [+0.053; +0.086] | 4.8e-11 | yes | −0.038 [−0.064; −0.012] | 0.014 | `lower` | 1.05 | +0.023 | −0.10 | −0.05 |
| Lee2019_MI, 20 electrodes, MDM | rank 3, `boundary` | +0.102 [+0.076; +0.127] | 1.3e-10 | +0.078 [+0.056; +0.101] | 5.2e-09 | yes | −0.010 [−0.031; +0.010] | 0.65 | `not_shown` | 1.10 | +0.016 | −0.16 | −0.06 |
| Lee2019_MI, 20 electrodes, MDM | rank 1, `typical` | +0.126 [+0.104; +0.148] | 2.2e-15 | +0.135 [+0.111; +0.159] | 8e-15 | yes | −0.042 [−0.067; −0.016] | 0.0082 | `lower` | 0.97 | +0.040 | −0.10 | −0.05 |
| Lee2019_MI, 20 electrodes, MDM | rank 3, `typical` | +0.201 [+0.164; +0.238] | 1.2e-14 | +0.186 [+0.143; +0.229] | 3.8e-11 | yes | −0.007 [−0.026; +0.012] | 0.65 | `not_shown` | 0.98 | +0.023 | −0.16 | −0.04 |
| Cho2017, 20 electrodes, MDM | rank 1, `boundary` | +0.069 [+0.057; +0.080] | 9.1e-16 | +0.051 [+0.041; +0.062] | 2.9e-13 | yes | −0.000 [−0.039; +0.038] | 1 | `not_shown` | 1.09 | +0.008 | −0.10 | −0.04 |
| Cho2017, 20 electrodes, MDM | rank 3, `boundary` | +0.069 [+0.053; +0.084] | 9.2e-12 | +0.051 [+0.037; +0.064] | 1.2e-09 | yes | −0.026 [−0.054; +0.002] | 0.29 | `not_shown` | 1.14 | +0.003 | −0.16 | −0.10 |
| Cho2017, 20 electrodes, MDM | rank 1, `typical` | +0.147 [+0.125; +0.170] | 4.6e-17 | +0.133 [+0.111; +0.155] | 2.8e-16 | yes | −0.002 [−0.040; +0.037] | 1 | `not_shown` | 1.02 | +0.012 | −0.10 | −0.04 |
| Cho2017, 20 electrodes, MDM | rank 3, `typical` | +0.151 [+0.117; +0.186] | 9.2e-12 | +0.115 [+0.084; +0.147] | 2.1e-09 | yes | −0.022 [−0.049; +0.004] | 0.29 | `not_shown` | 1.05 | +0.006 | −0.16 | −0.08 |

- With 20 electrodes, `mixed_rank3` is `inside` at the boundary on the two data sets. At the typical margin, it is `inside` on Cho2017. On Lee2019_MI, it is `inconclusive` for the training trials and `inside` for the held-out trials.
- **At rank one on Lee2019_MI, the mixed direction loses a part of the expected contrast** (−0.04, `lower` at the two stops). This loss is not shown at rank three or on Cho2017.
- The montage has fewer electrodes and a more accurate MDM (section 23). This batch has no control montage, so it does not separate the number of the electrodes from their position.

### Results: development data set

These rows selected the direction, so they do not confirm it.

| Data set, model | Direction, stop | Failed searches | Inside, training trials | Verdict | Inside, held-out trials | Verdict | Target neighbours, difference from the real trials | Verdict |
|---|---|---|---|---|---|---|---|---|
| BNCI2014_001 (development), MDM | `mixed_rank1`, `boundary` | 0.6 % | 0.84 [0.75; 0.92] | `inconclusive` | 0.85 [0.78; 0.92] | `inconclusive` | −0.13 [−0.25; −0.02] | `inconclusive` |
| BNCI2014_001 (development), MDM | `mixed_rank3`, `boundary` | 0.0 % | 0.95 [0.93; 0.97] | `inside` | 0.95 [0.93; 0.97] | `inside` | −0.13 [−0.24; −0.02] | `inconclusive` |
| BNCI2014_001 (development), MDM | `mixed_rank1`, `typical` | 1.5 % | 0.59 [0.42; 0.77] | `outside` | 0.62 [0.45; 0.79] | `outside` | +0.07 [+0.03; +0.12] | `like_target` |
| BNCI2014_001 (development), MDM | `mixed_rank3`, `typical` | 0.0 % | 0.91 [0.83; 0.99] | `inconclusive` | 0.92 [0.86; 0.98] | `inside` | +0.08 [+0.04; +0.11] | `like_target` |
| BNCI2014_001 (development), SPDNet | `mixed_rank1`, `boundary` | 0.2 % | 0.91 [0.87; 0.94] | `inside` | 0.91 [0.87; 0.95] | `inside` | −0.19 [−0.32; −0.05] | `inconclusive` |
| BNCI2014_001 (development), SPDNet | `mixed_rank3`, `boundary` | 0.0 % | 0.95 [0.93; 0.96] | `inside` | 0.94 [0.92; 0.95] | `inside` | −0.20 [−0.35; −0.06] | `inconclusive` |
| BNCI2014_001 (development), SPDNet | `mixed_rank1`, `typical` | 2.2 % | 0.85 [0.75; 0.94] | `inconclusive` | 0.86 [0.77; 0.95] | `inconclusive` | −0.05 [−0.11; +0.00] | `inconclusive` |
| BNCI2014_001 (development), SPDNet | `mixed_rank3`, `typical` | 2.0 % | 0.97 [0.97; 0.98] | `inside` | 0.97 [0.96; 0.97] | `inside` | −0.07 [−0.14; +0.00] | `inconclusive` |

| Data set, model | Rank, stop | Inside, training trials | Holm p | Inside, held-out trials | Holm p | Gain | `contrast_agrees` | Holm p | Verdict | Distance ratio | Success rate | `gradient_cosine` | `map_correlation` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BNCI2014_001 (development), MDM | rank 1, `boundary` | +0.155 [+0.074; +0.236] | 0.0045 | +0.132 [+0.055; +0.210] | 0.0085 | yes | −0.043 [−0.076; −0.010] | 0.071 | `not_shown` | 1.04 | +0.017 | −0.08 | −0.05 |
| BNCI2014_001 (development), MDM | rank 3, `boundary` | +0.147 [+0.062; +0.231] | 0.0045 | +0.133 [+0.055; +0.212] | 0.0085 | yes | −0.019 [−0.048; +0.010] | 0.32 | `not_shown` | 1.09 | +0.001 | −0.14 | −0.07 |
| BNCI2014_001 (development), MDM | rank 1, `typical` | +0.194 [+0.144; +0.245] | 8.2e-05 | +0.181 [+0.118; +0.243] | 0.00063 | yes | −0.043 [−0.077; −0.008] | 0.071 | `not_shown` | 0.95 | +0.038 | −0.08 | −0.04 |
| BNCI2014_001 (development), MDM | rank 3, `typical` | +0.281 [+0.162; +0.400] | 0.0018 | +0.271 [+0.155; +0.387] | 0.002 | yes | −0.020 [−0.049; +0.009] | 0.32 | `not_shown` | 1.00 | +0.006 | −0.14 | −0.04 |
| BNCI2014_001 (development), SPDNet | rank 1, `boundary` | +0.089 [+0.030; +0.148] | 0.024 | +0.089 [+0.036; +0.142] | 0.011 | yes | +0.063 [−0.090; +0.216] | 1 | `not_shown` | 1.17 | −0.002 | −0.09 | −0.03 |
| BNCI2014_001 (development), SPDNet | rank 3, `boundary` | +0.073 [+0.025; +0.121] | 0.024 | +0.070 [+0.032; +0.108] | 0.011 | yes | +0.078 [−0.094; +0.249] | 1 | `not_shown` | 1.22 | +0.000 | −0.15 | −0.06 |
| BNCI2014_001 (development), SPDNet | rank 1, `typical` | +0.132 [+0.060; +0.205] | 0.012 | +0.133 [+0.061; +0.206] | 0.011 | yes | +0.062 [−0.092; +0.215] | 1 | `not_shown` | 1.16 | −0.001 | −0.09 | −0.04 |
| BNCI2014_001 (development), SPDNet | rank 3, `typical` | +0.109 [+0.036; +0.182] | 0.024 | +0.110 [+0.045; +0.175] | 0.011 | yes | +0.086 [−0.095; +0.266] | 1 | `not_shown` | 1.21 | +0.000 | −0.15 | −0.04 |

Figure: `figures/42-direction-mixte.png` (`inside_share` of the gradient and of the mixed direction).

### Confounds and limits

- `L` points to the mean of the target trials, and the plausibility measures favour the points near this mean (section 25). A gain is thus expected in part by construction. The absolute verdict `like_target` has the same limit. The held-out measure removes the use of the same trials, not this geometric effect. The median percentile shows if the counterfactuals are more central than the real trials (0.5).
- The held-out trials also give the level of the stop `typical` (one median margin, the same for all the directions). A real test trial has one reference trial less than a counterfactual (about 28 against 29 on BNCI2014_001), which favours the counterfactual a little. This effect is the same for `gradient` and `mixed`.
- `L` contains the difference between the classes, so a higher `map_correlation` is also expected by construction.
- The mixed direction explains the decision and the data together. It is less faithful to the model alone than `G`, and `gradient_cosine` measures this.

### Jobs and tables

| Job | BNCI2014_001 | Lee2019_MI | Cho2017 | Lee2019_MI, 20 electrodes | Cho2017, 20 electrodes |
|---|---|---|---|---|---|
| Prefix of the job name | none | `lee2019-mi-` | `cho2017-` | `lee2019-mi-sensorimotor20-` | `cho2017-sensorimotor20-` |
| `mdm-mixed-directions` | 90 | 480 | 520 | 540 | 520 |
| `spdnet-mixed-directions` | 135 | 720 | 780 | none | none |

`scripts.sweeps.merge_results` writes `<prefix>_<model>_mixed_directions_{trials,real,maps,splits}`, and `scripts.sweeps.mixed_directions_summary` writes `mixed_directions_{subjects,comparisons,verdicts}.csv`. The column `role` of the last two tables is `development`, `confirmation` or `montage`.

The tables of the trials and of the maps of Lee2019_MI and Cho2017 (`{lee2019_mi,cho2017}_*_mixed_directions_{trials,maps}.csv.gz`, 96 MB) are too large for the repository. They are on the cluster in `<batch 16 directory>/merge-output/`. `mixed_directions_summary` needs the trial tables, and no script reads the maps. All the other tables are in the repository.

Commands. `SWEEP_DATA` needs `covariances.npz`, `lee2019-mi-covariances.npz`, `cho2017-covariances.npz` and the covariances of the sensorimotor montage of section 23:

```bash
source scripts/sweeps/slurm/environment.sh
mkdir -p sweep-logs
sbatch --job-name=sweeps-batch-16-bnci --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    spdnet-mixed-directions mdm-mixed-directions
jobs="lee2019-mi-spdnet-mixed-directions cho2017-spdnet-mixed-directions"
jobs="$jobs lee2019-mi-mdm-mixed-directions cho2017-mdm-mixed-directions"
jobs="$jobs lee2019-mi-sensorimotor20-mdm-mixed-directions cho2017-sensorimotor20-mdm-mixed-directions"
sbatch --job-name=sweeps-batch-16 --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch $jobs
sbatch --dependency=afterany:<sweep job> --job-name=sweeps-batch-16-resume --time=03:00:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch $jobs
python -m scripts.sweeps.merge_results --results-directory <results> --output-directory results/sweeps
python -m scripts.sweeps.mixed_directions_summary --results-directory results/sweeps
```

`<results>` must hold the result directories of all the earlier jobs, as in section 25.

## 27. One hand against the feet (`*_feet_*_explanation_checks_*`, `class_power_differences.csv`, `class_pairs_*`)

The definitions, the criteria and the readings of this section were fixed before the computation.

The earlier sections use the left hand and the right hand only. Imagery of the feet has another place on the scalp: the midline, near Cz. So a correct explanation must change its place and its sign when the pair of classes changes. The trials of the feet are in the same recordings of BNCI2014_001 (72 trials per class and session).

Questions:

1. **Place.** Does the map follow the hand (C3 for the right hand, C4 for the left hand), and does it go to the midline when a class is the feet?
2. **Sign.** Does the counterfactual change the power of the hand area and of the midline in the expected directions?

### Definitions

The three pairs are left hand and right hand (section 25, not computed again), right hand and feet (`BNCI2014_001-right-hand-feet`), and left hand and feet (`BNCI2014_001-left-hand-feet`). The preparation, the models, the splits, the network seeds, the directions, the stops and the control are those of section 25. The models are trained again for each pair. The tongue is not used.

Areas: the left area is C3, FC3, C5, C1 and CP3, the right area is C4, FC4, C2, C6 and CP4, and the midline is FCz, Cz and CPz.

The energy of a map is the energy of the weighted components 1 to 3 of `G` (section 25) minus the energy of the random axis for the same trials. For one subject:

- `follows_the_hand` = (left area - right area) for the pair right hand and feet, minus the same difference for the pair left hand and feet. It is expected positive.
- `midline_gain` = midline energy (mean of the two pairs with the feet) minus the midline energy of the pair of the two hands. It is expected positive.

Contrast of a counterfactual: `L(X)` = change of C3 minus change of Cz in dB for the right hand and the feet, and change of C4 minus change of Cz for the left hand and the feet. Imagery of a hand decreases the power of the hand area on the other side, and imagery of the feet decreases the power of the midline. So L is expected positive for the target `feet` and negative for a target hand. `contrast_agrees`, `map_correlation` and `group_contrast_agrees` (the areas in place of the electrodes) are then those of section 25.

`class_power_differences.csv` has the power difference between the classes at each electrode, from all the trials and without a model. It shows if the expected difference exists in the data.

### Criteria

The unit is the subject (9 subjects), with 95 % Student intervals. Each Holm family is inside one model. A difference is significant when its Holm p-value is below 0.05.

- **Place.** `follows_the_hand` and `midline_gain`, for the pattern and the filter: one family of 4 rows, `higher`, `lower` or `not_shown`.
- **Sign.** `contrast_agrees` of `gradient_rank1` and `gradient_rank3` at the two stops, mean of the two pairs with the feet, minus the random axis: one family of 4 rows, `above_control`, `below_control` or `not_shown`. The same comparison for `map_correlation` is a second family.

Descriptive: each pair alone, the components 1, 2 and 3, the single electrodes C3, C4 and Cz (`_single`), `group_contrast_agrees`, the accuracy and the measures of the trials.

### Readings fixed before the results

- **The map moves with the task** (for one model): `follows_the_hand` and `midline_gain` are both `higher` for the pattern.
- **The map follows the hand only**: `follows_the_hand` is `higher`, and `midline_gain` is not. This can come from the data: imagery of the feet can also increase the power of the hand areas (Pfurtscheller et al., NeuroImage 31, 153-159, 2006, doi 10.1016/j.neuroimage.2005.12.003). Then the hand areas separate the classes, and the midline is not necessary.
- **The map does not follow the hand**: `follows_the_hand` is `not_shown` or `lower` for the pattern. This is evidence against the use of the map as a place on the scalp, if the trials show the difference and the model is accurate.
- If the trials do not show the expected difference on the midline, a missing `midline_gain` or a missing contrast is a property of the data and not an error of the explanation.
- `not_shown` with 9 subjects does not show that there is no effect.

### Results: place

Mean of the 9 subjects and 95 % interval, with the Holm p-value. The row `trials` has the squared power difference of the trials (sum 1), without a model and without the random axis.

| Model | Map | `follows_the_hand` | Holm p | Verdict | `midline_gain` | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| MDM | pattern | +0.28 [+0.09; +0.47] | 0.034 | `higher` | +0.02 [−0.05; +0.09] | 0.50 | `not_shown` |
| MDM | filter | +0.34 [+0.05; +0.63] | 0.081 | `not_shown` | +0.11 [−0.06; +0.28] | 0.36 | `not_shown` |
| SPDNet | pattern | +0.25 [+0.07; +0.43] | 0.053 | `not_shown` | +0.03 [−0.00; +0.06] | 0.19 | `not_shown` |
| SPDNet | filter | +0.23 [−0.02; +0.48] | 0.19 | `not_shown` | +0.11 [−0.02; +0.23] | 0.19 | `not_shown` |
| trials | power | +0.29 [+0.09; +0.48] | none | descriptive | +0.03 [−0.02; +0.07] | none | descriptive |

- **MDM: the map follows the hand only** (second reading). The value is positive for the 9 subjects. It is a difference between two pairs: the pattern is on the left side for the right hand (+0.21 [+0.09; +0.33], 8 of 9 subjects), but it is not clearly on the right side for the left hand (−0.07 [−0.21; +0.06], 6 of 9 subjects). In the trials, the left-hand pair is not on the right side either (+0.05 [−0.10; +0.19]).
- **SPDNet: `follows_the_hand` is not shown** (Holm p = 0.053). The value is close to the value of the MDM, and it is positive for 8 of 9 subjects. The third reading applies: the trials show the difference and the model is accurate, so this is evidence against the use of the SPDNet pattern as a place on the scalp. This evidence is weak, because the p-value is near the threshold and there are 9 subjects.
- **The gain on the midline is `not_shown`, which does not show that it is absent.** For the filter, it is positive for 9 (MDM) and 8 (SPDNet) of 9 subjects, with wide intervals.
- **The trials do not show a decrease on the midline.** From the hand to the feet, the mean power increases at all the 22 electrodes: at C3 by 0.64 dB [+0.17; +1.11] (right hand), at C4 by 0.65 dB [+0.12; +1.19] (left hand), and at Cz by 0.26 dB [+0.01; +0.51] and 0.31 dB [−0.01; +0.62]. So the expected decrease at Cz does not exist in this band (7-35 Hz), and the missing `midline_gain` is a property of the data (fourth reading). The two measures of the place have almost the same values in the trials and in the patterns.
- The trials alone do not tell if the hand areas lose power with the hand or gain power with the feet: there is no rest period in the epochs.

### Results: sign

Mean of the two pairs with the feet, minus the random axis, at the stop `boundary`. The rows of the stop `typical` have the same verdicts, and their means differ by at most 0.03.

| Model | Direction | `contrast_agrees`, share | Minus control | Holm p | Verdict | `map_correlation` minus control | Holm p | Verdict |
|---|---|---|---|---|---|---|---|---|
| MDM | `gradient_rank1` | 0.74 | +0.23 [−0.02; +0.49] | 0.15 | `not_shown` | +0.67 [+0.57; +0.78] | < 0.001 | `above_control` |
| MDM | `gradient_rank3` | 0.78 | +0.27 [+0.02; +0.52] | 0.15 | `not_shown` | +0.78 [+0.69; +0.88] | < 0.001 | `above_control` |
| SPDNet | `gradient_rank1` | 0.68 | +0.17 [−0.01; +0.35] | 0.12 | `not_shown` | +0.35 [+0.20; +0.51] | 0.002 | `above_control` |
| SPDNet | `gradient_rank3` | 0.76 | +0.24 [+0.08; +0.40] | 0.028 | `above_control` | +0.51 [+0.33; +0.70] | < 0.001 | `above_control` |

- **The expected sign is shown for the SPDNet with 3 components only.** The three other directions have positive means and no significant difference.
- **The power change agrees with the difference between the classes in the trials of the subject**, for the two models, the two directions and the two stops.
- A positive contrast does not mean that the power of Cz decreases: in the trials, the power of the two electrodes increases, and the power of the hand area increases more.

Accuracy (80/20 splits): MDM 0.73 (two hands), 0.83 (right hand and feet) and 0.81 (left hand and feet); SPDNet 0.77, 0.87 and 0.88. Failed searches of `gradient_rank1` of the MDM (mean over the subjects): 5.8 % and 1.6 % at the boundary (left hand, right hand), 14.7 % and 6.8 % at the typical margin. The SPDNet has none.

### Computed after the results

This observation was not in the protocol, so it is descriptive. The trials of a subject do not always have the expected contrast. It is positive in 14 of the 18 cases (subject, pair with the feet), and negative for subject 2 (two pairs), subject 5 (left hand) and subject 8 (right hand). At the boundary, the mean share of `contrast_agrees` is:

| Model | Direction | Expected contrast in the trials (14 cases) | Opposite contrast in the trials (4 cases) |
|---|---|---|---|
| MDM | `gradient_rank1` | 0.89 | 0.20 |
| MDM | `gradient_rank3` | 0.96 | 0.14 |
| SPDNet | `gradient_rank1` | 0.78 | 0.36 |
| SPDNet | `gradient_rank3` | 0.88 | 0.34 |

So the counterfactuals mostly follow the trials of the subject, also when these trials are opposite to the expected contrast. This is clearer for the MDM than for the SPDNet. This explains a part of the wide intervals. The test trials are a part of these trials.

The figure is `figures/43-mains-et-pieds.png` (`scripts.sweeps.class_pairs_figure`).

### Confounds and limits

- The three pairs share trials: each hand is in two pairs. The comparisons are between pairs of the same subjects, not between independent data.
- Volume conduction mixes the areas: C1 and C2 are near Cz.
- The models learn from the trials, so a map that agrees with the trials is faithful to the data. This is not a proof of the physiological source.
- There is one data set with 9 subjects, and no replication.

### Jobs and tables

| Job | Tasks |
|---|---|
| `left-hand-feet-mdm-explanation-checks`, `right-hand-feet-mdm-explanation-checks` | 90 each |
| `left-hand-feet-spdnet-explanation-checks`, `right-hand-feet-spdnet-explanation-checks` | 135 each |

```bash
source scripts/sweeps/slurm/environment.sh
for hand in left right; do
    "$SWEEP_PYTHON" -m scripts.sweeps.prepare_covariances --dataset "BNCI2014_001-$hand-hand-feet"
done
sbatch --job-name=sweeps-batch-17 --time=01:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    left-hand-feet-spdnet-explanation-checks right-hand-feet-spdnet-explanation-checks \
    left-hand-feet-mdm-explanation-checks right-hand-feet-mdm-explanation-checks
python -m scripts.sweeps.merge_results --results-directory <results> --output-directory results/sweeps
python -m scripts.sweeps.class_power_differences --output-directory results/sweeps
python -m scripts.sweeps.class_pairs_summary --results-directory results/sweeps
```

The preparation runs in a job, not on the login node.

## 28. A simulated source with a known place (`simulated_sources_*`)

The definitions, the criteria and the readings of this section were fixed before the computation. Only the accuracies of the calibration below were known.

The earlier sections compare the maps with the anatomy or with the trials. The true source of the class difference is not known in real recordings, so they cannot show that a map is correct. Here, the class difference is a simulated source added to real trials. So the place of the source, its number (one) and the exact counterfactual of each trial are known.

Questions:

1. **Place.** Does the strongest component of the margin gradient show the place of the source? Is the pattern better than the filter for this?
2. **Counterfactual.** Does the rank-one direction point to the exact counterfactual of the trial, and does it do so better than the full gradient and the geodesic to the class mean?

### Definitions

**Trials.** The trials are those of the two hands of BNCI2014_001 (288 per subject). The simulated classes are drawn at random in each session and hand, so the imagined hand does not separate them. There are 10 draws, and each draw has its own 80/20 split.

**Source.** Trial i is `x_i + g_i p s_i`. `x_i` is the real signal, and `s_i` is a simulated oscillation between 8 and 13 Hz with an expected variance of 1. `p` is the potential of a radial dipole at the 22 electrodes, from the spherical head model of MNE, relative to the left mastoid. The dipole is at 80 % of the head radius, under C3, C4, Cz, Fz or Pz (5 sites, one source at a time).

**Classes.** Every trial has the source, and the class changes its power only. In dB, the power is the median power, plus a normal random number with a standard deviation of 2 dB, plus D/2 (class `strong_source`) or minus D/2 (class `weak_source`). D is the contrast. With the median power, the mean power of the trials increases by 3 dB at the electrode where the source is strongest. The power of one electrode has a standard deviation of 1.2 dB over the real trials of one class and session. A source varies more than a mixture of sources, so the simulation uses 2 dB.

**Exact counterfactual.** `X*` is the covariance of the same trial (same `x_i`, `s_i` and random number) with the source power of the other class. `scripts/sweeps/simulated_sources.py` computes it exactly from the covariance of the 23 signals `[x_i; s_i]`.

**Models and directions.** The MDM and the SPDNet (network seed 42), the directions, the stops, the control and the search are those of section 25. All the correctly classified test trials are used.

**Measures**, means over the trials:

- `identified`: share of the trials where the normalised map is more similar (absolute cosine) to the normalised pattern of the true source than to the patterns of the four other sites. The map is the pattern or the filter of one component of `G`. The control is the random axis of the same trial.
- `truth_cosine`: cosine between the direction `S` and the direction `L*` of the geodesic from `C` to `X*`, in the whitened coordinates of `C`. It is 1 when the counterfactual moves toward the exact counterfactual, 0 when it is orthogonal, and it does not depend on the stop.
- Descriptive: `similarity` (the cosine of `identified`), `sign_agrees` (sign of the eigenvalue), `component_share` (`lambda_j^2 / ||G||^2`), `remaining_distance` (`delta(X, X*) / delta(C, X*)`), `power_correlation` (power changes of `X` and `X*`), `true_rank_one_share` (`L*` has not exactly the rank one, because the source has a random correlation with the trial), and `trials_identify` (the site that the power difference of the training trials shows, without a model).

### Calibration

The first design had the source in one class only. The accuracy of the MDM was then 0.95 with an increase of 0.5 dB, against 0.73 for the two hands, so this design was too easy and it was replaced. No map was computed with it. Its code is not in the repository. In the second design, the contrast is the only free setting. The rule is: the contrast of the calibration grid with the mean accuracy of the MDM that is nearest to 0.73. The calibration uses the draws 100 to 102, which the sweep does not use, and only the accuracy.

| D (dB) | 0 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| MDM | 0.50 | 0.56 | 0.65 | 0.73 | 0.81 | 0.91 |
| SPDNet | 0.50 | 0.54 | 0.62 | 0.71 | 0.78 | 0.89 |

`scripts.sweeps.simulated_sources_calibration` writes these values in `simulated_sources_calibration.csv`. So the criteria use D = 3 dB. The sweep also has D = 0 (no class difference) and D = 6 dB.

### Criteria

The unit is the subject (9 subjects, mean of the 5 sites and 10 draws), with 95 % Student intervals. The criteria use D = 3 dB. Each Holm family is inside one model. A difference is significant when its Holm p-value is below 0.05.

- **Place**, `identified` of the component 1: pattern minus the random axis, filter minus the random axis, pattern minus filter, and pattern minus the same pattern with D = 0. One family of 4 rows.
- **Counterfactual**, `truth_cosine` of `gradient_rank1`: minus the random axis, minus the geodesic to the class mean (`reference`), minus the full gradient. One family of 3 rows.

Descriptive: each site, the components 2 and 3, the contrasts 0 and 6 dB, and the other measures.

### Readings fixed before the results

- **The explanation finds the source** (for one model): the pattern is `above_control` and `higher` than with D = 0, and `truth_cosine` is `above_control`.
- **The map shows a strong source, not the class difference**: the pattern is `above_control`, but not `higher` than with D = 0. With D = 0, the source has the same power in the two classes.
- **The pattern is the map to show** if it is `higher` than the filter. This is the result that Haufe et al. (2014) give for linear models. If it is `lower`, the filter shows the place better, and the maps of the earlier sections must be read with this limit.
- **One component is sufficient when the truth has one source** if `truth_cosine` of `gradient_rank1` is `higher` than the full gradient, or if the difference is `not_shown` with a small interval.
- **The explanation does not find the source**: the pattern is `not_shown` or `below_control`. Then the maps on real trials are not evidence for a place, also when they agree with the anatomy.
- The size of `identified` matters as well as the verdict. A value above the control but below 0.5 means that the map of a single trial is wrong in most trials.
- `not_shown` with 9 subjects does not show that there is no effect.

### Results: place

Contrast D = 3 dB, component 1, mean of the 9 subjects and 95 % interval. The accuracy is 0.72 (MDM) and 0.69 (SPDNet).

| `identified` | MDM | Holm p | Verdict | SPDNet | Holm p | Verdict |
|---|---|---|---|---|---|---|
| pattern (value) | 1.00 | none | descriptive | 0.89 | none | descriptive |
| filter (value) | 0.91 | none | descriptive | 0.67 | none | descriptive |
| pattern minus the random axis | +0.72 [+0.70; +0.73] | < 0.001 | `above_control` | +0.60 [+0.55; +0.65] | < 0.001 | `above_control` |
| filter minus the random axis | +0.69 [+0.67; +0.72] | < 0.001 | `above_control` | +0.46 [+0.41; +0.50] | < 0.001 | `above_control` |
| pattern minus filter | +0.09 [+0.07; +0.12] | < 0.001 | `higher` | +0.22 [+0.17; +0.27] | < 0.001 | `higher` |
| pattern minus pattern with D = 0 | +0.68 [+0.60; +0.76] | < 0.001 | `higher` | +0.60 [+0.53; +0.67] | < 0.001 | `higher` |

- **The explanations of the two models find the place of the source** (first reading, with the results of the next table). The pattern of the MDM identifies the site in almost all the trials (in one of the 450 tasks, one trial fails). The pattern of the SPDNet identifies it in 89 % of the trials (73 % for the subject with the lowest value).
- **The map shows the class difference, not only a strong source.** With D = 0, the same source is in all the trials, and the pattern identifies it in 0.32 (MDM) and 0.29 (SPDNet) of the trials, near the random axis (0.28).
- **The pattern is the map to show for a source of this type.** It is `higher` than the filter for the two models. This is expected in part, because the measure compares each map with the pattern of a source. The simulation does not settle the comparison on the real trials (section 22), and it does not remove the reading of section 27 about the pattern of the SPDNet. The filter of the SPDNet fails for the sites Cz (0.29) and Pz (0.33).
- **The components 2 and 3 do not show the source**: their patterns identify it in 0.17 and 0.18 (MDM) and 0.24 and 0.24 (SPDNet) of the trials, not more than the random axis.
- The random axis is above 0.20, the value of a random choice between the 5 sites. The source is a part of `C`, and `C` gives its shape to every pattern `C^1/2 u`.
- The sign of the component 1 is correct in 100 % (MDM) and 98.7 % (SPDNet) of the trials.

### Results: counterfactual

`truth_cosine` at D = 3 dB, mean of the 9 subjects. The rank-one direction of the exact counterfactual itself has a cosine of 0.998 (square root of `true_rank_one_share`).

| Direction | MDM | SPDNet |
|---|---|---|
| `gradient_rank1` | 0.98 | 0.69 |
| `gradient_rank3` | 0.93 | 0.53 |
| `gradient` | 0.86 | 0.42 |
| `reference` (geodesic to the class mean) | 0.30 | 0.30 |
| `random_rank1` | 0.04 | 0.03 |

| `gradient_rank1` minus | MDM | Holm p | Verdict | SPDNet | Holm p | Verdict |
|---|---|---|---|---|---|---|
| random axis | +0.95 [+0.94; +0.95] | < 0.001 | `above_control` | +0.66 [+0.61; +0.71] | < 0.001 | `above_control` |
| geodesic | +0.68 [+0.66; +0.71] | < 0.001 | `higher` | +0.39 [+0.33; +0.45] | < 0.001 | `higher` |
| full gradient | +0.12 [+0.11; +0.14] | < 0.001 | `higher` | +0.27 [+0.23; +0.31] | < 0.001 | `higher` |

- **One component is sufficient when the truth has one source.** It is also more correct: the other components of the gradient move the counterfactual away from the exact one. This is expected, because the simulated class difference has the rank one.
The next two observations use `remaining_distance`, which is descriptive.

- **The geodesic to the class mean is not close to the exact counterfactual.** At the boundary, its counterfactual is 2.3 (MDM) and 2.2 (SPDNet) times as far from `X*` as the original trial (`remaining_distance`). It replaces the properties of the trial that do not depend on the class. For `gradient_rank1`, this value is 0.56 and 0.88.
- **For the SPDNet, the typical margin goes too far**: `remaining_distance` of `gradient_rank1` is 1.13 at this stop, so the counterfactual is farther from `X*` than the original trial. For the MDM it is 0.80, and with D = 6 dB it is 0.38 (MDM) and 0.56 (SPDNet).

### Computed after the results

These values were not in the protocol, so they are descriptive.

- **Cost of the rank one.** For each subject, the ratio is the mean distance of `gradient_rank1` divided by the mean distance of `gradient`, at the boundary. The table has the mean of this ratio over the subjects. The values of the two hands come from the trial tables of section 25, with the trials where the two searches succeed.

| Model | D = 0 | D = 3 dB | D = 6 dB | Two hands |
|---|---|---|---|---|
| MDM | 2.15 | 1.07 | 0.97 | 1.76 |
| SPDNet | 2.17 | 1.89 | 1.45 | 1.96 |

  So the cost of the rank one is small for the MDM when one source separates the classes clearly. It is high when the class difference is weak, also with one source. The ratio of the two hands thus does not tell if their difference has several sources.
- Check of the simulation (its script is not in the repository): with labels permuted after the simulation, the MDM has an accuracy of 0.49 and the pattern identifies the site in 0.44 of the trials (30 tasks, against 0.99 with the correct labels). The source remains the most variable part of these trials, which can explain a value above the random axis.

The figure is `figures/44-source-simulee.png` (`scripts.sweeps.simulated_sources_figure`).

### Confounds and limits

- The simulation has one radial dipole in a spherical head. A real source can be tangential or extended, and then its largest potential is not above it.
- The source is independent of the rest of the signal, and its place does not change between the trials.
- The power difference between the classes, without a model, identifies the site in all the tasks (`trials_identify`). So the five sites are easy to separate, and this test is favourable.
- The explanation gives one map for each trial, but these maps are not independent. The gradient of the MDM depends mostly on the two class means, and each mean uses about 115 training trials. So the maps of the MDM mostly repeat the information of the training trials.
- The five sites are the only candidates of `identified`. A different set of sites changes its values, but the control has the same candidates.
- The test shows if the method finds a source of this type. It does not show the source of the real class difference.

### Job and tables

The job `simulated-sources` has 900 tasks: 2 models, 5 sites, 9 subjects and 10 draws. Each task computes the three contrasts.

```bash
source scripts/sweeps/slurm/environment.sh
"$SWEEP_PYTHON" -m scripts.sweeps.simulated_sources
"$SWEEP_PYTHON" -m scripts.sweeps.simulated_sources_calibration --processes 96
sbatch --job-name=sweeps-batch-18 --time=01:30:00 scripts/sweeps/slurm/sweep_jobs.sbatch simulated-sources
python -m scripts.sweeps.merge_results --results-directory <results> --output-directory results/sweeps
python -m scripts.sweeps.simulated_sources_figure
```

The preparation and the calibration run in a job, not on the login node.

## Deviations from the notebooks

- The notebooks run 80/20 splits and folds of one subject in memory. The sweeps compute the covariances of the 9 subjects once (`prepare_covariances`, same loading and estimator as notebook 06) and read them from one file. The sanity checks show identical results.
- Every SPDNet trains on the CPU with 2 threads. Notebooks 06 and 07 also ran on the CPU with the same PyTorch version, and the seed 42 results are identical.
- Notebook 07 also tests a 3x budget and an iterative variant. The sweep runs only the 1x budget.
- The leave-one-subject-out job uses the cross-subject network of notebook 06 (seed 42, 0 and 1), not the `channels=[4, 4]` setting of the reference repository.
- The rotation of section 10 uses the default of `pyriemann.transfer.TLRotate`: the Euclidean distance between class means. The documentation of pyRiemann does not say which distance Rodrigues et al. use, so a deviation from the paper is possible. Section 15 runs `metric="riemann"`: the rotations have the same loss and the accuracies are not different.
- The SPDNet rank-one search of section 7 refines the bracket of the flip with batches of 16 points instead of a bisection, so that each batch is one forward pass of the network. The rule is the same (upper end of a bracket of at most the tolerance), and the unit tests compare it with the ray search of notebook 07.
