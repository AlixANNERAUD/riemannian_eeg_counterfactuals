# Sweep results

The notebooks report subject 1 and one split. These tables repeat their protocols on the 9 subjects of BNCI2014_001 (left hand vs right hand, 22 electrodes, 7-35 Hz, 288 trials per subject), with several splits and several network seeds. The code is in `scripts/sweeps/`. Each task reuses the helpers of `utilities/` with the settings of the notebooks.

## How the tables were produced

Cluster: CRIANN "Arctic", partition `ar_fin` (CPU nodes with 192 cores), account `m25206`. The QOS of this partition allows one running job per user, so each sweep is one job that starts one job step per task (`srun --exact`), 32 tasks at a time with 2 cores each (27 tasks for the leave-one-subject-out job). Every SPDNet trains on the CPU, with PyTorch 2.14.1+cpu, `OMP_NUM_THREADS=2` and `torch.set_num_threads(2)`.

Commands, from the repository root on the cluster (`uv sync --extra cpu` first):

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

`sweep.sbatch` runs only the tasks without a result file, so the same command computes the failed tasks again. The raw results (one CSV file per task) were then merged with:

```bash
python -m scripts.sweeps.merge_results --results-directory sweep-results --output-directory results/sweeps
```

Run on 2 December 2026, Slurm jobs 3417281 (covariances), 3417282 (sanity check), 3417286 to 3417289 (the four sweeps). All 387 tasks completed without errors in about 12 minutes of wall-clock time.

Batch 2 (sections 5 to 8) uses `sweep_jobs.sbatch`, which runs the pending tasks of several jobs in one allocation. The QOS of `ar_fin` allows one running job of at most 2 nodes and 384 cores, so the allocation has 192 tasks of 2 cores on 2 nodes:

```bash
sbatch --job-name=sweeps-batch-2 --time=02:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    spdnet-axis-optimisation leave-one-subject-out-recentred mdm-minimum-margin spdnet-rank-two
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-2-resume --time=01:30:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch \
    spdnet-axis-optimisation leave-one-subject-out-recentred mdm-minimum-margin spdnet-rank-two
```

Run on 3 December 2026 with commit `a3b8d55`, Slurm job 3417950. All 747 tasks completed without errors in 6 minutes 22 seconds of wall-clock time. The chained job 3417951 found no pending task.

Batch 3 (sections 9 to 13) uses the same script and allocation (192 tasks of 2 cores on 2 nodes):

```bash
sbatch --job-name=sweeps-batch-3 --time=02:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    procrustes-alignment unbalanced-recentring cross-subject-axes-spdnet cross-subject-axes-mdm \
    mdm-minimum-margin-budget
sbatch --dependency=afterany:<first job> --job-name=sweeps-batch-3-resume --time=01:30:00 \
    scripts/sweeps/slurm/sweep_jobs.sbatch \
    procrustes-alignment unbalanced-recentring cross-subject-axes-spdnet cross-subject-axes-mdm \
    mdm-minimum-margin-budget
```

Run on 3 December 2026 with commit `2b9fce6`, Slurm job 3418074. All 1170 tasks completed without errors in 8 minutes 20 seconds of wall-clock time. The chained job 3418075 found no pending task. Job 13 (`cross-subject-axes-spdnet`) was then computed again with commit `e347295`, which also writes the patterns of the positive and negative axes (Slurm job 3418114, one node, 27 tasks, 2 minutes 41 seconds). The first results of job 13 are kept on the cluster in `sweep-results-superseded-cross-subject-axes-spdnet-2b9fce6`. The merged tables use the second run only.

Control job of the review of batch 3 (section 10), one more job in the same allocation:

```bash
sbatch --job-name=sweeps-batch-3-control --time=03:00:00 scripts/sweeps/slurm/sweep_jobs.sbatch \
    within-subject-recentred
```

Run on 3 December 2026 with commit `eb26163`, Slurm job 3418157. All 27 tasks completed without errors in 36 seconds of wall-clock time. The merge of all jobs gives the same files as before for every earlier table, except `unbalanced_recentring_summary.csv` (the standard deviation of the MDM, section 9), `manifest.json` (the new job) and `mdm_minimum_margin_summary.csv` (kept with its committed digits, see above).

Provenance: each result row of batch 2 has the columns `job` and `commit`. The code on the cluster is a copy without the git history, so the commit comes from the file `sweep-commit` at the repository root (see `code_commit` in `scripts/sweeps/common.py`). `merge_results` writes `manifest.json`: for each job, the tasks with a result, the number of rows, the commits found in the rows (`not recorded` for batch 1) and the merged tables. Large trial tables of batch 2 are gzip files (`*.csv.gz`); pandas reads them directly.

Reproducibility: the re-merge of batch 1 gives the same files. The merge with batch 3 gives the same files for batches 1 and 2, except `mdm_minimum_margin_summary.csv`: its committed version has 17 significant digits instead of the 8 of `merge_results` (same values to 1e-7 relative), and it was kept. The batch 2 jobs train the networks of batch 1 again with the same seeds and threads, and they give the same results: the `raw_all` rows of section 5 are equal to job 4, and the first-axis distance of section 6 is equal to job 3 on all 6032 trials (the `|cos|` on the 4894 trials where job 3 defines it).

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

- Unsupervised recentring removes the bias: the right-hand share of every run is between 0.43 and 0.58. The mean accuracy goes from 64.7 % to 71.0 % for the SPDNet (better on 8 of 9 subjects, worse on subject 2: 53.4 % to 50.0 %) and from 57.4 % to 69.9 % for the MDM (better on all 9 subjects). The standard deviation of the SPDNet mean over the 3 seeds is 0.5 point. This is consistent with a shift between subjects as the main cause of the bias of section 4. Part of the reduction can be mechanical, because the test mean comes from a test set with exactly 50 % of each class. The calibration variant also tests on balanced sets (72 trials per class), but its bias stays at 0.18-0.19: balance alone does not remove the bias. A test set with unbalanced classes would separate the two effects. The MDM gains more than the SPDNet, and the gap between the two models goes from 7.3 to 1.1 points.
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

Metric of the rotation. In pyRiemann 0.12, the class means of each domain are Riemannian means (`metric="riemann"`). The loss of `TLRotate` is the sum over the classes of the squared distance between a target class mean and the rotated source class mean. The distance is set by the option `metric` (`"euclid"` or `"riemann"`), and its default is `"euclid"`: the Frobenius distance, which is not the AIRM distance. The documentation of pyRiemann says that this problem was first defined in Eq. (35) of Rodrigues et al., and it does not say which distance this equation uses. This job uses the default. The option `"riemann"` was not run, so the rotation of this job can differ from the rotation of the paper if the paper uses the AIRM distance.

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
- The gain from 3x to 5x is small (+4.8 points for kappa 0.25, +5.9 points for kappa 0.5), and subjects 2 and 5 never reach kappa 0.25 within a 5x budget. A probable reason (derivation, not measured by the job): along a rank-one ray, only one eigenvalue of M^-1/2 C(r) M^-1/2 tends to infinity (or to 0 for a negative sign), so each AIRM distance to a centre grows like r plus a bounded term, and the margin tends to a finite limit. A kappa above the largest margin of the ray is not reachable with any budget. The subjects that never reach kappa 0.5 (2, 4, 5, 6, 7) are the subjects with the smallest initial margin (association): their median `initial_margin` is -0.046 to -0.079, against -0.225 to -0.541 for subjects 1, 3, 8 and 9. The margin of a trial starts close to 0, and the budget (distance to the opposite centre) is short for these subjects.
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

## Deviations from the notebooks

- The notebooks run 80/20 splits and folds of one subject in memory. The sweeps compute the covariances of the 9 subjects once (`prepare_covariances`, same loading and estimator as notebook 06) and read them from one file. The sanity checks show identical results.
- Every SPDNet trains on the CPU with 2 threads. Notebooks 06 and 07 also ran on the CPU with the same PyTorch version, and the seed 42 results are identical.
- Notebook 07 also tests a 3x budget and an iterative variant. The sweep runs only the 1x budget.
- The leave-one-subject-out job uses the cross-subject network of notebook 06 (seed 42, 0 and 1), not the `channels=[4, 4]` setting of the reference repository.
- The rotation of section 10 uses the default of `pyriemann.transfer.TLRotate`: the Euclidean distance between class means. The documentation of pyRiemann does not say which distance Rodrigues et al. use, so a deviation from the paper is possible. The option `metric="riemann"` was not run.
- The SPDNet rank-one search of section 7 refines the bracket of the flip with batches of 16 points instead of a bisection, so that each batch is one forward pass of the network. The rule is the same (upper end of a bracket of at most the tolerance), and the unit tests compare it with the ray search of notebook 07.
