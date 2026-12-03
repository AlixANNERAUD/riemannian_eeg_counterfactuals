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

Provenance: each result row of batch 2 has the columns `job` and `commit`. The code on the cluster is a copy without the git history, so the commit comes from the file `sweep-commit` at the repository root (see `code_commit` in `scripts/sweeps/common.py`). `merge_results` writes `manifest.json`: for each job, the tasks with a result, the number of rows, the commits found in the rows (`not recorded` for batch 1) and the merged tables. Large trial tables of batch 2 are gzip files (`*.csv.gz`); pandas reads them directly.

Reproducibility: the re-merge of batch 1 gives the same files. The batch 2 jobs train the networks of batch 1 again with the same seeds and threads, and they give the same results: the `raw_all` rows of section 5 are equal to job 4, and the first-axis distance of section 6 is equal to job 3 on all 6032 trials (the `|cos|` on the 4894 trials where job 3 defines it).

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

## Deviations from the notebooks

- The notebooks run 80/20 splits and folds of one subject in memory. The sweeps compute the covariances of the 9 subjects once (`prepare_covariances`, same loading and estimator as notebook 06) and read them from one file. The sanity checks show identical results.
- Every SPDNet trains on the CPU with 2 threads. Notebooks 06 and 07 also ran on the CPU with the same PyTorch version, and the seed 42 results are identical.
- Notebook 07 also tests a 3x budget and an iterative variant. The sweep runs only the 1x budget.
- The leave-one-subject-out job uses the cross-subject network of notebook 06 (seed 42, 0 and 1), not the `channels=[4, 4]` setting of the reference repository.
- The SPDNet rank-one search of section 7 refines the bracket of the flip with batches of 16 points instead of a bisection, so that each batch is one forward pass of the network. The rule is the same (upper end of a bracket of at most the tolerance), and the unit tests compare it with the ray search of notebook 07.
