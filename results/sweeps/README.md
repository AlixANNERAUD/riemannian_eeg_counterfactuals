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

Seeds and splits (`scripts/sweeps/tasks.py`):

| Job | Grid | Tasks |
|---|---|---|
| `mdm-directions` | 9 subjects x 80/20 splits `random_state` 0-9 | 90 |
| `spdnet-cross-validation` | 9 subjects x 3 folds (`random_state=42`) x network seeds 42, 0, 1, 2, 3 | 135 |
| `spdnet-directions` | 9 subjects x 80/20 splits 0-4 x network seeds 42, 0, 1 | 135 |
| `leave-one-subject-out` | 9 left-out subjects x network seeds 42, 0, 1 | 27 |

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

The order of the two axes is not a near tie. The median `|cos|` of the strongest axis stays between 0.06 and 0.07 for relative gaps between the two eigenvalue magnitudes of 0-0.05, 0.05-0.1, 0.1-0.2 and 0.2-0.5. A systematic cause, for example the sign of the eigenvalue, is plausible, but the tables do not keep the signed eigenvalues, so it is not tested. Notebook 07 found that the two strongest axes have opposite signs; the sweep does not check it.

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

## Deviations from the notebooks

- The notebooks run 80/20 splits and folds of one subject in memory. The sweeps compute the covariances of the 9 subjects once (`prepare_covariances`, same loading and estimator as notebook 06) and read them from one file. The sanity checks show identical results.
- Every SPDNet trains on the CPU with 2 threads. Notebooks 06 and 07 also ran on the CPU with the same PyTorch version, and the seed 42 results are identical.
- Notebook 07 also tests a 3x budget and an iterative variant. The sweep runs only the 1x budget.
- The leave-one-subject-out job uses the cross-subject network of notebook 06 (seed 42, 0 and 1), not the `channels=[4, 4]` setting of the reference repository.
