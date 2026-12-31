# v8 schedule report, partition p2

## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| sched_P1b_e8_T8 | 3 | 0.8363 | 0.8450 | 0.1709 |
| sched_P1b_e8_T32 | 3 | 0.8339 | 0.8417 | 0.1697 |
| sched_P1b_e16_T16 | 3 | 0.8379 | 0.8465 | 0.1731 |
| sched_P1b_e16_T32 | 3 | 0.8364 | 0.8452 | 0.1748 |
| sched_P1b_e32_T32 | 3 | 0.8362 | 0.8426 | 0.1803 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| sched_P1b_e8_T8 - sched_P1b_e8_T32 | +0.0024 | 4/5 | 1/1 | +0.0095/+0.0053/+0.0152 | 3/3 | -0.0016 | +0.0067 | 4000 |
| sched_P1b_e16_T16 - sched_P1b_e16_T32 | +0.0014 | 3/5 | 1/1 | +0.0032/+0.0057/+0.0105 | 3/3 | -0.0019 | +0.0049 | 4000 |
| sched_P1b_e16_T16 - sched_P1b_e8_T8 | +0.0016 | 4/5 | 1/1 | -0.0012/+0.0041/-0.0017 | 1/3 | -0.0027 | +0.0062 | 4000 |
| sched_P1b_e16_T32 - sched_P1b_e8_T32 | +0.0026 | 4/5 | 1/1 | +0.0051/+0.0037/+0.0030 | 3/3 | -0.0029 | +0.0081 | 4000 |
| sched_P1b_e32_T32 - sched_P1b_e16_T16 | -0.0017 | 3/5 | 0/1 | -0.0018/-0.0030/-0.0081 | 0/3 | -0.0056 | +0.0023 | 4000 |
| sched_P1b_e32_T32 - sched_P1b_e16_T32 | -0.0003 | 2/5 | 0/1 | +0.0014/+0.0027/+0.0025 | 3/3 | -0.0046 | +0.0041 | 4000 |


## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| sched_P1d_e8_T8 | 3 | 0.8367 | 0.8414 | 0.1683 |
| sched_P1d_e8_T32 | 3 | 0.8342 | 0.8417 | 0.1677 |
| sched_P1d_e16_T16 | 3 | 0.8384 | 0.8441 | 0.1714 |
| sched_P1d_e16_T32 | 3 | 0.8387 | 0.8463 | 0.1697 |
| sched_P1d_e32_T32 | 3 | 0.8374 | 0.8410 | 0.1759 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| sched_P1d_e8_T8 - sched_P1d_e8_T32 | +0.0025 | 4/5 | 1/1 | +0.0089/+0.0091/+0.0112 | 3/3 | -0.0019 | +0.0067 | 4000 |
| sched_P1d_e16_T16 - sched_P1d_e16_T32 | -0.0003 | 2/5 | 0/1 | +0.0023/+0.0061/+0.0013 | 3/3 | -0.0043 | +0.0034 | 4000 |
| sched_P1d_e16_T16 - sched_P1d_e8_T8 | +0.0017 | 4/5 | 1/1 | +0.0008/+0.0029/-0.0029 | 2/3 | -0.0023 | +0.0058 | 4000 |
| sched_P1d_e16_T32 - sched_P1d_e8_T32 | +0.0045 | 3/5 | 1/1 | +0.0075/+0.0060/+0.0069 | 3/3 | -0.0005 | +0.0099 | 4000 |
| sched_P1d_e32_T32 - sched_P1d_e16_T16 | -0.0010 | 2/5 | 0/1 | -0.0052/-0.0010/-0.0022 | 0/3 | -0.0053 | +0.0035 | 4000 |
| sched_P1d_e32_T32 - sched_P1d_e16_T32 | -0.0013 | 2/5 | 0/1 | -0.0030/+0.0050/-0.0009 | 1/3 | -0.0062 | +0.0037 | 4000 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| sched_P1b_e8_T8 | 3 | 0.7671 | 0.2553 | 0.0841 |
| sched_P1b_e8_T32 | 3 | 0.7653 | 0.2610 | 0.0826 |
| sched_P1b_e16_T16 | 3 | 0.7628 | 0.2696 | 0.0808 |
| sched_P1b_e16_T32 | 3 | 0.7632 | 0.2746 | 0.0792 |
| sched_P1b_e32_T32 | 3 | 0.7455 | 0.2589 | 0.0755 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| sched_P1b_e8_T8 - sched_P1b_e8_T32 | +0.0018 | 2/3 | 7/12 | +0.0089/+0.0054/+0.0064 | 3/3 | -0.0037 | +0.0077 | 3168 |
| sched_P1b_e16_T16 - sched_P1b_e16_T32 | -0.0004 | 2/3 | 6/12 | +0.0012/-0.0017/+0.0053 | 2/3 | -0.0099 | +0.0033 | 3168 |
| sched_P1b_e16_T16 - sched_P1b_e8_T8 | -0.0043 | 1/3 | 3/12 | -0.0037/-0.0085/-0.0064 | 0/3 | -0.0099 | +0.0036 | 3168 |
| sched_P1b_e16_T32 - sched_P1b_e8_T32 | -0.0022 | 1/3 | 6/12 | +0.0040/-0.0015/-0.0054 | 1/3 | -0.0102 | +0.0167 | 3168 |
| sched_P1b_e32_T32 - sched_P1b_e16_T16 | -0.0173 | 0/3 | 1/12 | -0.0271/-0.0175/-0.0170 | 0/3 | -0.0212 | -0.0073 | 3168 |
| sched_P1b_e32_T32 - sched_P1b_e16_T32 | -0.0177 | 0/3 | 0/12 | -0.0259/-0.0191/-0.0117 | 0/3 | -0.0227 | -0.0115 | 3168 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| sched_TRatoms_e8_T8 | 3 | 0.7707 | 0.2640 | 0.0788 |
| sched_TRatoms_e8_T32 | 3 | 0.7696 | 0.2638 | 0.0794 |
| sched_TRatoms_e16_T16 | 3 | 0.7624 | 0.2580 | 0.0779 |
| sched_TRatoms_e16_T32 | 3 | 0.7614 | 0.2611 | 0.0765 |
| sched_TRatoms_e32_T32 | 3 | 0.7490 | 0.2612 | 0.0734 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| sched_TRatoms_e8_T8 - sched_TRatoms_e8_T32 | +0.0011 | 2/3 | 7/12 | +0.0113/+0.0072/-0.0000 | 2/3 | -0.0046 | +0.0081 | 3168 |
| sched_TRatoms_e16_T16 - sched_TRatoms_e16_T32 | +0.0010 | 2/3 | 8/12 | +0.0002/+0.0037/+0.0105 | 3/3 | -0.0072 | +0.0045 | 3168 |
| sched_TRatoms_e16_T16 - sched_TRatoms_e8_T8 | -0.0083 | 0/3 | 1/12 | -0.0124/-0.0126/-0.0084 | 0/3 | -0.0124 | +0.0020 | 3168 |
| sched_TRatoms_e16_T32 - sched_TRatoms_e8_T32 | -0.0081 | 1/3 | 3/12 | -0.0013/-0.0091/-0.0190 | 0/3 | -0.0137 | +0.0122 | 3168 |
| sched_TRatoms_e32_T32 - sched_TRatoms_e16_T16 | -0.0134 | 0/3 | 0/12 | -0.0139/-0.0179/-0.0149 | 0/3 | -0.0170 | +0.0030 | 3168 |
| sched_TRatoms_e32_T32 - sched_TRatoms_e16_T32 | -0.0125 | 0/3 | 0/12 | -0.0137/-0.0142/-0.0044 | 0/3 | -0.0173 | -0.0011 | 3168 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| sched_TRcnn_e8_T8 | 3 | 0.7698 | 0.2629 | 0.0778 |
| sched_TRcnn_e8_T32 | 3 | 0.7698 | 0.2655 | 0.0793 |
| sched_TRcnn_e16_T16 | 3 | 0.7629 | 0.2699 | 0.0762 |
| sched_TRcnn_e16_T32 | 3 | 0.7623 | 0.2705 | 0.0770 |
| sched_TRcnn_e32_T32 | 3 | 0.7490 | 0.2649 | 0.0726 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| sched_TRcnn_e8_T8 - sched_TRcnn_e8_T32 | +0.0001 | 2/3 | 7/12 | +0.0082/+0.0011/+0.0041 | 3/3 | -0.0031 | +0.0044 | 3168 |
| sched_TRcnn_e16_T16 - sched_TRcnn_e16_T32 | +0.0006 | 2/3 | 7/12 | +0.0029/-0.0011/+0.0065 | 2/3 | -0.0086 | +0.0026 | 3168 |
| sched_TRcnn_e16_T16 - sched_TRcnn_e8_T8 | -0.0069 | 0/3 | 2/12 | -0.0101/-0.0074/-0.0084 | 0/3 | -0.0116 | +0.0036 | 3168 |
| sched_TRcnn_e16_T32 - sched_TRcnn_e8_T32 | -0.0075 | 0/3 | 3/12 | -0.0048/-0.0052/-0.0108 | 0/3 | -0.0128 | +0.0093 | 3168 |
| sched_TRcnn_e32_T32 - sched_TRcnn_e16_T16 | -0.0139 | 0/3 | 1/12 | -0.0153/-0.0164/-0.0194 | 0/3 | -0.0177 | -0.0028 | 3168 |
| sched_TRcnn_e32_T32 - sched_TRcnn_e16_T32 | -0.0133 | 0/3 | 0/12 | -0.0125/-0.0176/-0.0128 | 0/3 | -0.0191 | -0.0066 | 3168 |

