# v8 distill report, partition p2

## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| RF | 1 | 0.8375 | 0.8431 | 0.1711 |
| dist_A_hard | 3 | 0.8375 | 0.8448 | 0.1740 |
| dist_A_rf | 3 | 0.8411 | 0.8502 | 0.1657 |
| dist_A_ens | 3 | 0.8422 | 0.8508 | 0.1646 |
| dist_C_hard | 3 | 0.8384 | 0.8443 | 0.1707 |
| dist_C_rf | 3 | 0.8435 | 0.8499 | 0.1643 |
| dist_C_ens | 3 | 0.8454 | 0.8509 | 0.1636 |
| RF+dist_A_hard | 1 | 0.8509 | 0.8602 | 0.1599 |
| RF+dist_C_hard | 1 | 0.8516 | 0.8583 | 0.1590 |
| RF+dist_C_ens | 1 | 0.8527 | 0.8603 | 0.1629 |
| 0.5*RF+0.25*dist_A_hard+0.25*dist_C_hard | 1 | 0.8540 | 0.8621 | 0.1581 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| dist_C_ens - dist_C_hard | +0.0069 | 4/5 | 1/1 | +0.0098/+0.0224/+0.0133 | 3/3 | +0.0016 | +0.0120 | 4000 |
| dist_C_rf - dist_C_hard | +0.0051 | 3/5 | 1/1 | +0.0084/+0.0242/+0.0076 | 3/3 | -0.0011 | +0.0114 | 4000 |
| dist_A_ens - dist_A_hard | +0.0047 | 4/5 | 1/1 | +0.0144/+0.0107/+0.0090 | 3/3 | -0.0006 | +0.0097 | 4000 |
| dist_C_ens - dist_C_hard - dist_A_ens + dist_A_hard | +0.0023 | 3/5 | 1/1 | -0.0046/+0.0117/+0.0043 | 2/3 | -0.0032 | +0.0078 | 4000 |
| dist_C_ens - RF | +0.0078 | 4/5 | 1/1 | -0.0012/-0.0016/+0.0032 | 1/3 | -0.0003 | +0.0158 | 4000 |
| dist_C_ens - dist_A_ens | +0.0032 | 3/5 | 1/1 | +0.0003/+0.0020/+0.0055 | 3/3 | -0.0007 | +0.0069 | 4000 |
| RF+dist_A_hard - dist_C_hard | +0.0125 | 5/5 | 1/1 | +0.0160/+0.0303/+0.0190 | 3/3 | +0.0062 | +0.0190 | 4000 |
| RF+dist_A_hard - dist_C_ens | +0.0056 | 4/5 | 1/1 | +0.0062/+0.0078/+0.0058 | 3/3 | +0.0001 | +0.0113 | 4000 |

herg: share of the teacher-ensemble gain (RF+A over C) kept by the distilled C student: 0.55 (point estimate; unstable when the denominator is small)

## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| RF | 1 | 0.7455 | 0.2592 | 0.0582 |
| dist_A_hard | 3 | 0.7699 | 0.2641 | 0.0812 |
| dist_A_rf | 3 | 0.7740 | 0.2666 | 0.0803 |
| dist_A_ens | 3 | 0.7751 | 0.2714 | 0.0791 |
| dist_C_hard | 3 | 0.7704 | 0.2675 | 0.0793 |
| dist_C_rf | 3 | 0.7734 | 0.2677 | 0.0774 |
| dist_C_ens | 3 | 0.7742 | 0.2715 | 0.0762 |
| RF+dist_A_hard | 1 | 0.7836 | 0.2914 | 0.0605 |
| RF+dist_C_hard | 1 | 0.7823 | 0.2924 | 0.0600 |
| RF+dist_C_ens | 1 | 0.7845 | 0.2935 | 0.0601 |
| 0.5*RF+0.25*dist_A_hard+0.25*dist_C_hard | 1 | 0.7843 | 0.2947 | 0.0601 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| dist_C_ens - dist_C_hard | +0.0037 | 3/3 | 8/12 | +0.0079/+0.0086/+0.0015 | 3/3 | +0.0006 | +0.0095 | 3168 |
| dist_C_rf - dist_C_hard | +0.0029 | 3/3 | 8/12 | +0.0048/+0.0116/-0.0002 | 2/3 | -0.0008 | +0.0082 | 3168 |
| dist_A_ens - dist_A_hard | +0.0052 | 2/3 | 9/12 | +0.0127/+0.0018/+0.0063 | 3/3 | -0.0027 | +0.0086 | 3168 |
| dist_C_ens - dist_C_hard - dist_A_ens + dist_A_hard | -0.0015 | 1/3 | 4/12 | -0.0048/+0.0069/-0.0049 | 1/3 | -0.0049 | +0.0094 | 3168 |
| dist_C_ens - RF | +0.0287 | 3/3 | 10/12 | +0.0141/+0.0164/+0.0162 | 3/3 | +0.0073 | +0.0416 | 3168 |
| dist_C_ens - dist_A_ens | -0.0009 | 1/3 | 5/12 | -0.0035/+0.0051/-0.0069 | 1/3 | -0.0037 | +0.0073 | 3168 |
| RF+dist_A_hard - dist_C_hard | +0.0132 | 3/3 | 11/12 | +0.0202/+0.0189/+0.0206 | 3/3 | +0.0101 | +0.0194 | 3168 |
| RF+dist_A_hard - dist_C_ens | +0.0095 | 3/3 | 8/12 | +0.0123/+0.0103/+0.0191 | 3/3 | +0.0048 | +0.0159 | 3168 |

tox21: share of the teacher-ensemble gain (RF+A over C) kept by the distilled C student: 0.28 (point estimate; unstable when the denominator is small)
