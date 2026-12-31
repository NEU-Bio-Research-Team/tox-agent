# v8 distill report, partition p3

## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| RF | 1 | 0.8365 | 0.8395 | 0.1712 |
| dist_A_hard | 3 | 0.8383 | 0.8416 | 0.1742 |
| dist_A_rf | 3 | 0.8425 | 0.8467 | 0.1660 |
| dist_A_ens | 3 | 0.8446 | 0.8484 | 0.1648 |
| dist_C_hard | 3 | 0.8394 | 0.8437 | 0.1737 |
| dist_C_rf | 3 | 0.8421 | 0.8443 | 0.1646 |
| dist_C_ens | 3 | 0.8472 | 0.8503 | 0.1633 |
| RF+dist_A_hard | 1 | 0.8501 | 0.8559 | 0.1605 |
| RF+dist_C_hard | 1 | 0.8521 | 0.8564 | 0.1601 |
| RF+dist_C_ens | 1 | 0.8533 | 0.8572 | 0.1627 |
| 0.5*RF+0.25*dist_A_hard+0.25*dist_C_hard | 1 | 0.8539 | 0.8589 | 0.1591 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| dist_C_ens - dist_C_hard | +0.0078 | 5/5 | 1/1 | +0.0173/+0.0169/+0.0132 | 3/3 | +0.0028 | +0.0126 | 4000 |
| dist_C_rf - dist_C_hard | +0.0027 | 4/5 | 1/1 | +0.0061/+0.0145/+0.0109 | 3/3 | -0.0036 | +0.0086 | 4000 |
| dist_A_ens - dist_A_hard | +0.0064 | 4/5 | 1/1 | +0.0116/+0.0147/+0.0143 | 3/3 | +0.0012 | +0.0113 | 4000 |
| dist_C_ens - dist_C_hard - dist_A_ens + dist_A_hard | +0.0015 | 3/5 | 1/1 | +0.0057/+0.0023/-0.0011 | 2/3 | -0.0036 | +0.0065 | 4000 |
| dist_C_ens - RF | +0.0107 | 4/5 | 1/1 | +0.0034/+0.0045/+0.0002 | 3/3 | +0.0016 | +0.0196 | 4000 |
| dist_C_ens - dist_A_ens | +0.0026 | 4/5 | 1/1 | +0.0042/+0.0022/-0.0018 | 2/3 | -0.0018 | +0.0071 | 4000 |
| RF+dist_A_hard - dist_C_hard | +0.0107 | 5/5 | 1/1 | +0.0207/+0.0199/+0.0205 | 3/3 | +0.0034 | +0.0180 | 4000 |
| RF+dist_A_hard - dist_C_ens | +0.0029 | 2/5 | 1/1 | +0.0034/+0.0030/+0.0073 | 3/3 | -0.0041 | +0.0098 | 4000 |

herg: share of the teacher-ensemble gain (RF+A over C) kept by the distilled C student: 0.73 (point estimate; unstable when the denominator is small)

## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| RF | 1 | 0.7633 | 0.2823 | 0.0564 |
| dist_A_hard | 3 | 0.7722 | 0.2876 | 0.0785 |
| dist_A_rf | 3 | 0.7777 | 0.2862 | 0.0765 |
| dist_A_ens | 3 | 0.7774 | 0.2841 | 0.0754 |
| dist_C_hard | 3 | 0.7694 | 0.2861 | 0.0788 |
| dist_C_rf | 3 | 0.7753 | 0.2874 | 0.0753 |
| dist_C_ens | 3 | 0.7728 | 0.2805 | 0.0746 |
| RF+dist_A_hard | 1 | 0.7870 | 0.3138 | 0.0593 |
| RF+dist_C_hard | 1 | 0.7870 | 0.3133 | 0.0593 |
| RF+dist_C_ens | 1 | 0.7871 | 0.3079 | 0.0591 |
| 0.5*RF+0.25*dist_A_hard+0.25*dist_C_hard | 1 | 0.7882 | 0.3153 | 0.0592 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| dist_C_ens - dist_C_hard | +0.0034 | 3/3 | 9/12 | +0.0071/+0.0002/+0.0060 | 3/3 | -0.0050 | +0.0121 | 3827 |
| dist_C_rf - dist_C_hard | +0.0059 | 2/3 | 9/12 | +0.0099/+0.0094/+0.0036 | 3/3 | -0.0043 | +0.0166 | 3827 |
| dist_A_ens - dist_A_hard | +0.0052 | 3/3 | 9/12 | +0.0028/+0.0043/+0.0050 | 3/3 | +0.0016 | +0.0137 | 3827 |
| dist_C_ens - dist_C_hard - dist_A_ens + dist_A_hard | -0.0018 | 1/3 | 5/12 | +0.0043/-0.0041/+0.0011 | 2/3 | -0.0119 | +0.0062 | 3827 |
| dist_C_ens - RF | +0.0095 | 2/3 | 8/12 | +0.0005/-0.0079/+0.0027 | 2/3 | -0.0214 | +0.0323 | 3827 |
| dist_C_ens - dist_A_ens | -0.0046 | 0/3 | 3/12 | +0.0054/-0.0122/+0.0013 | 2/3 | -0.0094 | +0.0018 | 3827 |
| RF+dist_A_hard - dist_C_hard | +0.0176 | 3/3 | 11/12 | +0.0192/+0.0279/+0.0190 | 3/3 | +0.0033 | +0.0306 | 3827 |
| RF+dist_A_hard - dist_C_ens | +0.0142 | 3/3 | 11/12 | +0.0120/+0.0277/+0.0129 | 3/3 | +0.0026 | +0.0214 | 3827 |

tox21: share of the teacher-ensemble gain (RF+A over C) kept by the distilled C student: 0.19 (point estimate; unstable when the denominator is small)
