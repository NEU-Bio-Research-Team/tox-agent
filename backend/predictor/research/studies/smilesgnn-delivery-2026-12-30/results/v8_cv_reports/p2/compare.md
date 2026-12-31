# v8 compare report, partition p2

## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_joint_TRcnn | 3 | 0.7676 | 0.2621 | 0.0794 |
| icmhead_Om | 3 | 0.7689 | 0.2680 | 0.0814 |
| icmhead_Pm | 3 | 0.7702 | 0.2663 | 0.0795 |
| prior_Om_r0 | 3 | 0.7685 | 0.2644 | 0.0802 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| icmhead_Om - icmhead_Pm | -0.0013 | 2/3 | 6/12 | -0.0007/-0.0017/+0.0005 | 1/3 | -0.0043 | +0.0019 | 3168 |
| icmhead_Om - ft_joint_TRcnn | +0.0013 | 2/3 | 7/12 | -0.0016/-0.0021/+0.0078 | 1/3 | -0.0088 | +0.0040 | 3168 |
| icmhead_Pm - ft_joint_TRcnn | +0.0026 | 1/3 | 7/12 | -0.0009/-0.0005/+0.0073 | 1/3 | -0.0070 | +0.0049 | 3168 |
| icmhead_Om - prior_Om_r0 | +0.0004 | 2/3 | 7/12 | +0.0018/-0.0035/+0.0066 | 2/3 | -0.0097 | +0.0050 | 3168 |

