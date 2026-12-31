# v8 compare report, partition p3

## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_joint_comp_TRcnn | 3 | 0.7862 | 0.2954 | 0.0738 |
| gp2icm_rk | 1 | 0.7191 | 0.2549 | 0.2938 |
| gp2st_rk | 1 | 0.7137 | 0.2514 | 0.2953 |
| mix_comp_gp2icm | 1 | 0.7766 | 0.2936 | 0.2666 |
| mix_comp_gp2st | 1 | 0.7752 | 0.2915 | 0.2663 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|
| gp2icm_rk - gp2st_rk | +0.0054 | 3/3 | 10/12 | -0.0003 | +0.0071 | 3827 |
| mix_comp_gp2icm - mix_comp_gp2st | +0.0014 | 3/3 | 9/12 | -0.0015 | +0.0023 | 3827 |
| mix_comp_gp2icm - ft_joint_comp_TRcnn | -0.0096 | 1/3 | 2/12 | -0.0177 | +0.0043 | 3827 |
| mix_comp_gp2st - ft_joint_comp_TRcnn | -0.0110 | 1/3 | 2/12 | -0.0189 | +0.0042 | 3827 |

