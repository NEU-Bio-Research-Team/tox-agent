# v8 masking report, partition p2

## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_P1b | 3 | 0.8281 | 0.8312 | 0.1776 |
| ft_graph_P1b | 3 | 0.8343 | 0.8386 | 0.1763 |
| ft_sequence_P1b | 3 | 0.8212 | 0.8238 | 0.1820 |
| ft_independent_P1b | 3 | 0.8346 | 0.8406 | 0.1747 |
| ft_joint_P1b | 3 | 0.8383 | 0.8449 | 0.1734 |
| ft_joint_half_P1b | 3 | 0.8410 | 0.8481 | 0.1714 |
| ft_joint_comp_P1b | 3 | 0.8356 | 0.8394 | 0.1731 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_P1b - ft_random_P1b | +0.0062 | 4/5 | 1/1 | +0.0003/+0.0192/+0.0164 | 3/3 | -0.0028 | +0.0151 | 4000 |
| ft_graph_P1b - ft_joint_P1b | -0.0040 | 1/5 | 0/1 | -0.0081/-0.0018/-0.0018 | 0/3 | -0.0103 | +0.0020 | 4000 |
| ft_sequence_P1b - ft_random_P1b | -0.0069 | 0/5 | 0/1 | -0.0157/-0.0076/-0.0006 | 0/3 | -0.0136 | -0.0002 | 4000 |
| ft_sequence_P1b - ft_joint_P1b | -0.0171 | 0/5 | 0/1 | -0.0240/-0.0286/-0.0188 | 0/3 | -0.0257 | -0.0088 | 4000 |
| ft_independent_P1b - ft_random_P1b | +0.0065 | 4/5 | 1/1 | +0.0053/+0.0159/+0.0140 | 3/3 | -0.0019 | +0.0153 | 4000 |
| ft_independent_P1b - ft_joint_P1b | -0.0037 | 2/5 | 0/1 | -0.0031/-0.0052/-0.0042 | 0/3 | -0.0099 | +0.0025 | 4000 |
| ft_joint_P1b - ft_random_P1b | +0.0102 | 5/5 | 1/1 | +0.0084/+0.0211/+0.0182 | 3/3 | +0.0024 | +0.0183 | 4000 |
| ft_joint_half_P1b - ft_random_P1b | +0.0129 | 5/5 | 1/1 | +0.0062/+0.0311/+0.0207 | 3/3 | +0.0044 | +0.0215 | 4000 |
| ft_joint_half_P1b - ft_joint_P1b | +0.0027 | 4/5 | 1/1 | -0.0021/+0.0100/+0.0025 | 2/3 | -0.0039 | +0.0092 | 4000 |
| ft_joint_comp_P1b - ft_random_P1b | +0.0075 | 4/5 | 1/1 | +0.0050/+0.0191/+0.0183 | 3/3 | -0.0002 | +0.0152 | 4000 |
| ft_joint_comp_P1b - ft_joint_P1b | -0.0027 | 1/5 | 0/1 | -0.0034/-0.0020/+0.0000 | 1/3 | -0.0102 | +0.0047 | 4000 |


## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_P1d | 3 | 0.8272 | 0.8347 | 0.1776 |
| ft_graph_P1d | 3 | 0.8338 | 0.8382 | 0.1765 |
| ft_sequence_P1d | 3 | 0.8223 | 0.8293 | 0.1766 |
| ft_independent_P1d | 3 | 0.8337 | 0.8423 | 0.1752 |
| ft_joint_P1d | 3 | 0.8373 | 0.8438 | 0.1709 |
| ft_joint_half_P1d | 3 | 0.8401 | 0.8460 | 0.1688 |
| ft_joint_comp_P1d | 3 | 0.8319 | 0.8336 | 0.1754 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_P1d - ft_random_P1d | +0.0066 | 4/5 | 1/1 | +0.0120/+0.0056/+0.0109 | 3/3 | -0.0005 | +0.0140 | 4000 |
| ft_graph_P1d - ft_joint_P1d | -0.0035 | 2/5 | 0/1 | -0.0003/+0.0064/-0.0099 | 1/3 | -0.0099 | +0.0030 | 4000 |
| ft_sequence_P1d - ft_random_P1d | -0.0049 | 1/5 | 0/1 | -0.0023/-0.0166/-0.0042 | 0/3 | -0.0124 | +0.0027 | 4000 |
| ft_sequence_P1d - ft_joint_P1d | -0.0150 | 0/5 | 0/1 | -0.0146/-0.0157/-0.0250 | 0/3 | -0.0238 | -0.0061 | 4000 |
| ft_independent_P1d - ft_random_P1d | +0.0065 | 4/5 | 1/1 | +0.0133/+0.0011/+0.0118 | 3/3 | -0.0024 | +0.0155 | 4000 |
| ft_independent_P1d - ft_joint_P1d | -0.0037 | 2/5 | 0/1 | +0.0010/+0.0020/-0.0090 | 2/3 | -0.0105 | +0.0030 | 4000 |
| ft_joint_P1d - ft_random_P1d | +0.0101 | 4/5 | 1/1 | +0.0123/-0.0009/+0.0208 | 2/3 | +0.0027 | +0.0179 | 4000 |
| ft_joint_half_P1d - ft_random_P1d | +0.0129 | 4/5 | 1/1 | +0.0142/+0.0101/+0.0229 | 3/3 | +0.0055 | +0.0200 | 4000 |
| ft_joint_half_P1d - ft_joint_P1d | +0.0027 | 3/5 | 1/1 | +0.0019/+0.0110/+0.0021 | 3/3 | -0.0035 | +0.0089 | 4000 |
| ft_joint_comp_P1d - ft_random_P1d | +0.0047 | 4/5 | 1/1 | +0.0014/+0.0085/+0.0116 | 3/3 | -0.0024 | +0.0119 | 4000 |
| ft_joint_comp_P1d - ft_joint_P1d | -0.0054 | 2/5 | 0/1 | -0.0110/+0.0094/-0.0092 | 1/3 | -0.0123 | +0.0017 | 4000 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_TRatoms | 3 | 0.7661 | 0.2406 | 0.0962 |
| ft_graph_TRatoms | 3 | 0.7654 | 0.2674 | 0.0821 |
| ft_sequence_TRatoms | 3 | 0.7561 | 0.2307 | 0.0871 |
| ft_independent_TRatoms | 3 | 0.7670 | 0.2682 | 0.0788 |
| ft_joint_TRatoms | 3 | 0.7714 | 0.2673 | 0.0793 |
| ft_joint_half_TRatoms | 3 | 0.7754 | 0.2691 | 0.0742 |
| ft_joint_comp_TRatoms | 3 | 0.7785 | 0.2732 | 0.0773 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_TRatoms - ft_random_TRatoms | -0.0007 | 2/3 | 4/12 | +0.0181/-0.0099/-0.0076 | 1/3 | -0.0108 | +0.0333 | 3168 |
| ft_graph_TRatoms - ft_joint_TRatoms | -0.0060 | 2/3 | 3/12 | +0.0018/-0.0129/-0.0189 | 1/3 | -0.0115 | +0.0222 | 3168 |
| ft_sequence_TRatoms - ft_random_TRatoms | -0.0101 | 0/3 | 2/12 | -0.0110/-0.0241/-0.0017 | 0/3 | -0.0209 | -0.0056 | 3168 |
| ft_sequence_TRatoms - ft_joint_TRatoms | -0.0154 | 0/3 | 1/12 | -0.0273/-0.0270/-0.0130 | 0/3 | -0.0322 | -0.0009 | 3168 |
| ft_independent_TRatoms - ft_random_TRatoms | +0.0009 | 2/3 | 4/12 | +0.0246/-0.0084/-0.0029 | 1/3 | -0.0124 | +0.0321 | 3168 |
| ft_independent_TRatoms - ft_joint_TRatoms | -0.0044 | 1/3 | 4/12 | +0.0083/-0.0114/-0.0143 | 1/3 | -0.0092 | +0.0202 | 3168 |
| ft_joint_TRatoms - ft_random_TRatoms | +0.0053 | 3/3 | 5/12 | +0.0164/+0.0030/+0.0114 | 3/3 | -0.0108 | +0.0173 | 3168 |
| ft_joint_half_TRatoms - ft_random_TRatoms | +0.0093 | 3/3 | 7/12 | +0.0312/+0.0105/+0.0011 | 3/3 | -0.0099 | +0.0277 | 3168 |
| ft_joint_half_TRatoms - ft_joint_TRatoms | +0.0040 | 2/3 | 8/12 | +0.0149/+0.0075/-0.0103 | 2/3 | -0.0077 | +0.0138 | 3168 |
| ft_joint_comp_TRatoms - ft_random_TRatoms | +0.0124 | 3/3 | 10/12 | +0.0346/+0.0127/+0.0075 | 3/3 | -0.0059 | +0.0276 | 3168 |
| ft_joint_comp_TRatoms - ft_joint_TRatoms | +0.0071 | 2/3 | 10/12 | +0.0183/+0.0097/-0.0039 | 2/3 | +0.0000 | +0.0138 | 3168 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_TRcnn | 3 | 0.7495 | 0.2397 | 0.0984 |
| ft_graph_TRcnn | 3 | 0.7707 | 0.2775 | 0.0774 |
| ft_sequence_TRcnn | 3 | 0.7623 | 0.2423 | 0.0883 |
| ft_independent_TRcnn | 3 | 0.7670 | 0.2650 | 0.0768 |
| ft_joint_TRcnn | 3 | 0.7676 | 0.2621 | 0.0794 |
| ft_joint_half_TRcnn | 3 | 0.7770 | 0.2680 | 0.0746 |
| ft_joint_comp_TRcnn | 3 | 0.7774 | 0.2772 | 0.0770 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_TRcnn - ft_random_TRcnn | +0.0211 | 2/3 | 11/12 | +0.0177/+0.0604/-0.0103 | 2/3 | +0.0118 | +0.0461 | 3168 |
| ft_graph_TRcnn - ft_joint_TRcnn | +0.0031 | 2/3 | 8/12 | +0.0035/+0.0053/-0.0060 | 2/3 | -0.0022 | +0.0186 | 3168 |
| ft_sequence_TRcnn - ft_random_TRcnn | +0.0128 | 3/3 | 10/12 | +0.0010/+0.0432/-0.0026 | 2/3 | +0.0034 | +0.0204 | 3168 |
| ft_sequence_TRcnn - ft_joint_TRcnn | -0.0053 | 2/3 | 3/12 | -0.0132/-0.0118/+0.0016 | 1/3 | -0.0157 | +0.0028 | 3168 |
| ft_independent_TRcnn - ft_random_TRcnn | +0.0174 | 2/3 | 10/12 | +0.0183/+0.0395/-0.0007 | 2/3 | +0.0062 | +0.0446 | 3168 |
| ft_independent_TRcnn - ft_joint_TRcnn | -0.0006 | 2/3 | 7/12 | +0.0042/-0.0155/+0.0036 | 2/3 | -0.0063 | +0.0152 | 3168 |
| ft_joint_TRcnn - ft_random_TRcnn | +0.0180 | 3/3 | 9/12 | +0.0142/+0.0550/-0.0043 | 2/3 | +0.0069 | +0.0318 | 3168 |
| ft_joint_half_TRcnn - ft_random_TRcnn | +0.0275 | 3/3 | 12/12 | +0.0216/+0.0687/+0.0021 | 3/3 | +0.0165 | +0.0458 | 3168 |
| ft_joint_half_TRcnn - ft_joint_TRcnn | +0.0094 | 3/3 | 10/12 | +0.0074/+0.0137/+0.0064 | 3/3 | +0.0057 | +0.0167 | 3168 |
| ft_joint_comp_TRcnn - ft_random_TRcnn | +0.0278 | 3/3 | 12/12 | +0.0308/+0.0663/-0.0002 | 2/3 | +0.0151 | +0.0449 | 3168 |
| ft_joint_comp_TRcnn - ft_joint_TRcnn | +0.0098 | 3/3 | 9/12 | +0.0166/+0.0112/+0.0040 | 3/3 | +0.0028 | +0.0157 | 3168 |


## final pretraining losses (a single-branch region near zero beside a flat shared region suggests copying)
| mode | environment | epoch | distance | consistency | env_graph_only | env_seq_only | env_both |
|---|---|---|---|---|---|---|---|
| graph_s0 | 0.0610 | 20 | nan | nan | nan | nan | nan |
| independent_s0 | 0.0862 | 20 | 0.4541 | 0.0384 | nan | nan | nan |
| joint_comp_s0 | 0.0003 | 20 | 0.4259 | 0.0377 | 0.0004 | 0.0002 | nan |
| joint_half_s0 | 0.0205 | 20 | 0.4334 | 0.0396 | 0.0007 | 0.0014 | 0.0601 |
| sequence_s0 | 0.1013 | 20 | 0.4730 | 0.0565 | nan | nan | nan |

