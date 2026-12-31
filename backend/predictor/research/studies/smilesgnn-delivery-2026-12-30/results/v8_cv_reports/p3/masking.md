# v8 masking report, partition p3

## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_P1b | 3 | 0.8291 | 0.8302 | 0.1754 |
| ft_graph_P1b | 3 | 0.8343 | 0.8354 | 0.1761 |
| ft_sequence_P1b | 3 | 0.8253 | 0.8260 | 0.1769 |
| ft_independent_P1b | 3 | 0.8384 | 0.8429 | 0.1753 |
| ft_joint_P1b | 3 | 0.8382 | 0.8394 | 0.1731 |
| ft_joint_half_P1b | 3 | 0.8389 | 0.8414 | 0.1731 |
| ft_joint_comp_P1b | 3 | 0.8350 | 0.8342 | 0.1741 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_P1b - ft_random_P1b | +0.0052 | 4/5 | 1/1 | +0.0128/+0.0111/+0.0096 | 3/3 | -0.0031 | +0.0136 | 4000 |
| ft_graph_P1b - ft_joint_P1b | -0.0039 | 1/5 | 0/1 | +0.0006/-0.0077/-0.0047 | 1/3 | -0.0099 | +0.0023 | 4000 |
| ft_sequence_P1b - ft_random_P1b | -0.0038 | 2/5 | 0/1 | -0.0017/+0.0047/-0.0091 | 1/3 | -0.0096 | +0.0018 | 4000 |
| ft_sequence_P1b - ft_joint_P1b | -0.0129 | 1/5 | 0/1 | -0.0139/-0.0141/-0.0234 | 0/3 | -0.0209 | -0.0050 | 4000 |
| ft_independent_P1b - ft_random_P1b | +0.0093 | 4/5 | 1/1 | +0.0107/+0.0118/+0.0180 | 3/3 | +0.0013 | +0.0177 | 4000 |
| ft_independent_P1b - ft_joint_P1b | +0.0003 | 3/5 | 1/1 | -0.0014/-0.0070/+0.0037 | 1/3 | -0.0056 | +0.0064 | 4000 |
| ft_joint_P1b - ft_random_P1b | +0.0091 | 4/5 | 1/1 | +0.0121/+0.0188/+0.0142 | 3/3 | +0.0017 | +0.0164 | 4000 |
| ft_joint_half_P1b - ft_random_P1b | +0.0098 | 4/5 | 1/1 | +0.0204/+0.0163/+0.0136 | 3/3 | +0.0021 | +0.0179 | 4000 |
| ft_joint_half_P1b - ft_joint_P1b | +0.0007 | 3/5 | 1/1 | +0.0083/-0.0024/-0.0006 | 1/3 | -0.0053 | +0.0068 | 4000 |
| ft_joint_comp_P1b - ft_random_P1b | +0.0059 | 4/5 | 1/1 | +0.0130/+0.0104/+0.0129 | 3/3 | -0.0018 | +0.0140 | 4000 |
| ft_joint_comp_P1b - ft_joint_P1b | -0.0032 | 2/5 | 0/1 | +0.0008/-0.0083/-0.0013 | 1/3 | -0.0100 | +0.0040 | 4000 |


## herg: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_P1d | 3 | 0.8214 | 0.8267 | 0.1822 |
| ft_graph_P1d | 3 | 0.8381 | 0.8400 | 0.1751 |
| ft_sequence_P1d | 3 | 0.8184 | 0.8212 | 0.1808 |
| ft_independent_P1d | 3 | 0.8387 | 0.8406 | 0.1754 |
| ft_joint_P1d | 3 | 0.8354 | 0.8375 | 0.1751 |
| ft_joint_half_P1d | 3 | 0.8398 | 0.8409 | 0.1706 |
| ft_joint_comp_P1d | 3 | 0.8313 | 0.8315 | 0.1756 |


## herg: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_P1d - ft_random_P1d | +0.0167 | 5/5 | 1/1 | +0.0166/+0.0166/+0.0192 | 3/3 | +0.0088 | +0.0251 | 4000 |
| ft_graph_P1d - ft_joint_P1d | +0.0027 | 4/5 | 1/1 | +0.0021/-0.0014/+0.0043 | 2/3 | -0.0039 | +0.0093 | 4000 |
| ft_sequence_P1d - ft_random_P1d | -0.0030 | 1/5 | 0/1 | -0.0163/-0.0021/+0.0019 | 1/3 | -0.0099 | +0.0038 | 4000 |
| ft_sequence_P1d - ft_joint_P1d | -0.0170 | 0/5 | 0/1 | -0.0308/-0.0202/-0.0130 | 0/3 | -0.0252 | -0.0092 | 4000 |
| ft_independent_P1d - ft_random_P1d | +0.0173 | 5/5 | 1/1 | +0.0185/+0.0179/+0.0200 | 3/3 | +0.0088 | +0.0262 | 4000 |
| ft_independent_P1d - ft_joint_P1d | +0.0033 | 4/5 | 1/1 | +0.0040/-0.0002/+0.0051 | 2/3 | -0.0036 | +0.0104 | 4000 |
| ft_joint_P1d - ft_random_P1d | +0.0140 | 5/5 | 1/1 | +0.0145/+0.0180/+0.0149 | 3/3 | +0.0062 | +0.0217 | 4000 |
| ft_joint_half_P1d - ft_random_P1d | +0.0184 | 5/5 | 1/1 | +0.0218/+0.0191/+0.0196 | 3/3 | +0.0107 | +0.0266 | 4000 |
| ft_joint_half_P1d - ft_joint_P1d | +0.0044 | 4/5 | 1/1 | +0.0073/+0.0010/+0.0047 | 3/3 | -0.0022 | +0.0114 | 4000 |
| ft_joint_comp_P1d - ft_random_P1d | +0.0099 | 4/5 | 1/1 | +0.0059/+0.0089/+0.0177 | 3/3 | +0.0026 | +0.0175 | 4000 |
| ft_joint_comp_P1d - ft_joint_P1d | -0.0041 | 1/5 | 0/1 | -0.0087/-0.0092/+0.0029 | 1/3 | -0.0113 | +0.0029 | 4000 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_TRatoms | 3 | 0.7586 | 0.2582 | 0.0841 |
| ft_graph_TRatoms | 3 | 0.7664 | 0.2841 | 0.0790 |
| ft_sequence_TRatoms | 3 | 0.7516 | 0.2535 | 0.0873 |
| ft_independent_TRatoms | 3 | 0.7766 | 0.2850 | 0.0780 |
| ft_joint_TRatoms | 3 | 0.7716 | 0.2869 | 0.0791 |
| ft_joint_half_TRatoms | 3 | 0.7869 | 0.2876 | 0.0755 |
| ft_joint_comp_TRatoms | 3 | 0.7856 | 0.2969 | 0.0797 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_TRatoms - ft_random_TRatoms | +0.0078 | 2/3 | 7/12 | +0.0119/+0.0145/-0.0021 | 2/3 | -0.0086 | +0.0261 | 3827 |
| ft_graph_TRatoms - ft_joint_TRatoms | -0.0052 | 1/3 | 3/12 | -0.0083/-0.0128/-0.0005 | 0/3 | -0.0100 | +0.0141 | 3827 |
| ft_sequence_TRatoms - ft_random_TRatoms | -0.0071 | 1/3 | 3/12 | +0.0004/-0.0054/-0.0055 | 1/3 | -0.0261 | -0.0006 | 3827 |
| ft_sequence_TRatoms - ft_joint_TRatoms | -0.0200 | 0/3 | 2/12 | -0.0198/-0.0326/-0.0038 | 0/3 | -0.0367 | +0.0026 | 3827 |
| ft_independent_TRatoms - ft_random_TRatoms | +0.0179 | 2/3 | 11/12 | +0.0246/+0.0301/+0.0091 | 3/3 | -0.0009 | +0.0345 | 3827 |
| ft_independent_TRatoms - ft_joint_TRatoms | +0.0050 | 2/3 | 8/12 | +0.0044/+0.0029/+0.0107 | 3/3 | -0.0044 | +0.0201 | 3827 |
| ft_joint_TRatoms - ft_random_TRatoms | +0.0129 | 2/3 | 10/12 | +0.0202/+0.0272/-0.0016 | 2/3 | -0.0122 | +0.0270 | 3827 |
| ft_joint_half_TRatoms - ft_random_TRatoms | +0.0283 | 3/3 | 12/12 | +0.0293/+0.0377/+0.0142 | 3/3 | +0.0036 | +0.0370 | 3827 |
| ft_joint_half_TRatoms - ft_joint_TRatoms | +0.0153 | 3/3 | 12/12 | +0.0091/+0.0105/+0.0159 | 3/3 | -0.0025 | +0.0290 | 3827 |
| ft_joint_comp_TRatoms - ft_random_TRatoms | +0.0269 | 3/3 | 11/12 | +0.0358/+0.0353/+0.0150 | 3/3 | +0.0116 | +0.0438 | 3827 |
| ft_joint_comp_TRatoms - ft_joint_TRatoms | +0.0140 | 3/3 | 10/12 | +0.0156/+0.0081/+0.0167 | 3/3 | +0.0082 | +0.0322 | 3827 |


## tox21: arms
| spec | seeds | auroc | ap | brier |
|---|---|---|---|---|
| ft_random_TRcnn | 3 | 0.7633 | 0.2600 | 0.0958 |
| ft_graph_TRcnn | 3 | 0.7678 | 0.2861 | 0.0816 |
| ft_sequence_TRcnn | 3 | 0.7740 | 0.2661 | 0.0814 |
| ft_independent_TRcnn | 3 | 0.7727 | 0.2896 | 0.0748 |
| ft_joint_TRcnn | 3 | 0.7675 | 0.2827 | 0.0804 |
| ft_joint_half_TRcnn | 3 | 0.7809 | 0.2920 | 0.0750 |
| ft_joint_comp_TRcnn | 3 | 0.7862 | 0.2954 | 0.0738 |


## tox21: paired contrasts (mean AUROC difference, scaffold bootstrap)
| contrast | delta_auroc | fold_wins | task_wins | seed_deltas | seeds_pos | ci_low | ci_high | valid_draws |
|---|---|---|---|---|---|---|---|---|
| ft_graph_TRcnn - ft_random_TRcnn | +0.0046 | 2/3 | 8/12 | +0.0123/+0.0221/-0.0087 | 2/3 | -0.0109 | +0.0189 | 3827 |
| ft_graph_TRcnn - ft_joint_TRcnn | +0.0003 | 2/3 | 5/12 | -0.0011/-0.0005/-0.0022 | 0/3 | -0.0048 | +0.0212 | 3827 |
| ft_sequence_TRcnn - ft_random_TRcnn | +0.0107 | 2/3 | 9/12 | +0.0144/+0.0249/-0.0030 | 2/3 | -0.0112 | +0.0148 | 3827 |
| ft_sequence_TRcnn - ft_joint_TRcnn | +0.0064 | 3/3 | 6/12 | +0.0009/+0.0022/+0.0034 | 3/3 | -0.0119 | +0.0175 | 3827 |
| ft_independent_TRcnn - ft_random_TRcnn | +0.0094 | 2/3 | 7/12 | +0.0158/+0.0309/-0.0029 | 2/3 | -0.0132 | +0.0246 | 3827 |
| ft_independent_TRcnn - ft_joint_TRcnn | +0.0052 | 1/3 | 8/12 | +0.0023/+0.0083/+0.0035 | 3/3 | -0.0025 | +0.0187 | 3827 |
| ft_joint_TRcnn - ft_random_TRcnn | +0.0043 | 2/3 | 7/12 | +0.0135/+0.0226/-0.0064 | 2/3 | -0.0215 | +0.0156 | 3827 |
| ft_joint_half_TRcnn - ft_random_TRcnn | +0.0177 | 3/3 | 11/12 | +0.0286/+0.0414/+0.0026 | 3/3 | -0.0039 | +0.0265 | 3827 |
| ft_joint_half_TRcnn - ft_joint_TRcnn | +0.0134 | 3/3 | 11/12 | +0.0151/+0.0188/+0.0090 | 3/3 | -0.0018 | +0.0279 | 3827 |
| ft_joint_comp_TRcnn - ft_random_TRcnn | +0.0229 | 3/3 | 12/12 | +0.0379/+0.0359/+0.0090 | 3/3 | +0.0001 | +0.0337 | 3827 |
| ft_joint_comp_TRcnn - ft_joint_TRcnn | +0.0187 | 3/3 | 11/12 | +0.0244/+0.0133/+0.0154 | 3/3 | +0.0087 | +0.0304 | 3827 |


## final pretraining losses (a single-branch region near zero beside a flat shared region suggests copying)
| mode | environment | epoch | distance | consistency | env_graph_only | env_seq_only | env_both |
|---|---|---|---|---|---|---|---|
| graph_s0 | 0.0610 | 20 | nan | nan | nan | nan | nan |
| independent_s0 | 0.0862 | 20 | 0.4541 | 0.0384 | nan | nan | nan |
| joint_comp_s0 | 0.0003 | 20 | 0.4259 | 0.0377 | 0.0004 | 0.0002 | nan |
| joint_comp_s1 | 0.0003 | 20 | 0.4367 | 0.0513 | 0.0003 | 0.0002 | nan |
| joint_half_s0 | 0.0205 | 20 | 0.4334 | 0.0396 | 0.0007 | 0.0014 | 0.0601 |
| joint_half_s1 | 0.0204 | 20 | 0.4377 | 0.0414 | 0.0006 | 0.0014 | 0.0598 |
| joint_s1 | 0.0558 | 20 | 0.4259 | 0.0315 | nan | nan | nan |
| sequence_s0 | 0.1013 | 20 | 0.4730 | 0.0565 | nan | nan | nan |

