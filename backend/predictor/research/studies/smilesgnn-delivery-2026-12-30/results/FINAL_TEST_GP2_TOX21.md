# GP2 on the frozen Tox21 test (descriptive, one shot)

Macro AUROC over 12 tasks, 783 test molecules, 95% paired bootstrap.

| model | macro AUROC [95% CI] | vs RF | vs same network without GP2 |
|---|---|---|---|
| RF | 0.780 [+0.751, +0.810] | - | - |
| ChemBERTa-v1 | 0.759 [+0.729, +0.789] | -0.021 [-0.045, +0.001] | - |
| MolFormer-full | 0.736 [+0.706, +0.769] | -0.044 [-0.071, -0.019] | - |
| GP2 (independent tasks) | 0.761 [+0.728, +0.793] | -0.019 [-0.044, +0.004] | - |
| ft_joint_TRcnn | 0.774 [+0.743, +0.805] | -0.006 [-0.028, +0.014] | - |
| ft_joint_half_TRcnn | 0.769 [+0.736, +0.801] | -0.011 [-0.037, +0.013] | - |
| ft_joint_comp_TRcnn | 0.769 [+0.738, +0.800] | -0.012 [-0.034, +0.010] | - |
| ft_joint_TRcnn + GP2 | 0.780 [+0.749, +0.810] | +0.000 [-0.019, +0.019] | +0.006 [-0.007, +0.019] |
| ft_joint_half_TRcnn + GP2 | 0.777 [+0.746, +0.807] | -0.003 [-0.025, +0.018] | +0.008 [-0.006, +0.022] |
| ft_joint_comp_TRcnn + GP2 | 0.778 [+0.748, +0.807] | -0.002 [-0.023, +0.017] | +0.009 [-0.004, +0.022] |
