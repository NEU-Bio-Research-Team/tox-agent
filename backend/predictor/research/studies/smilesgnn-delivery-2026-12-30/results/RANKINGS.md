# Model rankings (frozen test sets, descriptive, 2026-12-30)

AUROC. hERG: 2,690 test molecules. Tox21: macro over 12 tasks, 783 molecules. Rankings are by point estimate; "tied with #1" means the paired bootstrap CI of the difference to the top model includes 0. p2/p3 CV results are in RESULTS.md and are not mixed in here. Hybrids (network + RF or graph kernel) are listed separately from single networks in the "kind" column; they are not the same kind of model.

## hERG (frozen test)



| # | model | kind | AUROC [95% CI] | vs #1 [95% CI] | tied with #1 |
|---|---|---|---|---|---|
| 1 | RF + C8 (prob mean) | hybrid | 0.890 [0.878, 0.902] | - | yes |
| 2 | C8 + GP2 | SMILESGNN + graph memory | 0.889 [0.876, 0.900] | -0.002 [-0.005, +0.002] | yes |
| 3 | RF + KD8 (prob mean) | hybrid | 0.888 [0.876, 0.900] | -0.002 [-0.005, +0.001] | yes |
| 4 | RF + joint_half (prob mean) | hybrid | 0.888 [0.875, 0.899] | -0.003 [-0.006, +0.001] | yes |
| 5 | GP2 graph memory alone | non-neural (graph kernel) | 0.887 [0.875, 0.899] | -0.003 [-0.009, +0.003] | yes |
| 6 | KD8 + GP2 | SMILESGNN + graph memory | 0.886 [0.874, 0.898] | -0.004 [-0.008, +0.000] | yes |
| 7 | RF + MolFormer-full (rank mean) | hybrid | 0.886 [0.873, 0.898] | -0.004 [-0.010, +0.002] | yes |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.884 [0.871, 0.896] | -0.006 [-0.012, -0.001] | no |
| 9 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.882 [0.869, 0.894] | -0.009 [-0.015, -0.002] | no |
| 10 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.875 [0.862, 0.887] | -0.015 [-0.022, -0.009] | no |
| 11 | SMILESGNN C8 (v7 joint, hard labels) | SMILESGNN network | 0.873 [0.860, 0.886] | -0.017 [-0.022, -0.013] | no |
| 12 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.871 [0.858, 0.885] | -0.019 [-0.027, -0.011] | no |
| 13 | SMILESGNN KD8 (distilled) | SMILESGNN network | 0.870 [0.857, 0.883] | -0.020 [-0.026, -0.015] | no |
| 14 | SMILESGNN joint_half | SMILESGNN network | 0.868 [0.855, 0.881] | -0.022 [-0.029, -0.015] | no |
| 15 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.867 [0.853, 0.881] | -0.023 [-0.031, -0.015] | no |
| 16 | MolFormer-full | pretrained transformer | 0.857 [0.842, 0.870] | -0.034 [-0.043, -0.024] | no |
| 17 | PubChem-v1 | pretrained transformer | 0.840 [0.825, 0.856] | -0.050 [-0.061, -0.040] | no |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.837 [0.822, 0.853] | -0.053 [-0.063, -0.043] | no |
| 19 | ChemBERTa-quick | pretrained transformer | 0.795 [0.779, 0.812] | -0.095 [-0.110, -0.080] | no |
| 20 | MolFormer-quick | pretrained transformer | 0.783 [0.765, 0.800] | -0.107 [-0.121, -0.092] | no |
| ref | SMILESGNN v3 best (Z1_sg_d01) | SMILESGNN network, earlier study | 0.813 |  | n/a (no predictions here) |
| ref | SMILESGNN original paper model | SMILESGNN network, earlier study | 0.762 |  | n/a (no predictions here) |
| ref | Fingerprint MLP F_b (not SMILESGNN) | fingerprint network | 0.879 |  | n/a (no predictions here) |
| ref | Stack S_b1 = RF logit + MLP residual (not SMILESGNN) | hybrid, v3 study | 0.890 |  | n/a (no predictions here) |

## Tox21 (frozen test)



| # | model | kind | AUROC [95% CI] | vs #1 [95% CI] | tied with #1 |
|---|---|---|---|---|---|
| 1 | RF + TRcnn (prob mean) | hybrid | 0.788 [0.759, 0.818] | - | yes |
| 2 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.787 [0.758, 0.816] | -0.001 [-0.018, +0.016] | yes |
| 3 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.787 [0.758, 0.815] | -0.001 [-0.018, +0.016] | yes |
| 4 | TRcnn joint_comp + GP2 independent (rank mean) | SMILESGNN + graph memory | 0.784 [0.755, 0.814] | -0.003 [-0.018, +0.012] | yes |
| 5 | TRcnn joint_comp + GP2 multi-task ICM (rank mean) | SMILESGNN + graph memory | 0.784 [0.755, 0.814] | -0.004 [-0.018, +0.010] | yes |
| 6 | RF + TRcnn joint_comp (prob mean) | hybrid | 0.784 [0.753, 0.814] | -0.004 [-0.014, +0.005] | yes |
| 7 | TRcnn + GP2 (rank mean) | SMILESGNN + graph memory | 0.780 [0.749, 0.810] | -0.007 [-0.020, +0.004] | yes |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.780 [0.751, 0.810] | -0.008 [-0.023, +0.009] | yes |
| 9 | RF + MolFormer-full (rank mean) | hybrid | 0.778 [0.749, 0.808] | -0.010 [-0.027, +0.008] | yes |
| 10 | SMILESGNN TRcnn (v7 joint) | SMILESGNN network | 0.774 [0.743, 0.805] | -0.014 [-0.021, -0.007] | no |
| 11 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.771 [0.739, 0.801] | -0.017 [-0.039, +0.003] | yes |
| 12 | GP2 multi-task ICM (class-weighted) | non-neural (graph kernel) | 0.771 [0.739, 0.801] | -0.017 [-0.037, +0.005] | yes |
| 13 | SMILESGNN TRcnn joint_half | SMILESGNN network | 0.769 [0.736, 0.801] | -0.019 [-0.033, -0.005] | no |
| 14 | SMILESGNN TRcnn joint_comp | SMILESGNN network | 0.769 [0.738, 0.800] | -0.019 [-0.033, -0.006] | no |
| 15 | GP2 independent tasks (class-weighted) | non-neural (graph kernel) | 0.767 [0.737, 0.798] | -0.020 [-0.043, +0.004] | yes |
| 16 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.762 [0.733, 0.793] | -0.025 [-0.047, -0.006] | no |
| 17 | GP2 independent tasks (unweighted) | non-neural (graph kernel) | 0.761 [0.728, 0.793] | -0.027 [-0.051, -0.004] | no |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.759 [0.729, 0.789] | -0.028 [-0.052, -0.007] | no |
| 19 | PubChem-v1 | pretrained transformer | 0.738 [0.704, 0.769] | -0.050 [-0.079, -0.024] | no |
| 20 | MolFormer-full | pretrained transformer | 0.736 [0.706, 0.769] | -0.052 [-0.079, -0.027] | no |
| 21 | MolFormer-quick | pretrained transformer | 0.728 [0.695, 0.761] | -0.060 [-0.083, -0.039] | no |
| 22 | ChemBERTa-quick | pretrained transformer | 0.704 [0.673, 0.736] | -0.084 [-0.115, -0.055] | no |
| ref | SMILESGNN v3 best (Z1_sg_d01) | SMILESGNN network, earlier study | 0.744 |  | n/a (no predictions here) |
| ref | SMILESGNN original paper model | SMILESGNN network, earlier study | 0.711 |  | n/a (no predictions here) |
| ref | Fingerprint MLP F_b (not SMILESGNN) | fingerprint network | 0.748 |  | n/a (no predictions here) |
| ref | Stack S_b1 (not SMILESGNN) | hybrid, v3 study | 0.781 |  | n/a (no predictions here) |

## ClinTox, paper split (148 test molecules, 10 positives)

Ranked by AUROC with standardised strings (std->std), the format-controlled score. raw->raw is what the paper split measures and is confounded with how molecules are written. All CIs are very wide (10 positives): no two models here are distinguishable. The Tox_pred project checkpoints cannot be scored on this split (114 of its 148 test molecules are in their training folds).

| # | model | std->std AUROC [CI] | raw->raw AUROC [CI] | raw->std AUROC |
|---|---|---|---|---|
| 1 | P1d_joint_half | 0.716 [0.51, 0.89] | 0.820 [0.63, 0.99] | 0.653 |
| 2 | GP2 | 0.698 [0.44, 0.91] | 0.851 [0.69, 0.97] | 0.665 |
| 3 | RF + GP2 | 0.687 [0.42, 0.90] | 0.887 [0.76, 0.97] | 0.664 |
| 4 | GP2 + P1d_joint | 0.673 [0.40, 0.90] | 0.874 [0.74, 0.98] | 0.642 |
| 5 | P1d_joint_comp | 0.666 [0.47, 0.84] | 0.820 [0.61, 0.97] | 0.635 |
| 6 | RF | 0.662 [0.40, 0.86] | 0.891 [0.78, 0.97] | 0.646 |
| 7 | RF + P1d_joint | 0.662 [0.40, 0.88] | 0.898 [0.79, 0.98] | 0.637 |
| 8 | P1b_joint | 0.659 [0.45, 0.84] | 0.939 [0.88, 0.99] | 0.660 |
| 9 | P1d_joint | 0.639 [0.38, 0.86] | 0.868 [0.72, 0.98] | 0.617 |
| ref | restored ClinTox SMILESGNN checkpoint (checkpoint-eval-2026-12-28) | 0.404 (canonical + standardised) | 0.999 | 0.693 canonical only |

## ClinTox, Tox_pred split (146 test molecules, 12 positives)

The only split on which the Tox_pred checkpoints and the v8/v10 families can be compared (v8/v10 models were retrained on the same non-test rows). Ranked by raw-string AUROC, the only column every row has; std->std (standardised strings) is shown where the model could be re-scored. Rows marked "recorded" come from the project's own test_metrics.json (best-fold model) and were not re-scored: they need HuggingFace base weights or model classes that are not loadable here; 114 of the paper-split test molecules are in their training folds, so nothing was scored on the paper split.

| # | model | raw AUROC [CI] | std->std AUROC [CI] | how |
|---|---|---|---|---|
| 1 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed0 | 0.971 | - | recorded metric only (not re-scored) |
| 2 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed2 | 0.967 | - | recorded metric only (not re-scored) |
| 3 | Tox_pred multimodal_gin_molformer_clintox_seed2 | 0.966 | - | recorded metric only (not re-scored) |
| 4 | Tox_pred multimodal_gin_molformer_clintox_seed7 | 0.965 | - | recorded metric only (not re-scored) |
| 5 | RF (v8/v10 family, retrained) | 0.963 [0.91, 0.99] | 0.891 [0.75, 0.97] | retrained here |
| 6 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed42 | 0.959 | - | recorded metric only (not re-scored) |
| 7 | Tox_pred multimodal_gin_molformer_clintox_seed0 | 0.951 | - | recorded metric only (not re-scored) |
| 8 | Tox_pred pretrained_molformer_xl_clintox | 0.945 | - | recorded metric only (not re-scored) |
| 9 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed7 | 0.943 | - | recorded metric only (not re-scored) |
| 10 | RF + GP2 (v8/v10 family, retrained) | 0.939 [0.83, 0.99] | 0.876 [0.71, 0.97] | retrained here |
| 11 | Tox_pred gnn_gatv2_clintox | 0.938 | - | recorded metric only (not re-scored) |
| 12 | Tox_pred fp_clintox | 0.937 | - | recorded metric only (not re-scored) |
| 13 | P1b_joint (v8/v10 family, retrained) | 0.935 [0.80, 1.00] | 0.808 [0.61, 0.94] | retrained here |
| 14 | RF + P1d_joint (v8/v10 family, retrained) | 0.932 [0.81, 1.00] | 0.843 [0.66, 0.96] | retrained here |
| 15 | Tox_pred pretrained_chemberta_clintox | 0.926 | - | recorded metric only (not re-scored) |
| 16 | Tox_pred gnn_dmpnn_clintox | 0.920 | - | recorded metric only (not re-scored) |
| 17 | Tox_pred fp_xgboost_single_clintox | 0.919 | - | recorded metric only (not re-scored) |
| 18 | Tox_pred multimodal_gin_molformer_clintox_seed1 | 0.918 | - | recorded metric only (not re-scored) |
| 19 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed1 | 0.915 | - | recorded metric only (not re-scored) |
| 20 | Tox_pred GIN, mean of 6 checkpoints | 0.913 | 0.613 | checkpoint re-scored here |
| 21 | GP2 (v8/v10 family, retrained) | 0.907 [0.73, 1.00] | 0.850 [0.66, 0.97] | retrained here |
| 22 | Tox_pred fp_lr_single_clintox | 0.907 | - | recorded metric only (not re-scored) |
| 23 | P1d_joint_half (v8/v10 family, retrained) | 0.907 [0.71, 1.00] | 0.823 [0.62, 0.95] | retrained here |
| 24 | GP2 + P1d_joint (v8/v10 family, retrained) | 0.902 [0.71, 1.00] | 0.823 [0.63, 0.96] | retrained here |
| 25 | Tox_pred gnn_gin_clintox_seed7 | 0.898 [0.76, 0.99] | 0.673 [0.48, 0.84] | checkpoint re-scored here |
| 26 | Tox_pred fp_rf_multi_clintox | 0.894 | - | recorded metric only (not re-scored) |
| 27 | P1d_joint (v8/v10 family, retrained) | 0.888 [0.70, 1.00] | 0.772 [0.55, 0.94] | retrained here |
| 28 | Tox_pred gnn_gin_clintox_seed1 | 0.887 [0.76, 0.98] | 0.591 [0.39, 0.78] | checkpoint re-scored here |
| 29 | Tox_pred gnn_gin_clintox_seed0 | 0.880 [0.73, 0.98] | 0.618 [0.43, 0.79] | checkpoint re-scored here |
| 30 | Tox_pred pretrained_unimol_xgboost_clintox | 0.877 | - | recorded metric only (not re-scored) |
| 31 | P1d_joint_comp (v8/v10 family, retrained) | 0.876 [0.69, 0.99] | 0.770 [0.57, 0.92] | retrained here |
| 32 | Tox_pred fp_lr_multi_clintox | 0.869 | - | recorded metric only (not re-scored) |
| 33 | Tox_pred multimodal_gin_molformer_clintox_seed42 | 0.869 | - | recorded metric only (not re-scored) |
| 34 | Tox_pred gnn_gin_clintox_seed2 | 0.865 [0.71, 0.98] | 0.604 [0.39, 0.80] | checkpoint re-scored here |
| 35 | Tox_pred pretrained_unimol_lr_clintox | 0.855 | - | recorded metric only (not re-scored) |
| 36 | Tox_pred gnn_gin_clintox | 0.836 [0.67, 0.98] | 0.603 [0.39, 0.80] | checkpoint re-scored here |
| 37 | Tox_pred gnn_gin_clintox_seed42 | 0.802 [0.60, 0.98] | 0.537 [0.32, 0.75] | checkpoint re-scored here |
| 38 | Tox_pred pretrained_chemberta2_77m_mtr_clintox | 0.781 | - | recorded metric only (not re-scored) |
