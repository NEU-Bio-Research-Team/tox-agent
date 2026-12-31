# Model rankings (frozen test sets, descriptive, 2026-12-30)

AUPRC. hERG: 2,690 test molecules. Tox21: macro over 12 tasks, 783 molecules. Rankings are by point estimate; "tied with #1" means the paired bootstrap CI of the difference to the top model includes 0. p2/p3 CV results are in RESULTS.md and are not mixed in here. Hybrids (network + RF or graph kernel) are listed separately from single networks in the "kind" column; they are not the same kind of model.

## hERG (frozen test)



| # | model | kind | {MNAME} [95% CI] | vs #1 [95% CI] | tied with #1 |
|---|---|---|---|---|---|
| 1 | RF + KD8 (prob mean) | hybrid | 0.896 [0.882, 0.908] | - | yes |
| 2 | RF + C8 (prob mean) | hybrid | 0.894 [0.879, 0.907] | -0.002 [-0.006, +0.002] | yes |
| 3 | RF + joint_half (prob mean) | hybrid | 0.893 [0.879, 0.906] | -0.003 [-0.007, +0.002] | yes |
| 4 | KD8 + GP2 | SMILESGNN + graph memory | 0.892 [0.878, 0.906] | -0.004 [-0.008, +0.001] | yes |
| 5 | C8 + GP2 | SMILESGNN + graph memory | 0.891 [0.876, 0.905] | -0.005 [-0.011, +0.002] | yes |
| 6 | GP2 graph memory alone | non-neural (graph kernel) | 0.890 [0.874, 0.904] | -0.006 [-0.014, +0.001] | yes |
| 7 | RF + MolFormer-full (rank mean) | hybrid | 0.889 [0.873, 0.902] | -0.007 [-0.013, -0.001] | no |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.887 [0.872, 0.901] | -0.009 [-0.014, -0.003] | no |
| 9 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.882 [0.866, 0.897] | -0.013 [-0.020, -0.006] | no |
| 10 | SMILESGNN KD8 (distilled) | SMILESGNN network | 0.880 [0.865, 0.894] | -0.015 [-0.020, -0.011] | no |
| 11 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.875 [0.859, 0.890] | -0.021 [-0.028, -0.014] | no |
| 12 | SMILESGNN joint_half | SMILESGNN network | 0.874 [0.859, 0.889] | -0.021 [-0.029, -0.014] | no |
| 13 | SMILESGNN C8 (v7 joint, hard labels) | SMILESGNN network | 0.874 [0.857, 0.889] | -0.022 [-0.031, -0.014] | no |
| 14 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.873 [0.856, 0.889] | -0.022 [-0.031, -0.014] | no |
| 15 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.867 [0.849, 0.883] | -0.028 [-0.038, -0.020] | no |
| 16 | MolFormer-full | pretrained transformer | 0.859 [0.842, 0.875] | -0.036 [-0.046, -0.026] | no |
| 17 | PubChem-v1 | pretrained transformer | 0.844 [0.824, 0.861] | -0.052 [-0.064, -0.041] | no |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.831 [0.811, 0.851] | -0.065 [-0.077, -0.053] | no |
| 19 | ChemBERTa-quick | pretrained transformer | 0.781 [0.756, 0.806] | -0.114 [-0.133, -0.095] | no |
| 20 | MolFormer-quick | pretrained transformer | 0.772 [0.748, 0.796] | -0.124 [-0.142, -0.106] | no |

## Tox21 (frozen test)



| # | model | kind | {MNAME} [95% CI] | vs #1 [95% CI] | tied with #1 |
|---|---|---|---|---|---|
| 1 | GP2 independent tasks (unweighted) | non-neural (graph kernel) | 0.406 [0.363, 0.463] | - | yes |
| 2 | RF + TRcnn joint_comp (prob mean) | hybrid | 0.406 [0.362, 0.469] | -0.001 [-0.024, +0.028] | yes |
| 3 | RF + TRcnn (prob mean) | hybrid | 0.402 [0.360, 0.465] | -0.004 [-0.027, +0.025] | yes |
| 4 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.402 [0.355, 0.461] | -0.005 [-0.029, +0.022] | yes |
| 5 | TRcnn joint_comp + GP2 independent (rank mean) | SMILESGNN + graph memory | 0.398 [0.356, 0.459] | -0.009 [-0.027, +0.017] | yes |
| 6 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.397 [0.353, 0.459] | -0.009 [-0.032, +0.019] | yes |
| 7 | TRcnn joint_comp + GP2 multi-task ICM (rank mean) | SMILESGNN + graph memory | 0.397 [0.355, 0.459] | -0.010 [-0.027, +0.016] | yes |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.395 [0.351, 0.453] | -0.012 [-0.033, +0.014] | yes |
| 9 | TRcnn + GP2 (rank mean) | SMILESGNN + graph memory | 0.394 [0.353, 0.455] | -0.012 [-0.025, +0.008] | yes |
| 10 | GP2 multi-task ICM (class-weighted) | non-neural (graph kernel) | 0.386 [0.345, 0.448] | -0.020 [-0.033, +0.001] | yes |
| 11 | GP2 independent tasks (class-weighted) | non-neural (graph kernel) | 0.386 [0.346, 0.449] | -0.020 [-0.034, +0.001] | yes |
| 12 | RF + MolFormer-full (rank mean) | hybrid | 0.386 [0.343, 0.444] | -0.021 [-0.044, +0.007] | yes |
| 13 | SMILESGNN TRcnn joint_half | SMILESGNN network | 0.382 [0.337, 0.448] | -0.025 [-0.057, +0.015] | yes |
| 14 | SMILESGNN TRcnn (v7 joint) | SMILESGNN network | 0.371 [0.329, 0.434] | -0.036 [-0.061, -0.003] | no |
| 15 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.368 [0.328, 0.429] | -0.038 [-0.063, -0.007] | no |
| 16 | SMILESGNN TRcnn joint_comp | SMILESGNN network | 0.367 [0.326, 0.432] | -0.039 [-0.064, -0.007] | no |
| 17 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.362 [0.318, 0.422] | -0.045 [-0.068, -0.014] | no |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.335 [0.294, 0.397] | -0.071 [-0.099, -0.036] | no |
| 19 | PubChem-v1 | pretrained transformer | 0.330 [0.289, 0.389] | -0.076 [-0.104, -0.041] | no |
| 20 | MolFormer-full | pretrained transformer | 0.326 [0.288, 0.383] | -0.081 [-0.108, -0.048] | no |
| 21 | MolFormer-quick | pretrained transformer | 0.309 [0.265, 0.367] | -0.098 [-0.128, -0.065] | no |
| 22 | ChemBERTa-quick | pretrained transformer | 0.277 [0.240, 0.338] | -0.129 [-0.160, -0.092] | no |

## ClinTox, paper split (148 test molecules, 10 positives)

Ranked by AUPRC with standardised strings (std->std), the format-controlled score. raw->raw is what the paper split measures and is confounded with how molecules are written. All CIs are very wide (10 positives): no two models here are distinguishable. The Tox_pred project checkpoints cannot be scored on this split (114 of its 148 test molecules are in their training folds).

| # | model | std->std AUPRC [CI] | raw->raw AUPRC [CI] | raw->std AUPRC |
|---|---|---|---|---|
| 1 | GP2 + P1d_joint | 0.278 [0.09, 0.62] | 0.646 [0.34, 0.91] | 0.173 |
| 2 | GP2 | 0.263 [0.09, 0.61] | 0.581 [0.26, 0.86] | 0.159 |
| 3 | P1d_joint_half | 0.247 [0.07, 0.59] | 0.669 [0.37, 0.93] | 0.157 |
| 4 | RF + GP2 | 0.244 [0.08, 0.58] | 0.566 [0.26, 0.84] | 0.179 |
| 5 | P1d_joint_comp | 0.242 [0.06, 0.53] | 0.606 [0.31, 0.87] | 0.234 |
| 6 | RF + P1d_joint | 0.213 [0.07, 0.53] | 0.619 [0.30, 0.88] | 0.179 |
| 7 | P1d_joint | 0.201 [0.06, 0.50] | 0.629 [0.32, 0.89] | 0.134 |
| 8 | P1b_joint | 0.165 [0.05, 0.43] | 0.688 [0.40, 0.92] | 0.113 |
| 9 | RF | 0.158 [0.06, 0.40] | 0.529 [0.21, 0.80] | 0.168 |

## ClinTox, Tox_pred split (146 test molecules, 12 positives)

The only split on which the Tox_pred checkpoints and the v8/v10 families can be compared (v8/v10 models were retrained on the same non-test rows). Ranked by raw-string AUPRC, the only column every row has; std->std (standardised strings) is shown where the model could be re-scored. Rows marked "recorded" come from the project's own test_metrics.json (best-fold model) and were not re-scored: they need HuggingFace base weights or model classes that are not loadable here; 114 of the paper-split test molecules are in their training folds, so nothing was scored on the paper split.

| # | model | raw AUPRC [CI] | std->std AUPRC [CI] | how |
|---|---|---|---|---|
| 1 | GP2 + P1d_joint (v8/v10 family, retrained) | 0.850 [0.61, 1.00] | 0.500 [0.23, 0.80] | retrained here |
| 2 | P1d_joint_half (v8/v10 family, retrained) | 0.849 [0.62, 1.00] | 0.473 [0.21, 0.74] | retrained here |
| 3 | Tox_pred multimodal_gin_molformer_clintox_seed7 | 0.835 | - | recorded metric only (not re-scored) |
| 4 | P1b_joint (v8/v10 family, retrained) | 0.823 [0.58, 0.98] | 0.441 [0.18, 0.71] | retrained here |
| 5 | GP2 (v8/v10 family, retrained) | 0.790 [0.53, 0.97] | 0.503 [0.25, 0.81] | retrained here |
| 6 | RF + P1d_joint (v8/v10 family, retrained) | 0.778 [0.51, 0.97] | 0.488 [0.23, 0.79] | retrained here |
| 7 | Tox_pred multimodal_gin_molformer_clintox_seed1 | 0.773 | - | recorded metric only (not re-scored) |
| 8 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed2 | 0.760 | - | recorded metric only (not re-scored) |
| 9 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed0 | 0.757 | - | recorded metric only (not re-scored) |
| 10 | Tox_pred gnn_gin_clintox_seed7 | 0.756 [0.51, 0.95] | 0.234 [0.09, 0.52] | checkpoint re-scored here |
| 11 | RF (v8/v10 family, retrained) | 0.752 [0.50, 0.93] | 0.473 [0.24, 0.75] | retrained here |
| 12 | RF + GP2 (v8/v10 family, retrained) | 0.747 [0.47, 0.94] | 0.512 [0.26, 0.80] | retrained here |
| 13 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed42 | 0.744 | - | recorded metric only (not re-scored) |
| 14 | P1d_joint (v8/v10 family, retrained) | 0.738 [0.46, 0.96] | 0.438 [0.20, 0.78] | retrained here |
| 15 | Tox_pred multimodal_gin_molformer_clintox_seed0 | 0.737 | - | recorded metric only (not re-scored) |
| 16 | Tox_pred gnn_dmpnn_clintox | 0.732 | - | recorded metric only (not re-scored) |
| 17 | Tox_pred multimodal_gin_molformer_clintox_seed2 | 0.720 | - | recorded metric only (not re-scored) |
| 18 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed1 | 0.720 | - | recorded metric only (not re-scored) |
| 19 | Tox_pred GIN, mean of 6 checkpoints | 0.711 | 0.238 | checkpoint re-scored here |
| 20 | Tox_pred gnn_gatv2_clintox | 0.708 | - | recorded metric only (not re-scored) |
| 21 | P1d_joint_comp (v8/v10 family, retrained) | 0.705 [0.43, 0.91] | 0.369 [0.15, 0.65] | retrained here |
| 22 | Tox_pred gnn_gin_clintox_seed0 | 0.684 [0.42, 0.89] | 0.206 [0.07, 0.42] | checkpoint re-scored here |
| 23 | Tox_pred fp_clintox | 0.681 | - | recorded metric only (not re-scored) |
| 24 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed7 | 0.679 | - | recorded metric only (not re-scored) |
| 25 | Tox_pred gnn_gin_clintox | 0.672 [0.40, 0.89] | 0.213 [0.08, 0.50] | checkpoint re-scored here |
| 26 | Tox_pred gnn_gin_clintox_seed2 | 0.671 [0.41, 0.88] | 0.183 [0.07, 0.43] | checkpoint re-scored here |
| 27 | Tox_pred fp_xgboost_single_clintox | 0.658 | - | recorded metric only (not re-scored) |
| 28 | Tox_pred gnn_gin_clintox_seed1 | 0.654 [0.39, 0.87] | 0.160 [0.07, 0.38] | checkpoint re-scored here |
| 29 | Tox_pred fp_lr_single_clintox | 0.638 | - | recorded metric only (not re-scored) |
| 30 | Tox_pred pretrained_molformer_xl_clintox | 0.634 | - | recorded metric only (not re-scored) |
| 31 | Tox_pred multimodal_gin_molformer_clintox_seed42 | 0.624 | - | recorded metric only (not re-scored) |
| 32 | Tox_pred gnn_gin_clintox_seed42 | 0.611 [0.34, 0.85] | 0.204 [0.06, 0.47] | checkpoint re-scored here |
| 33 | Tox_pred fp_rf_multi_clintox | 0.581 | - | recorded metric only (not re-scored) |
| 34 | Tox_pred fp_lr_multi_clintox | 0.542 | - | recorded metric only (not re-scored) |
| 35 | Tox_pred pretrained_chemberta_clintox | 0.476 | - | recorded metric only (not re-scored) |
| 36 | Tox_pred pretrained_unimol_lr_clintox | 0.385 | - | recorded metric only (not re-scored) |
| 37 | Tox_pred pretrained_unimol_xgboost_clintox | 0.367 | - | recorded metric only (not re-scored) |
| 38 | Tox_pred pretrained_chemberta2_77m_mtr_clintox | 0.322 | - | recorded metric only (not re-scored) |
