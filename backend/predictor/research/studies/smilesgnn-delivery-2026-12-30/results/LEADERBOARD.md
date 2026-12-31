# SMILESGNN leaderboard (frozen test sets; descriptive; 2026-12-30)

Ranked by AUROC; AUPRC and its rank are alongside. "tied with #1" = paired bootstrap CI of the difference to the top model includes 0, so rows marked yes cannot be told apart from #1 on these data. Test sets have been used many times and the GP2 / v8 configurations were chosen after seeing CV: treat all of it as description, not confirmation. "SMILESGNN network" rows are single networks; "hybrid" and "+ graph memory" rows mix a network with RF or a graph kernel.

## hERG (2,690 test molecules)

| # | model | kind | AUROC [95% CI] | tied with #1 | AUPRC | AUPRC # |
|---|---|---|---|---|---|---|
| 1 | RF + C8 (prob mean) | hybrid | 0.890 [0.878, 0.902] | yes | 0.894 | 2 |
| 2 | C8 + GP2 | SMILESGNN + graph memory | 0.889 [0.876, 0.900] | yes | 0.891 | 5 |
| 3 | RF + KD8 (prob mean) | hybrid | 0.888 [0.876, 0.900] | yes | 0.896 | 1 |
| 4 | RF + joint_half (prob mean) | hybrid | 0.888 [0.875, 0.899] | yes | 0.893 | 3 |
| 5 | GP2 graph memory alone | non-neural (graph kernel) | 0.887 [0.875, 0.899] | yes | 0.890 | 6 |
| 6 | KD8 + GP2 | SMILESGNN + graph memory | 0.886 [0.874, 0.898] | yes | 0.892 | 4 |
| 7 | RF + MolFormer-full (rank mean) | hybrid | 0.886 [0.873, 0.898] | yes | 0.889 | 7 |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.884 [0.871, 0.896] | no | 0.887 | 8 |
| 9 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.882 [0.869, 0.894] | no | 0.882 | 9 |
| 10 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.875 [0.862, 0.887] | no | 0.875 | 11 |
| 11 | SMILESGNN C8 (v7 joint, hard labels) | SMILESGNN network | 0.873 [0.860, 0.886] | no | 0.874 | 13 |
| 12 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.871 [0.858, 0.885] | no | 0.873 | 14 |
| 13 | SMILESGNN KD8 (distilled) | SMILESGNN network | 0.870 [0.857, 0.883] | no | 0.880 | 10 |
| 14 | SMILESGNN joint_half | SMILESGNN network | 0.868 [0.855, 0.881] | no | 0.874 | 12 |
| 15 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.867 [0.853, 0.881] | no | 0.867 | 15 |
| 16 | MolFormer-full | pretrained transformer | 0.857 [0.842, 0.870] | no | 0.859 | 16 |
| 17 | PubChem-v1 | pretrained transformer | 0.840 [0.825, 0.856] | no | 0.844 | 17 |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.837 [0.822, 0.853] | no | 0.831 | 18 |
| 19 | ChemBERTa-quick | pretrained transformer | 0.795 [0.779, 0.812] | no | 0.781 | 19 |
| 20 | MolFormer-quick | pretrained transformer | 0.783 [0.765, 0.800] | no | 0.772 | 20 |

Earlier SMILESGNN versions (AUROC only, no predictions kept): SMILESGNN v3 best (Z1_sg_d01) 0.813; SMILESGNN original paper model 0.762.

Best single SMILESGNN network: **SMILESGNN C8 (v7 joint, hard labels)**, rank 11 of 20.

## Tox21 (783 test molecules, macro over 12 tasks)

| # | model | kind | AUROC [95% CI] | tied with #1 | AUPRC | AUPRC # |
|---|---|---|---|---|---|---|
| 1 | RF + TRcnn (prob mean) | hybrid | 0.788 [0.759, 0.818] | yes | 0.402 | 3 |
| 2 | RF + ChemBERTa-v1 + MolFormer-full (rank mean) | hybrid | 0.787 [0.758, 0.816] | yes | 0.397 | 6 |
| 3 | RF + ChemBERTa-v1 (rank mean) | hybrid | 0.787 [0.758, 0.815] | yes | 0.402 | 4 |
| 4 | TRcnn joint_comp + GP2 independent (rank mean) | SMILESGNN + graph memory | 0.784 [0.755, 0.814] | yes | 0.398 | 5 |
| 5 | TRcnn joint_comp + GP2 multi-task ICM (rank mean) | SMILESGNN + graph memory | 0.784 [0.755, 0.814] | yes | 0.397 | 7 |
| 6 | RF + TRcnn joint_comp (prob mean) | hybrid | 0.784 [0.753, 0.814] | yes | 0.406 | 2 |
| 7 | TRcnn + GP2 (rank mean) | SMILESGNN + graph memory | 0.780 [0.749, 0.810] | yes | 0.394 | 9 |
| 8 | RF (ECFP4 counts + MACCS + descriptors) | non-neural | 0.780 [0.751, 0.810] | yes | 0.395 | 8 |
| 9 | RF + MolFormer-full (rank mean) | hybrid | 0.778 [0.749, 0.808] | yes | 0.386 | 12 |
| 10 | SMILESGNN TRcnn (v7 joint) | SMILESGNN network | 0.774 [0.743, 0.805] | no | 0.371 | 14 |
| 11 | ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean) | transformer ensemble | 0.771 [0.739, 0.801] | yes | 0.368 | 15 |
| 12 | GP2 multi-task ICM (class-weighted) | non-neural (graph kernel) | 0.771 [0.739, 0.801] | yes | 0.386 | 10 |
| 13 | SMILESGNN TRcnn joint_half | SMILESGNN network | 0.769 [0.736, 0.801] | no | 0.382 | 13 |
| 14 | SMILESGNN TRcnn joint_comp | SMILESGNN network | 0.769 [0.738, 0.800] | no | 0.367 | 16 |
| 15 | GP2 independent tasks (class-weighted) | non-neural (graph kernel) | 0.767 [0.737, 0.798] | yes | 0.386 | 11 |
| 16 | ChemBERTa-v1 + MolFormer-full (prob mean) | transformer ensemble | 0.762 [0.733, 0.793] | no | 0.362 | 17 |
| 17 | GP2 independent tasks (unweighted) | non-neural (graph kernel) | 0.761 [0.728, 0.793] | no | 0.406 | 1 |
| 18 | ChemBERTa-v1 | pretrained transformer | 0.759 [0.729, 0.789] | no | 0.335 | 18 |
| 19 | PubChem-v1 | pretrained transformer | 0.738 [0.704, 0.769] | no | 0.330 | 19 |
| 20 | MolFormer-full | pretrained transformer | 0.736 [0.706, 0.769] | no | 0.326 | 20 |
| 21 | MolFormer-quick | pretrained transformer | 0.728 [0.695, 0.761] | no | 0.309 | 21 |
| 22 | ChemBERTa-quick | pretrained transformer | 0.704 [0.673, 0.736] | no | 0.277 | 22 |

Earlier SMILESGNN versions (AUROC only, no predictions kept): SMILESGNN v3 best (Z1_sg_d01) 0.744; SMILESGNN original paper model 0.711.

Best single SMILESGNN network: **SMILESGNN TRcnn (v7 joint)**, rank 10 of 22.

## ClinTox (five versions; AUROC unless stated)

ClinTox labels are confounded with how molecules are written in the paper split (0 of 148 test strings are in standardised form), so the same models are scored on five different footings. Only the last (cts5 CV, strings already standardised, 59 positives) is both format-clean and large enough to separate models at all.

### V1. Paper split, raw strings (148 test, 10 positives; what the original paper measures)

| # | model | AUROC |
|---|---|---|
| 1 | restored ClinTox SMILESGNN checkpoint (original authors) | 0.999 |
| 2 | P1b_joint | 0.939 [0.88, 0.99] |
| 3 | RF + P1d_joint | 0.898 [0.79, 0.98] |
| 4 | RF | 0.891 [0.78, 0.97] |
| 5 | RF + GP2 | 0.887 [0.76, 0.97] |
| 6 | GP2 + P1d_joint | 0.874 [0.74, 0.98] |
| 7 | P1d_joint | 0.868 [0.72, 0.98] |
| 8 | GP2 | 0.851 [0.69, 0.97] |
| 9 | P1d_joint_comp | 0.820 [0.61, 0.97] |
| 10 | P1d_joint_half | 0.820 [0.63, 0.99] |

Not comparable to anything below: this footing rewards memorising string format.

### V2. Paper split, standardised strings (std->std; 10 positives, CIs about ±0.2, nothing separable)

| # | model | AUROC | CI |
|---|---|---|---|
| 1 | P1d_joint_half | 0.716 | [0.51, 0.89] |
| 2 | GP2 | 0.698 | [0.44, 0.91] |
| 3 | RF + GP2 | 0.687 | [0.42, 0.90] |
| 4 | GP2 + P1d_joint | 0.673 | [0.40, 0.90] |
| 5 | P1d_joint_comp | 0.666 | [0.47, 0.84] |
| 6 | RF | 0.662 | [0.40, 0.86] |
| 7 | RF + P1d_joint | 0.662 | [0.40, 0.88] |
| 8 | P1b_joint | 0.659 | [0.45, 0.84] |
| 9 | P1d_joint | 0.639 | [0.38, 0.86] |

The restored SMILESGNN checkpoint scores 0.404 on canonical standardised strings.

### V3. Tox_pred split, raw (canonical) strings (146 test, 12 positives; the only footing shared with the Tox_pred checkpoints)

| # | model | AUROC | CI | source |
|---|---|---|---|---|
| 1 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed0 | 0.971 | - | recorded metric only (not re-scored) |
| 2 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed2 | 0.967 | - | recorded metric only (not re-scored) |
| 3 | Tox_pred multimodal_gin_molformer_clintox_seed2 | 0.966 | - | recorded metric only (not re-scored) |
| 4 | Tox_pred multimodal_gin_molformer_clintox_seed7 | 0.965 | - | recorded metric only (not re-scored) |
| 5 | RF (v8/v10 family, retrained) | 0.963 | [0.91, 0.99] | retrained here |
| 6 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed42 | 0.959 | - | recorded metric only (not re-scored) |
| 7 | Tox_pred multimodal_gin_molformer_clintox_seed0 | 0.951 | - | recorded metric only (not re-scored) |
| 8 | Tox_pred pretrained_molformer_xl_clintox | 0.945 | - | recorded metric only (not re-scored) |
| 9 | Tox_pred multimodal_gin_molformer_mmce_clintox_seed7 | 0.943 | - | recorded metric only (not re-scored) |
| 10 | RF + GP2 (v8/v10 family, retrained) | 0.939 | [0.83, 0.99] | retrained here |
| 11 | Tox_pred gnn_gatv2_clintox | 0.938 | - | recorded metric only (not re-scored) |
| 12 | Tox_pred fp_clintox | 0.937 | - | recorded metric only (not re-scored) |
| 13 | P1b_joint (v8/v10 family, retrained) | 0.935 | [0.80, 1.00] | retrained here |
| 14 | RF + P1d_joint (v8/v10 family, retrained) | 0.932 | [0.81, 1.00] | retrained here |

Full table (38 rows): RANKINGS.md. Rows marked "recorded" are Tox_pred's own test_metrics.json (best-fold model), not re-scored here.

### V4. Tox_pred split, standardised strings (models that could be re-scored; 12 positives)

| # | model | AUROC | CI | source |
|---|---|---|---|---|
| 1 | RF (v8/v10 family, retrained) | 0.891 | [0.75, 0.97] | retrained here |
| 2 | RF + GP2 (v8/v10 family, retrained) | 0.876 | [0.71, 0.97] | retrained here |
| 3 | GP2 (v8/v10 family, retrained) | 0.850 | [0.66, 0.97] | retrained here |
| 4 | RF + P1d_joint (v8/v10 family, retrained) | 0.843 | [0.66, 0.96] | retrained here |
| 5 | GP2 + P1d_joint (v8/v10 family, retrained) | 0.823 | [0.63, 0.96] | retrained here |
| 6 | P1d_joint_half (v8/v10 family, retrained) | 0.823 | [0.62, 0.95] | retrained here |
| 7 | P1b_joint (v8/v10 family, retrained) | 0.808 | [0.61, 0.94] | retrained here |
| 8 | P1d_joint (v8/v10 family, retrained) | 0.772 | [0.55, 0.94] | retrained here |
| 9 | P1d_joint_comp (v8/v10 family, retrained) | 0.770 | [0.57, 0.92] | retrained here |
| 10 | Tox_pred gnn_gin_clintox_seed7 | 0.673 | [0.48, 0.84] | checkpoint re-scored here |
| 11 | Tox_pred gnn_gin_clintox_seed0 | 0.618 | [0.43, 0.79] | checkpoint re-scored here |
| 12 | Tox_pred GIN, mean of 6 checkpoints | 0.613 | - | checkpoint re-scored here |

### V5. cts5 five-fold CV, strings already standardised (1,380 held-out, 59 positives; mean over folds)

| # | model | training | AUROC | AUPRC |
|---|---|---|---|---|
| 1 | P1d_joint_comp | standardised + random-SMILES augmentation | 0.780 | 0.298 |
| 2 | RF + GP2 | standardised | 0.758 | 0.292 |
| 3 | RF | standardised | 0.750 | 0.253 |
| 4 | P1d_joint_half | standardised + random-SMILES augmentation | 0.748 | 0.237 |
| 5 | GP2 | standardised | 0.747 | 0.285 |
| 6 | RF + P1d_joint | standardised | 0.745 | 0.256 |
| 7 | P1d_joint_comp | standardised | 0.742 | 0.262 |
| 8 | GP2 + P1d_joint | standardised | 0.740 | 0.261 |
| 9 | P1d_joint_half | standardised | 0.721 | 0.229 |
| 10 | P1d_joint | standardised | 0.710 | 0.200 |
| 11 | P1d_joint | standardised + random-SMILES augmentation | 0.695 | 0.234 |
| 12 | P1b_joint | standardised | 0.644 | 0.210 |

CIs and paired differences: FINAL_CLINTOX_CV.md. Tox_pred checkpoints cannot be scored here (their training folds contain these molecules).

