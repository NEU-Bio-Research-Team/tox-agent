# Production checkpoints on the five ClinTox versions

zero-shot = mean of the 12 Tox21 probabilities of the production model; probe = logistic regression on its frozen embedding trained on the version's train rows (C=0.1, not tuned); ens3 = ChemBERTa-v1 + MolFormer-full + Hu-GIN (rank mean), ens5T = five transformers (rank mean). REF rows are retrained RF / SMILESGNN families from the earlier runs. AUROC [95% CI]; V5 is the mean over 5 folds (59 positives); V1-V4 have 10-12 positives.

## V1 paper raw

| # | model | AUROC [CI] | AUPRC |
|---|---|---|---|
| 1 | pubchem-v1 | probe | 0.996 [0.983, 1.000] | 0.963 |
| 2 | chemberta-v1 | probe | 0.986 [0.949, 1.000] | 0.924 |
| 3 | chemberta-quick | probe | 0.983 [0.941, 1.000] | 0.930 |
| 4 | ens5T | probe | 0.980 [0.930, 1.000] | 0.926 |
| 5 | molformer-quick | probe | 0.961 [0.866, 1.000] | 0.916 |
| 6 | ens3 | probe | 0.959 [0.901, 0.996] | 0.738 |
| 7 | molformer-full | probe | 0.949 [0.828, 1.000] | 0.912 |
| 8 | REF P1b_joint | 0.939 [0.879, 0.987] | 0.688 |
| 9 | REF RF | 0.891 [0.775, 0.973] | 0.529 |
| 10 | REF RF + GP2 | 0.887 [0.762, 0.975] | 0.566 |
| 11 | REF P1d_joint | 0.868 [0.719, 0.978] | 0.629 |
| 12 | REF GP2 | 0.851 [0.694, 0.974] | 0.581 |
| 13 | REF P1d_joint_comp | 0.820 [0.607, 0.975] | 0.606 |
| 14 | REF P1d_joint_half | 0.820 [0.626, 0.988] | 0.669 |
| 15 | gin-masking | probe | 0.749 [0.604, 0.868] | 0.149 |
| 16 | molformer-quick | zero-shot | 0.722 [0.499, 0.902] | 0.243 |
| 17 | pubchem-v1 | zero-shot | 0.621 [0.431, 0.793] | 0.117 |
| 18 | gin-masking | zero-shot | 0.554 [0.338, 0.743] | 0.087 |
| 19 | ens5T | zero-shot | 0.539 [0.354, 0.724] | 0.084 |
| 20 | ens3 | zero-shot | 0.497 [0.326, 0.650] | 0.070 |
| 21 | chemberta-v1 | zero-shot | 0.479 [0.299, 0.660] | 0.069 |
| 22 | molformer-full | zero-shot | 0.443 [0.278, 0.604] | 0.063 |
| 23 | chemberta-quick | zero-shot | 0.363 [0.212, 0.531] | 0.055 |

## V2 paper standardised

| # | model | AUROC [CI] | AUPRC |
|---|---|---|---|
| 1 | REF P1d_joint_half | 0.716 [0.523, 0.895] | 0.247 |
| 2 | REF GP2 | 0.698 [0.455, 0.917] | 0.263 |
| 3 | ens3 | probe | 0.697 [0.476, 0.876] | 0.232 |
| 4 | gin-masking | probe | 0.689 [0.504, 0.851] | 0.143 |
| 5 | REF RF + GP2 | 0.687 [0.438, 0.905] | 0.244 |
| 6 | molformer-full | probe | 0.685 [0.496, 0.844] | 0.165 |
| 7 | ens5T | probe | 0.671 [0.439, 0.867] | 0.150 |
| 8 | REF P1d_joint_comp | 0.666 [0.468, 0.849] | 0.242 |
| 9 | pubchem-v1 | probe | 0.666 [0.497, 0.817] | 0.114 |
| 10 | REF RF | 0.662 [0.428, 0.868] | 0.158 |
| 11 | molformer-quick | probe | 0.659 [0.457, 0.831] | 0.210 |
| 12 | REF P1b_joint | 0.659 [0.455, 0.848] | 0.165 |
| 13 | REF P1d_joint | 0.639 [0.403, 0.871] | 0.201 |
| 14 | chemberta-quick | probe | 0.592 [0.418, 0.763] | 0.113 |
| 15 | chemberta-quick | zero-shot | 0.580 [0.366, 0.773] | 0.098 |
| 16 | ens5T | zero-shot | 0.571 [0.372, 0.745] | 0.088 |
| 17 | chemberta-v1 | probe | 0.567 [0.360, 0.751] | 0.089 |
| 18 | pubchem-v1 | zero-shot | 0.560 [0.381, 0.711] | 0.081 |
| 19 | gin-masking | zero-shot | 0.558 [0.342, 0.749] | 0.089 |
| 20 | ens3 | zero-shot | 0.554 [0.384, 0.701] | 0.079 |
| 21 | molformer-full | zero-shot | 0.553 [0.310, 0.771] | 0.103 |
| 22 | molformer-quick | zero-shot | 0.537 [0.357, 0.695] | 0.077 |
| 23 | chemberta-v1 | zero-shot | 0.492 [0.299, 0.681] | 0.074 |

## V3 Tox_pred raw

| # | model | AUROC [CI] | AUPRC |
|---|---|---|---|
| 1 | REF RF | 0.963 [0.915, 0.994] | 0.752 |
| 2 | REF RF + GP2 | 0.939 [0.837, 0.995] | 0.747 |
| 3 | REF P1b_joint | 0.935 [0.805, 0.998] | 0.823 |
| 4 | molformer-full | probe | 0.913 [0.849, 0.960] | 0.519 |
| 5 | ens3 | probe | 0.907 [0.823, 0.969] | 0.535 |
| 6 | REF GP2 | 0.907 [0.739, 0.996] | 0.790 |
| 7 | REF P1d_joint_half | 0.907 [0.718, 1.000] | 0.849 |
| 8 | molformer-quick | probe | 0.889 [0.764, 0.973] | 0.639 |
| 9 | REF P1d_joint | 0.888 [0.710, 0.995] | 0.738 |
| 10 | ens5T | probe | 0.883 [0.759, 0.969] | 0.590 |
| 11 | REF P1d_joint_comp | 0.876 [0.706, 0.987] | 0.705 |
| 12 | gin-masking | probe | 0.802 [0.708, 0.887] | 0.233 |
| 13 | pubchem-v1 | probe | 0.790 [0.617, 0.930] | 0.316 |
| 14 | gin-masking | zero-shot | 0.787 [0.679, 0.885] | 0.284 |
| 15 | chemberta-v1 | probe | 0.771 [0.595, 0.908] | 0.358 |
| 16 | ens3 | zero-shot | 0.770 [0.655, 0.874] | 0.257 |
| 17 | chemberta-quick | probe | 0.745 [0.554, 0.899] | 0.288 |
| 18 | ens5T | zero-shot | 0.722 [0.596, 0.838] | 0.180 |
| 19 | molformer-quick | zero-shot | 0.714 [0.558, 0.845] | 0.177 |
| 20 | molformer-full | zero-shot | 0.705 [0.547, 0.843] | 0.234 |
| 21 | pubchem-v1 | zero-shot | 0.701 [0.549, 0.834] | 0.149 |
| 22 | chemberta-v1 | zero-shot | 0.672 [0.540, 0.803] | 0.143 |
| 23 | chemberta-quick | zero-shot | 0.642 [0.502, 0.768] | 0.125 |

## V4 Tox_pred standardised

| # | model | AUROC [CI] | AUPRC |
|---|---|---|---|
| 1 | REF RF | 0.891 [0.758, 0.972] | 0.473 |
| 2 | REF RF + GP2 | 0.876 [0.720, 0.976] | 0.512 |
| 3 | ens3 | probe | 0.863 [0.762, 0.950] | 0.491 |
| 4 | REF GP2 | 0.850 [0.676, 0.975] | 0.503 |
| 5 | REF P1d_joint_half | 0.823 [0.638, 0.958] | 0.473 |
| 6 | gin-masking | probe | 0.817 [0.733, 0.895] | 0.279 |
| 7 | REF P1b_joint | 0.808 [0.621, 0.944] | 0.441 |
| 8 | gin-masking | zero-shot | 0.805 [0.699, 0.902] | 0.296 |
| 9 | molformer-full | probe | 0.799 [0.676, 0.905] | 0.260 |
| 10 | ens3 | zero-shot | 0.791 [0.690, 0.880] | 0.227 |
| 11 | ens5T | probe | 0.785 [0.633, 0.915] | 0.345 |
| 12 | ens5T | zero-shot | 0.775 [0.671, 0.864] | 0.204 |
| 13 | REF P1d_joint | 0.772 [0.568, 0.958] | 0.438 |
| 14 | REF P1d_joint_comp | 0.770 [0.582, 0.924] | 0.369 |
| 15 | molformer-quick | zero-shot | 0.766 [0.599, 0.892] | 0.233 |
| 16 | molformer-full | zero-shot | 0.756 [0.603, 0.880] | 0.263 |
| 17 | chemberta-v1 | probe | 0.754 [0.568, 0.902] | 0.284 |
| 18 | pubchem-v1 | zero-shot | 0.751 [0.615, 0.859] | 0.173 |
| 19 | molformer-quick | probe | 0.747 [0.580, 0.888] | 0.267 |
| 20 | chemberta-quick | probe | 0.715 [0.518, 0.880] | 0.270 |
| 21 | chemberta-v1 | zero-shot | 0.700 [0.565, 0.811] | 0.149 |
| 22 | chemberta-quick | zero-shot | 0.692 [0.572, 0.802] | 0.138 |
| 23 | pubchem-v1 | probe | 0.643 [0.432, 0.838] | 0.184 |

## V5 cts5 CV (std)

| # | model | AUROC [CI] | AUPRC |
|---|---|---|---|
| 1 | REF RF + GP2 | 0.758 [0.681, 0.826] | 0.292 |
| 2 | REF RF | 0.750 [0.668, 0.823] | 0.253 |
| 3 | REF GP2 | 0.747 [0.673, 0.813] | 0.285 |
| 4 | REF P1d_joint_comp | 0.742 [0.657, 0.821] | 0.262 |
| 5 | pubchem-v1 | probe | 0.728 [0.659, 0.793] | 0.156 |
| 6 | REF P1d_joint_half | 0.721 [0.645, 0.801] | 0.229 |
| 7 | ens5T | probe | 0.710 [0.637, 0.781] | 0.216 |
| 8 | REF P1d_joint | 0.710 [0.632, 0.789] | 0.200 |
| 9 | ens3 | probe | 0.703 [0.627, 0.773] | 0.158 |
| 10 | gin-masking | probe | 0.690 [0.618, 0.756] | 0.120 |
| 11 | chemberta-quick | probe | 0.666 [0.586, 0.740] | 0.134 |
| 12 | ens3 | zero-shot | 0.660 [0.604, 0.716] | 0.076 |
| 13 | gin-masking | zero-shot | 0.659 [0.599, 0.723] | 0.100 |
| 14 | molformer-quick | probe | 0.658 [0.575, 0.734] | 0.177 |
| 15 | chemberta-v1 | probe | 0.657 [0.573, 0.735] | 0.139 |
| 16 | pubchem-v1 | zero-shot | 0.648 [0.576, 0.714] | 0.099 |
| 17 | REF P1b_joint | 0.644 [0.556, 0.732] | 0.210 |
| 18 | ens5T | zero-shot | 0.635 [0.569, 0.696] | 0.074 |
| 19 | chemberta-v1 | zero-shot | 0.633 [0.567, 0.690] | 0.075 |
| 20 | molformer-full | probe | 0.623 [0.544, 0.701] | 0.158 |
| 21 | molformer-full | zero-shot | 0.604 [0.528, 0.681] | 0.076 |
| 22 | molformer-quick | zero-shot | 0.585 [0.514, 0.653] | 0.071 |
| 23 | chemberta-quick | zero-shot | 0.581 [0.516, 0.644] | 0.067 |

