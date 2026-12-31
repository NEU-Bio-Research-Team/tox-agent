# ClinTox, toxpred split (146 test molecules, 12 positives): v8/v10 families retrained, one shot

AUROC [95% bootstrap CI over test molecules, 2000 valid draws of 2000] and AP. Descriptive only. With 10 positives the intervals are very wide.

## raw->raw

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.888 [0.699, 0.995] | 0.738 |
| P1d_joint_half | 0.907 [0.710, 1.000] | 0.849 |
| P1d_joint_comp | 0.876 [0.695, 0.988] | 0.705 |
| P1b_joint | 0.935 [0.799, 0.999] | 0.823 |
| GP2 | 0.907 [0.730, 0.997] | 0.790 |
| RF | 0.963 [0.909, 0.994] | 0.752 |
| RF + P1d_joint | 0.932 [0.811, 0.997] | 0.778 |
| GP2 + P1d_joint | 0.902 [0.705, 1.000] | 0.850 |
| RF + GP2 | 0.939 [0.829, 0.995] | 0.747 |

## raw->std

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.721 [0.527, 0.874] | 0.222 |
| P1d_joint_half | 0.765 [0.581, 0.892] | 0.201 |
| P1d_joint_comp | 0.649 [0.437, 0.836] | 0.187 |
| P1b_joint | 0.699 [0.530, 0.836] | 0.154 |
| GP2 | 0.830 [0.624, 0.965] | 0.404 |
| RF | 0.884 [0.745, 0.967] | 0.397 |
| RF + P1d_joint | 0.826 [0.647, 0.945] | 0.336 |
| GP2 + P1d_joint | 0.792 [0.588, 0.935] | 0.303 |
| RF + GP2 | 0.861 [0.678, 0.971] | 0.440 |

## std->std

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.772 [0.555, 0.935] | 0.438 |
| P1d_joint_half | 0.823 [0.624, 0.954] | 0.473 |
| P1d_joint_comp | 0.770 [0.568, 0.924] | 0.369 |
| P1b_joint | 0.808 [0.615, 0.940] | 0.441 |
| GP2 | 0.850 [0.664, 0.970] | 0.503 |
| RF | 0.891 [0.749, 0.971] | 0.473 |
| RF + P1d_joint | 0.843 [0.660, 0.961] | 0.488 |
| GP2 + P1d_joint | 0.823 [0.629, 0.958] | 0.500 |
| RF + GP2 | 0.876 [0.706, 0.974] | 0.512 |

## std->std, clean subset (146 molecules, 12 positives; point estimates only)

| model | AUROC | AP |
|---|---|---|
| P1d_joint | 0.772 | 0.438 |
| P1d_joint_half | 0.823 | 0.473 |
| P1d_joint_comp | 0.770 | 0.369 |
| P1b_joint | 0.808 | 0.441 |
| GP2 | 0.850 | 0.503 |
| RF | 0.891 | 0.473 |
| RF + P1d_joint | 0.843 | 0.488 |
| GP2 + P1d_joint | 0.823 | 0.500 |
| RF + GP2 | 0.876 | 0.512 |
