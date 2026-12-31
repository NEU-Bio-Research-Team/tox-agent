# ClinTox paper split (148 test molecules, 10 positives): v8/v10 families retrained, one shot

AUROC [95% bootstrap CI over test molecules, 2000 valid draws of 2000] and AP. Descriptive only. With 10 positives the intervals are very wide.

## raw->raw

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.868 [0.719, 0.978] | 0.629 |
| P1d_joint_half | 0.820 [0.626, 0.988] | 0.669 |
| P1d_joint_comp | 0.820 [0.607, 0.975] | 0.606 |
| P1b_joint | 0.939 [0.879, 0.987] | 0.688 |
| GP2 | 0.851 [0.694, 0.974] | 0.581 |
| RF | 0.891 [0.775, 0.973] | 0.529 |
| RF + P1d_joint | 0.898 [0.794, 0.982] | 0.619 |
| GP2 + P1d_joint | 0.874 [0.744, 0.983] | 0.646 |
| RF + GP2 | 0.887 [0.762, 0.975] | 0.566 |

## raw->std

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.617 [0.414, 0.813] | 0.134 |
| P1d_joint_half | 0.653 [0.429, 0.855] | 0.157 |
| P1d_joint_comp | 0.635 [0.418, 0.855] | 0.234 |
| P1b_joint | 0.660 [0.526, 0.798] | 0.113 |
| GP2 | 0.665 [0.462, 0.853] | 0.159 |
| RF | 0.646 [0.405, 0.843] | 0.168 |
| RF + P1d_joint | 0.637 [0.417, 0.839] | 0.179 |
| GP2 + P1d_joint | 0.642 [0.439, 0.844] | 0.173 |
| RF + GP2 | 0.664 [0.449, 0.852] | 0.179 |

## std->std

| model | AUROC [CI] | AP |
|---|---|---|
| P1d_joint | 0.639 [0.384, 0.862] | 0.201 |
| P1d_joint_half | 0.716 [0.513, 0.887] | 0.247 |
| P1d_joint_comp | 0.666 [0.473, 0.845] | 0.242 |
| P1b_joint | 0.659 [0.446, 0.837] | 0.165 |
| GP2 | 0.698 [0.440, 0.909] | 0.263 |
| RF | 0.662 [0.404, 0.862] | 0.158 |
| RF + P1d_joint | 0.662 [0.403, 0.882] | 0.213 |
| GP2 + P1d_joint | 0.673 [0.399, 0.904] | 0.278 |
| RF + GP2 | 0.687 [0.417, 0.898] | 0.244 |

## std->std, clean subset (148 molecules, 10 positives; point estimates only)

| model | AUROC | AP |
|---|---|---|
| P1d_joint | 0.639 | 0.201 |
| P1d_joint_half | 0.716 | 0.247 |
| P1d_joint_comp | 0.666 | 0.242 |
| P1b_joint | 0.659 | 0.165 |
| GP2 | 0.698 | 0.263 |
| RF | 0.662 | 0.158 |
| RF + P1d_joint | 0.662 | 0.213 |
| GP2 + P1d_joint | 0.673 | 0.278 |
| RF + GP2 | 0.687 | 0.244 |
