# v8 protocol: rules fixed before any v8 result exists

Written 2026-12-29, before the first training run. If you change a rule, change it here first and say why.

## Data hygiene

- Only the v3 train CSVs are read for labels (hERG 9,411 rows, Tox21 6,258 rows x 12 tasks). The validation, frozen test, external hERG and ClinTox
  files are never opened by v8 code. v7's `corpus.verify()` still audits them as a whole, which only hashes inputs.
- All scores are scaffold-grouped CV on those train rows. No score from v8 is a test or external result and none may be reported as one.
- Partition p2 is where screening happens. Partition p3 is for one confirmation run per locked configuration. p1, p2 and p3 share the same molecules.
- Models start from the v7 `joint` checkpoint (sha256 `f660fb0f...`), which was pretrained on filtered ZINC that excludes every
  structure in all hERG, Tox21 and ClinTox splits and the external hERG set (v7 audit: 249,261 molecules kept). The new pretrained modes use the same corpus.
- Cross-fitting rule (E2): a soft label for an outer-train row comes from a teacher fitted without that row's inner fold and without the outer holdout.
  The Platt calibration maps are cross-fitted too: the map applied to inner fold k is fitted on the other inner folds only, so a row's own label never
  enters the map that produces its soft target. One second-order path remains, as in any cross-fitted stacking: the teacher that produced another row's
  out-of-fold value was trained on this row. It is two parameters per task fitted on thousands of rows, but it is not zero.

## Primary contrasts

Only these count as findings. Everything else printed by `report.py` is secondary context. Contrasts are differences of mean AUROC
(mean over tasks, then over folds), seed-averaged predictions, paired on the same folds.

| Exp. | Primary contrast | Dataset and model |
|---|---|---|
| E1 | `sched_P1d_e16_T16 - sched_P1d_e16_T32` | hERG, P1d |
| E1 | `sched_TRcnn_e8_T8 - sched_TRcnn_e8_T32` | Tox21, task-readout CNN |
| E2 | `dist_C_ens - dist_C_hard` | hERG and Tox21 |
| E2 | `(dist_C_ens - dist_C_hard) - (dist_A_ens - dist_A_hard)` | hERG and Tox21, answers "context or only transfer" |
| E3 | `ft_joint_half_X - ft_joint_X` and `ft_joint_comp_X - ft_joint_X` | X = P1d (hERG), TRcnn (Tox21) |

## Rule for calling something a candidate

A primary contrast becomes a *candidate* only if all hold on p2, for that dataset alone:

1. mean AUROC difference of at least +0.003 for E1, +0.005 for E2 and E3 (retraining noise on one fold already reaches 0.01, so smaller is not worth acting on);
2. positive in at least 4 of 5 hERG folds, or 2 of 3 Tox21 folds;
3. positive for every seed in `seeds_pos`;
4. the scaffold-bootstrap interval excludes 0.

Datasets are never pooled to rescue a result. AP and Brier are reported beside AUROC; a gain in AUROC with a loss of more than 0.01 AUROC on
the other dataset is reported as a trade-off, not a win.

A candidate is then written into `LOCK.md` (one configuration per experiment: recipe, tmax, lambda, init, seeds) **before** running it with `PART=p3`.
It is *supported* only if the same four conditions hold on p3 with the locked configuration, run once. Even then it is a repeated look at the same molecules:
it supports "worth running on data that were never used for selection", nothing stronger. Three experiments with several contrasts each will produce
a few false candidates by chance; that is what p3 is for.

## Fixed choices in the code (change here first)

- Seeds 0, 1, 2 (E1 may use 0 to 4). Teachers in E2 use the student's seed. One pretraining seed (0) per mode.
- E2: inner folds K = 4 whole-scaffold folds per outer fold; lambda 0.5 (a sensitivity run with `--lam 0.25` or `0.75` is allowed and labelled `_l25`, `_l75`;
  it is not used to pick the headline arm); soft term on observed labels only; teachers fitted with the same recipe as the A student; `ens` = mean of Platt-calibrated RF and A.
- E3: mask fraction 15% for the graph branch; the SMILES branch has the same expected size, drawn independently per atom (single molecules can differ; batch averages match); expected overlap 1.0 (v7), 0.5 and 0.0; reconstruction head and loss weights as v7.
- Bootstrap: 4,000 draws, whole holdout scaffold groups resampled, same draws across arms, draws with a single-class task in any fold dropped (count printed).

## What would change my mind

- E1 null (all primary contrasts inside noise): the 8 to 16 epoch gain is the extra epochs, keep `fixed32`, and the schedule is not a lever.
- E2 `ens` student not above `hard` on either dataset: the RF + net gain does not transfer into one network with this loss; the ensemble remains the practical model.
- E2 positive for C and for A alike: the transfer works but says nothing about the SMILES context branch.
- E3 joint not above random under the rescue recipes: v7's pretraining does not help these tasks, and mask overlap is moot.
- E3 single-branch reconstruction regions near zero loss: the head copies, so an overlap gain would not be evidence for cross-modal learning.
