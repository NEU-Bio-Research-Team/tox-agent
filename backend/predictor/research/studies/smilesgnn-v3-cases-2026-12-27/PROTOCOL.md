# Protocol for the v3 runs (fix before running; changes go in the log with a date)

## Splits and what is compared
* hERG (Karim): frozen TDC scaffold split, 9,411 / 1,344 / 2,690. Tox21 (12 tasks, masked): frozen DeepChem scaffold split,
  6,258 / 782 / 783; headline = macro AUROC over the 12 tasks. ClinTox: **CTS5** (standardised, label-conflict parents removed,
  5-fold scaffold CV, 1,380 molecules, 59 positives); headline = AUROC pooled over the 5 test folds, and the mean of the
  5 per-fold AUROCs next to it. The paper's raw ClinTox split (`--clintox_fold -1`) is kept only for comparison; it is
  confounded by SMILES writing style and must not carry a claim.
* Every case is compared with `e` (ECFP4-count MLP) and with the tuned forest and Tanimoto-SVM from `sgnn3.baselines`
  (both training-pool variants). Gaps to the forest must use the train-only forest when the neural model trains on train only.

## Seeds and selection
* Screening seeds 0, 1, 2. Selection (which case, which component) uses **validation** scores only.
* Locked candidates are re-run on fresh seeds 10 to 14. This measures training variability only: after many cases have been
  looked at on the same frozen test sets, fresh seeds do **not** restore independence (winner's curse). Treat the whole
  programme as exploratory. A positive claim needs one case named in advance, a practically meaningful margin (at least
  0.02 AUROC on one primary endpoint over the equally treated fingerprint baseline), a paired interval excluding 0, no
  unacceptable loss on the other endpoints, an ablation showing the learned view causes the gain, **and** confirmation on an
  untouched set: `run.py --ext_csv external.csv --ext_col 0` scores a locked model on an external hERG (or other) set after
  removing every molecule whose standardised parent occurs in any train/val/test row. Choose that set before looking at results.
* A component is "adopted" if its mean validation score beats the comparator by at least 0.01 (hERG, Tox21 macro) or 0.02
  (CTS5 pooled, noisier). Adoption by validation is a screening rule, not evidence.

## Statistics
* Paired bootstrap over molecules (same molecules, all task labels kept together) for differences of seed-ensembled
  predictions (`sgnn3.analyze cts5` does it for CTS5). Scaffold-group resampling is stricter; report it if time allows.
* Report per-task Tox21 AUROCs with valid-label counts, AUPRC with prevalence for hERG and ClinTox, and calibration
  (slope/intercept, Brier) for any model proposed for use. Pooled CTS5 AUROC mixes five fold models; per-fold values are
  reported with it.
* Ten or more cases times three datasets is many comparisons. State how many cases were run; do not quote only the best.

## Leakage and exposure checklist (tick each in the write-up)
* Joint runs use the leakage guard (standardised parent of any other dataset's val/test molecule removed from training).
  For a single-dataset control with the same removal use `--guard_against herg,tox21,clintox`.
* The tokenizer vocabulary is fixed and dataset-independent (no vocabulary exposure of val/test molecules).
* Pretraining: case G removes exact parents and ECFP4 near-duplicates (Tanimoto >= 0.8) of every val/test molecule and all of
  ClinTox, uses no labels, and writes a report. Cases B, E (`--emb p`), H use public pretrained weights whose corpora are not
  audited here: label them `overlap-unknown`. The Hu supervised weights were trained on bioassay labels.
* Descriptor scaling (case F) is fitted on training rows only.
* Early stopping uses the validation split; a validation-fitted blend (case C) is mildly optimistic; a cross-fitted blend
  (out-of-fold predictions on the training rows, then a 2-weight blend) is the stricter variant and is not implemented.

## Stages (README has the commands)
0 smoke test; 1 fair baselines; 2 diagnostics Z; 3 cases A, F, D; 4 exploratory pretrained block B, E, H; 5 case G (clean
pretraining) ; 6 joint J with the guarded control; 7 blends C; 8 locked candidates on seeds 10 to 14 and the external set.
