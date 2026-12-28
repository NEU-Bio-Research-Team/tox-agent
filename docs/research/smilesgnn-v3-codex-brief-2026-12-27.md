# Brief for an independent architecture review: can SMILESGNN be redesigned so that it earns its complexity?

Date: 2026-12-27. Audience: an independent reviewer who reads the repository files named below. All numbers are
from this repository's own runs; nothing here is quoted from a paper. Please mark any literature claim you make as
`verified` (you are sure it exists and says this) or `unverified lead`, because it will be checked.

## 1. The model under study

SMILESGNN (v1): a 2-layer character-level Transformer over the SMILES string (d = 96), a 3-layer GATv2 over the
molecular graph (hidden 96, jumping knowledge, mean+max readout), fused by a block called "cross-attention", then an
MLP head. Code: `backend/predictor/research/legacy_backend/graph_models_hybrid.py` (class
`SMILESGraphHybridPredictor`, fusion at lines 432 to 485). Facts already established
(`docs/research/smilesgnn-study-2026-12-27.md`): the fusion attends from one pooled vector to one pooled vector, so the
softmax is over one key and the output does not depend on the query (verified numerically; 4.5% of parameters get
zero gradient). Concat, sequence-only and graph-only give the same scores as the "attention" fusion.

## 2. The v2 harness and what it measured

Code: `backend/predictor/research/studies/smilesgnn-v2-2026-12-27/v2lib.py` (model class `V2`, training `train_one`),
`run.py`, protocol and decision rules in `docs/research/smilesgnn-v2-experiments-2026-12-27.md` (read sections 2 to 8,
the results log is at the bottom). Raw summaries: `results/s*_summary.txt`, `results/cts5_baselines.txt`,
`results/style_ladder_probe.txt` in the same study folder.

Views: s = SMILES token Transformer, g = GATv2 graph encoder, e = MLP over ECFP4 count vector (2048, log1p).
Training: AdamW lr 5e-4, wd 1e-4, dropout 0.4, batch 64, early stopping on validation AUROC, no LR schedule, 3 seeds.
Datasets (frozen scaffold splits): hERG Karim (9,411 / 1,344 / 2,690 train/val/test), Tox21 12 tasks (6,258 / 782 /
783, masked labels), ClinTox standardised and scaffold-grouped 5-fold CV ("CTS5", 1,380 molecules, 59 positives).

| Model (3 seeds) | hERG AUROC | Tox21 macro AUROC | CTS5 pooled AUROC |
|---|---|---|---|
| ECFP4 random forest (untuned) | 0.868 | 0.739 | 0.708 |
| `base`: s + g concat (v1-like) | 0.766 | 0.707 | 0.492 |
| `s` alone / `g` alone | 0.760 / 0.765 | 0.722 / 0.611 | 0.524 / 0.525 |
| `e`: ECFP MLP alone (1.2 M params) | 0.863 | 0.730 | 0.602 |
| `sge`: s + g + e | 0.867 | 0.699 | 0.523 |
| `sge_aug`: + random-SMILES augmentation and TTA | 0.870 | 0.692 | 0.559 |
| `sge_aug_xattn`: + true token-to-atom attention | 0.866 | 0.709 | not run |
| ChemBERTa-77M-MTR dual head (served, pretrained) | 0.837 | 0.759 | n/a |
| Hu et al. pretrained GIN (earlier table) | n/a | 0.781 | n/a |

Other observations:
* Best validation epochs are very early (sequence-only: 0 to 2 on hERG; most ClinTox runs 0 to 5). From-scratch
  sequence and graph encoders overfit or fail to optimise within an epoch or two.
* Joint training on hERG + Tox21 + ClinTox (shared encoder, 14-column masked head, leakage guard that removed about
  4% of rows because the datasets share molecules) lowers hERG by 0.03 to 0.05 and Tox21 by 0.01 to 0.03 against
  single-dataset training; ClinTox pooled over three folds is 0.610 for `e` and for `sge_aug` against 0.597 and
  0.547 single-dataset. A control separating "lost molecules" from "task interference" is still queued.
* ClinTox raw labels are predictable from SMILES writing style (toxic rows are never written with lowercase aromatic
  atoms); on the standardised set every probe is near chance except fingerprints and character n-grams (0.64 to 0.71).
* A pretrained-GIN view (Hu et al.) with a random-init control is queued but has no result yet.

## 3. Questions

1. **Reading of the evidence.** Is "from-scratch sequence and graph encoders add nothing at this data scale" the right
   reading, or is it an optimisation/tuning artefact (no LR schedule, early stopping on a noisy validation set,
   dropout 0.4 in the encoders, BatchNorm in the head, batch size, no weight averaging)? Which single change would you
   try first to tell the two apart?
2. **Theory.** Which known results bear on this? In particular: (a) expressiveness for multiset counts (sum versus
   attention/mean/max aggregation) and the link to ECFP count features; (b) multimodal "greedy learner" or modality
   competition, and what architectures or losses fix it; (c) what makes cross-view fusion non-degenerate;
   (d) negative transfer in multi-task and multi-dataset training and the cheap remedies; (e) why scaffold-split small
   data favours fingerprints and kernels, and what a learned model would need to match them.
3. **Proposals.** Propose between 5 and 10 concrete architecture cases for a "SMILESGNN v3", each as: modules and
   tensor shapes, loss, which of the observations above it addresses, the effect size you would expect (honest, with a
   range), the cheapest ablation that would falsify it, and the likely failure mode. Include at least one that uses
   external pretraining and say how to avoid pretraining-corpus leakage into the frozen test sets (the public
   corpora contain Tox21 and hERG molecules). Include at least one aimed at the 59-positive ClinTox problem.
4. **Pick three.** If only three cases could be run on one GPU in a week, which and why? What would you drop?
5. **Evaluation traps.** What am I likely missing in the protocol (selection on validation, seed counts, multiple
   comparisons across ten cases, paired tests, calibration, applicability domain)?
6. **Is there a defensible paper claim here at all** if the best case only matches a fingerprint forest? What would
   the smallest convincing positive result look like?

Keep the answer in plain prose with numbered sections matching these questions, no more than about 2,500 words.
Do not edit any file.
