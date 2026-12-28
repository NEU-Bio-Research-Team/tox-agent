# SMILESGNN v2: generalisation across ClinTox, hERG and Tox21 (experiment protocol and log)

Status: protocol written before any v2 model result was read (2026-12-27). Results are appended in the
"Results log" section at the bottom, with the date, never edited in place.

Code: `backend/predictor/research/studies/smilesgnn-v2-2026-12-27/` (`v2lib.py`, `run.py`, probes, `run_screen.sh`).
Outputs: `results/*.jsonl` and `results/preds/` in that folder (git-ignored; copy the numbers into this file).
Context: [smilesgnn-study-2026-12-27.md](smilesgnn-study-2026-12-27.md) (what v1 does and why its numbers are weaker
than they look), [paper-readiness plan](../plans/paper-readiness-2026-12-27.md) (task A1b/A1c).

## 1. Aim

Contribute a SMILESGNN v2 that holds up on **all three** datasets that ToxAgent has data for: ClinTox, hERG
(Karim, TDC) and Tox21 (12 tasks), under splits that cannot be gamed by string format or by leakage between
datasets. "Generalises" is defined operationally in section 5.

## 2. What is already measured (descriptive, before v2 training)

1. **ClinTox labels are predictable from how the SMILES string was written, not from chemistry.** In the raw file
   none of the toxic rows (CT_TOX = 1) uses lowercase aromatic atoms (all are Kekulé style), against 73.8% of the
   non-toxic rows. The one-feature rule "written with lowercase aromatic atoms" has test AUROC 0.949 (the raw
   sign gives 0.051). 45 standardised parents have rows with opposite labels (96 rows; 51 of the 112 positives): in
   every one of the 45 the first toxic row has `FDA_APPROVED = 0` and the first non-toxic row `FDA_APPROVED = 1`.
2. **Normalisation ladder** (character 1-3-gram logistic regression, paper scaffold split, 10 test positives, rows
   unchanged): raw 0.998; RDKit canonical 0.912; plus largest fragment 0.870; plus neutralise charges 0.619; full
   standardise 0.623. After standardisation with label-conflict rows removed: char n-gram 0.599, seven format
   features 0.532, ECFP4 forest 0.565 (all CIs include 0.5). Output: `results/style_ladder_probe.txt`,
   `results/clintox_norm_probe.txt`.
3. **hERG and Tox21 do not have this artefact:** raw and RDKit-canonical strings give the same probe scores
   (hERG 0.796 vs 0.796, Tox21 macro 0.723 vs 0.724), and both datasets are already written in one style.
4. Consequence: v1's ClinTox AUROC (0.987 in the paper, 0.9993 for the blocked checkpoint) measures the
   writing-style, fragment and charge differences. A claim about ClinTox has to be made on the standardised set.

## 3. Datasets and splits

| Dataset | Protocol | Train / val / test | Notes |
|---|---|---|---|
| hERG (Karim) | TDC scaffold seed 42, identical to `eval-split-v1.json` (asserted in code) | 9,411 / 1,344 / 2,690 | headline: AUROC |
| Tox21 | DeepChem scaffold, identical to `eval-split-v1.json` (asserted) | 6,258 / 782 / 783 | headline: macro AUROC over 12 tasks, masked labels |
| ClinTox, paper split | scaffold 80/10/10 as in the SMILESGNN paper (1,184 / 148 / 148, asserted); kept for comparison only | | 10 test positives |
| ClinTox, **standardised 5-fold scaffold CV** (CTS5) | standardise, drop 45 label-conflict parents, collapse duplicates, scaffold-grouped folds (test = fold, val = next fold) | 1,380 molecules, 59 positives, 9 to 14 positives per test fold | headline: AUROC pooled over the 5 test folds |

Standardisation = RDKit `Normalizer`, `LargestFragmentChooser(preferOrganic=True)`, `Uncharger`; permanent
charges (quaternary ammonium) are kept.

## 4. Model and the components under test

All variants share the v1 building blocks (3-layer GATv2 with jumping knowledge and mean-max pooling, 2-layer
character-level Transformer, d = 96, dropout 0.4, AdamW 5e-4, early stopping on validation) and a 14-column
masked output head [hERG, 12 Tox21, ClinTox]. Loss: binary cross-entropy averaged per column, then over columns,
so each task weighs the same.

| Component | Config name(s) | Hypothesis |
|---|---|---|
| Views: s = sequence, g = graph, e = ECFP4 count MLP | `s`, `g`, `e`, `base` (= sg, v1-like concat), `sge` | H1: an ECFP view closes most of the hERG gap to the forest baseline |
| Random-SMILES augmentation (10 fixed random atom orderings per molecule, one drawn per step) and test-time averaging over the canonical + 4 variants | `aug`, `s_aug`, `sge_aug` | H2: augmentation improves the sequence branch on hERG and Tox21 |
| True token-to-atom cross-attention (v1's attention is degenerate) as an add-on to concat | `sge_aug_xattn` | H3: no gain (v1 ablation found none); kept to show the repaired fusion is not the lever |
| Square-root inverse-prevalence positive weight | `*_posw` | H4: helps ClinTox/Tox21 ranking when positives are 4 to 8% |
| Joint training on all three datasets with a leakage guard (see below) | stage S4 | H5: shared training does not hurt hERG/Tox21 by more than one seed sd and helps ClinTox CTS5 |

Dead-parameter check: before the first run of every configuration, one backward pass; any trainable parameter
without gradient is listed in the result line (`DEAD=`). v1's fusion would have been flagged.

Leakage guard for joint training: a molecule is removed from dataset X's training rows if its standardised parent
occurs in the validation or test rows of any other dataset.

## 5. Decision rules (fixed in advance)

* Selection uses validation scores only. Screening seeds 0, 1, 2. The configuration chosen per dataset is then run
  on **fresh seeds 10 to 14** and only that run is quoted as the result; screening test numbers are shown but are
  not the claim.
* A component is adopted if its mean validation score over the screening seeds is higher than the comparator by
  at least 0.01 (hERG, Tox21 macro) or 0.02 (CTS5 pooled, which is noisier).
* Baselines reported in the same table, same splits: ECFP4 random forest (hERG 0.868, Tox21 macro 0.739,
  CTS5 to be computed), the served ChemBERTa dual head (hERG 0.837, Tox21 0.759), v1-like `base`.
* "SMILESGNN v2 generalises" is claimed only if, with seeds 10 to 14, the final configuration (a) is not below the
  v1-like `base` by more than the seed sd on any of the three datasets, (b) is above it with a paired bootstrap 95%
  interval that excludes 0 on at least two, and (c) on CTS5 is reported with its interval whether or not it exceeds
  0.5. Whether it beats the ECFP forest is reported either way, not used as a gate.
* A null or negative outcome on any hypothesis is written into the results log the same way as a positive one.

## 6. Stages

| Stage | Content | Seeds | Status |
|---|---|---|---|
| S0 | harness, split assertions, dead-parameter check, smoke test | | done 2026-12-27 |
| S1 | CTS5: `base, s, g, e, sge, sge_aug, sge_aug_posw`, 5 folds | 0,1,2 | done 2026-12-27 |
| S2 | hERG screen: `base, s, g, e, aug, sge, sge_aug, sge_aug_xattn` | 0,1,2 | done 2026-12-27 |
| S3 | Tox21 screen: S2 configs plus `sge_aug_posw` | 0,1,2 | done 2026-12-27 |
| S4 | joint training (hERG + Tox21 + CTS5 fold, leakage guard on): `e`, `sge_aug`, `base`, one run per CTS5 fold; compare each dataset against its single-dataset S1 to S3 result | 0,1,2 | done 2026-12-27 (`base` fold 0 only) |
| S5 | final, fresh seeds, paired bootstrap against `base` and the ECFP forest | 10 to 14 | after S4 and S6 |
| S4c | control for S4: single-dataset `e`, `sge_aug` on hERG and on Tox21 with the training rows filtered exactly as in joint fold 0 (`--guard_against`) | 0,1,2 | done 2026-12-27 |
| S6 | exploratory H6: pretrained GIN view (`p, pe, spe, pe_rand`) on hERG, Tox21, CTS5 | 0,1,2 | done 2026-12-27 |

## 6b. Exploratory addition after S1 to S3 (H6, registered before it was run)

S1 to S3 showed that the from-scratch sequence and graph views add nothing over a fingerprint MLP. Hypothesis H6
(exploratory, not part of the original plan): initialising the graph view from the released Hu et al. GIN
(supervised + masking, `data/pretrained_gnns/supervised_masking.pth`, 5 layers, 300 dims, 1.86 M parameters) adds
transferable chemistry that the small from-scratch encoders lack. Code: `v2p.py`, `run_p.py` (outside `v2lib.py`;
the checkpoint load is asserted, because the repo's own loader swallows load errors). Configurations:

| Config | Views |
|---|---|
| `p` | pretrained GIN only |
| `pe` | pretrained GIN + ECFP MLP |
| `spe` | sequence + pretrained GIN + ECFP |
| `pe_rand` | **control**: same architecture as `pe`, random initialisation (separates pretraining from architecture) |

Run as S6 on hERG, Tox21 and CTS5 with seeds 0 to 2, after S4 (`run_s6.sh`). Same lr (5e-4), dropout 0.5 inside the
GIN, no layer-wise lr. H6 counts as supported only if `pe` beats both `e` and `pe_rand` by the validation rule
(+0.01, or +0.02 on CTS5); otherwise the log says it was not.

## 7. Limits to keep in mind

* 3 screening seeds cannot separate differences below about 0.01 to 0.02 AUROC.
* The random SMILES variants are fixed once per molecule (seeded by the string), so seeds change which variant is
  drawn per step, not the variant pool.
* ECFP-only and ECFP-containing models have more parameters (1.2 to 1.6 M) than the v1-like `base` (0.42 M);
  parameter counts are logged per run.
* CTS5 test folds hold 9 to 14 positives; the interval on any single fold is wide, so the pooled AUROC is the
  quoted number.
* The only ClinTox positives left after removing conflicting parents are 59, and they may be a biased subset (the
  removed 51 are those whose non-toxic twin exists).

## 8. Results log

(2026-12-27, before S1 to S3 were read) Descriptive findings of section 2 recorded; nothing else yet.

### 2026-12-27, S1 (CTS5, standardised ClinTox, 5-fold scaffold CV, pooled out-of-fold AUROC, 59 positives)

Seeds 0 to 2 per fold. "Per-seed" = pooled AUROC of one seed, mean ± sd over 3 seeds; "ensemble" = mean of the
3 seeds' probabilities, bootstrap 95% CI over molecules. "val" = mean best validation AUROC (selection signal,
optimistic by construction). Params as logged. No dead parameters in any configuration.

| Model | Params | Per-seed pooled AUROC | Seed-ensemble [95% CI] | val |
|---|---|---|---|---|
| ECFP4 random forest (train+val folds) | | | 0.708 [0.634, 0.779] | |
| char 1-3-gram LR | | | 0.691 [0.608, 0.766] | |
| ECFP4 LR | | | 0.642 [0.561, 0.720] | |
| `e` (MLP on ECFP4 counts) | 1.16 M | 0.602 ± 0.021 | 0.627 [0.547, 0.699] | 0.695 |
| `sge_aug` | 1.56 M | 0.559 ± 0.009 | 0.568 [0.494, 0.640] | 0.670 |
| `sge_aug_posw` | 1.56 M | 0.555 ± 0.023 | 0.587 [0.510, 0.663] | 0.658 |
| `s` (sequence only) | 0.22 M | 0.524 ± 0.050 | 0.551 [0.475, 0.628] | 0.668 |
| `sge` | 1.56 M | 0.523 ± 0.015 | 0.545 [0.478, 0.613] | 0.658 |
| `g` (graph only) | 0.22 M | 0.525 ± 0.022 | 0.497 [0.427, 0.567] | 0.650 |
| `base` (v1-like sequence + graph concat) | 0.42 M | 0.492 ± 0.025 | 0.502 [0.425, 0.578] | 0.622 |

Reading, against the pre-set rules:

* **On the standardised ClinTox the v1-like model is at chance** (0.49 to 0.50, CI includes 0.5). The 0.987 of the
  paper does not transfer to a version of the data where format cannot carry the label.
* **No neural variant reaches the non-neural baselines** (forest 0.708, character LR 0.691). The best neural model,
  the ECFP MLP, is 0.10 below the forest. About 1,000 training molecules with 40 positives is the regime where
  from-scratch deep models have nothing to learn from.
* H1 (ECFP view): `sge` vs `base` validation +0.036, test +0.03: passes the +0.02 validation rule, but the gain is
  inside the seed and CI noise of a 59-positive set. H2 (augmentation): `sge_aug` vs `sge` validation +0.012, below the
  +0.02 rule, so not adopted on this dataset, although the test AUROC is 0.036 higher. H4 (positive weight): no gain
  (validation -0.012). H3 (xattn) is not part of S1.
* Per-fold early stopping on 7 to 14 validation positives picks epochs 0 to 5 in most runs; the validation signal
  is weak, which is one more reason to expect ClinTox to need external knowledge (S4) rather than tuning.
* Caveat: `base` uses concat fusion, not the degenerate attention fusion; v1's ablation on the paper split found the
  two indistinguishable, but this was not re-run on CTS5.

### 2026-12-27, S2 (hERG, frozen TDC scaffold split, test n = 2,690, AUROC, seeds 0 to 2)

Mean ± sd over 3 seeds. No dead parameters in any configuration. Reference: ECFP4 forest 0.868 [0.855, 0.882],
served ChemBERTa 0.837, v1 ablation (attention fusion, 3 seeds) 0.774 ± 0.010.

| Config | Params | Best epoch | val | test |
|---|---|---|---|---|
| `base` (sequence + graph, concat) | 0.42 M | 13.7 | 0.744 ± 0.018 | 0.766 ± 0.004 |
| `s` (sequence only) | 0.22 M | 0.7 | 0.731 ± 0.002 | 0.760 ± 0.003 |
| `g` (graph only) | 0.22 M | 21.7 | 0.745 ± 0.010 | 0.765 ± 0.012 |
| `aug` (sequence + graph, random-SMILES augmentation, TTA) | 0.42 M | 2.7 | 0.728 ± 0.002 | 0.764 ± 0.000 |
| `e` (MLP on ECFP4 counts only) | 1.16 M | 4.3 | 0.838 ± 0.002 | **0.863 ± 0.004** |
| `sge` (sequence + graph + ECFP) | 1.56 M | 4.3 | 0.839 ± 0.003 | 0.867 ± 0.004 |
| `sge_aug` | 1.56 M | 5.3 | 0.840 ± 0.001 | **0.870 ± 0.003** |
| `sge_aug_xattn` (true token-to-atom attention added) | 1.64 M | 6.3 | 0.838 ± 0.004 | 0.866 ± 0.006 |

Reading, against the pre-set rules:

* **H1 supported, and it is the only lever.** Adding the ECFP view lifts validation from 0.744 to 0.839 (+0.095) and
  test from 0.766 to 0.867 (+0.10). The ECFP MLP *alone* reaches 0.863.
* **The sequence and graph views add nothing measurable on top of the fingerprint**: `sge` vs `e` is +0.001
  validation, +0.004 test, inside seed noise. From scratch, the sequence-only and graph-only models stay at
  0.76 to 0.77 as in v1; the v1-like `base` is within noise of either alone, so v1's "fusion" had nothing to fuse.
* H2 (augmentation) not adopted: validation -0.016 without ECFP (`aug` vs `base`) and +0.001 with it
  (`sge_aug` vs `sge`), both below the +0.01 rule. Sequence-only stops improving after about one epoch, so the
  extra random SMILES do not help this small encoder.
* H3 (token-to-atom attention) not adopted: -0.001 validation. The repaired fusion is not the lever, as in v1's
  ablation.
* Against the baselines: the best v2 variants (0.867 to 0.870) are on par with the ECFP forest (0.868, CI
  0.855 to 0.882) and above the served ChemBERTa (0.837) and every v1 variant (0.77). They do not beat the forest.
* What the rule picks for hERG: only the ECFP view is adopted, so the validated configuration is the fingerprint
  model with or without the sequence/graph views; `e`, `sge` and `sge_aug` are indistinguishable at 3 seeds. All
  three go to S5 with `base`, so the claim can be stated either way.

(2026-12-27, written before S3 was read) S4 configurations chosen from S1/S2 only: `e` (what S2 shows carrying
hERG), `sge_aug` (the full multi-view model) and `base` (the v1-like reference). Note that S4's hERG and Tox21 test
scores come out five times per seed (once per ClinTox fold, because the fold changes which molecules the leakage
guard removes and what the shared encoder trains on); they are averaged over folds before comparing with S2/S3.

### 2026-12-27, S3 (Tox21, frozen DeepChem scaffold split, test n = 783, macro AUROC over 12 tasks, seeds 0 to 2)

Mean ± sd over 3 seeds. No dead parameters. Reference: ECFP4 forest 0.739, served ChemBERTa dual head 0.759,
pretrained GIN (Tox21 only, earlier ranking table) 0.781, v1 SMILESGNN research variants 0.692 to 0.732.

| Config | Params | Best epoch | val | test |
|---|---|---|---|---|
| `base` (sequence + graph, concat) | 0.42 M | 20.7 | 0.708 ± 0.014 | 0.707 ± 0.004 |
| `s` (sequence only) | 0.22 M | 14.7 | 0.743 ± 0.005 | 0.722 ± 0.004 |
| `g` (graph only) | 0.22 M | 3.7 | 0.585 ± 0.029 | 0.611 ± 0.020 |
| `aug` | 0.42 M | 25.3 | 0.722 ± 0.014 | 0.701 ± 0.007 |
| `e` (MLP on ECFP4 counts only) | 1.16 M | 6.0 | 0.750 ± 0.003 | **0.730 ± 0.011** |
| `sge` | 1.56 M | 15.0 | 0.720 ± 0.009 | 0.699 ± 0.004 |
| `sge_aug` | 1.56 M | 16.3 | 0.715 ± 0.004 | 0.692 ± 0.013 |
| `sge_aug_xattn` | 1.64 M | 8.7 | 0.715 ± 0.004 | 0.709 ± 0.016 |
| `sge_aug_posw` | 1.56 M | 10.3 | 0.708 ± 0.003 | 0.698 ± 0.009 |

Reading, against the pre-set rules:

* **Nothing from-scratch beats a simple fingerprint model on Tox21, and the extra views hurt.** The ECFP MLP alone
  (0.730) is above every multi-view variant (0.69 to 0.71) and above the v1-like `base` (0.707); adding the ECFP view to
  `base` raises validation by +0.012 (passes the +0.01 rule) but lowers test by 0.008, so the rule's gain does not
  transfer. The 1.56 M-parameter multi-view model overfits 6,258 training molecules.
* The graph encoder alone is the weakest (0.611); GATv2 trained from scratch on 12 sparse tasks stops after about
  4 epochs.
* H2 (augmentation) not adopted: validation -0.005 (`sge_aug` vs `sge`), test -0.007. H3 (xattn): no gain
  (validation unchanged, test +0.017 within the sd). H4 (positive weight): not adopted (validation -0.007).
* All variants sit below the ECFP forest (0.739), the served ChemBERTa (0.759) and the pretrained GIN (0.781).

### 2026-12-27, reading S1 to S3 together (before S4)

* Across the three datasets the same picture: **the ECFP view is the only component with a consistent benefit
  (hERG +0.10 over `base`), and a fingerprint MLP alone is as good as or better than every from-scratch
  sequence/graph combination** (hERG 0.863 vs 0.867 for `sge`; Tox21 0.730 vs 0.699; CTS5 0.602 vs 0.523). The
  multi-view models carry about 3.7 times as many parameters (and more on hERG) for no gain.
* The strongest earlier results on this machine (pretrained GIN 0.781, ChemBERTa 0.759 on Tox21; ChemBERTa-based
  ensembles on hERG) come from encoders pretrained on external data. Nothing in S1 to S3 suggests a from-scratch
  SMILESGNN can close that gap by architecture alone. If v2 is to be more than "ECFP MLP plus decoration", the
  next candidate component is **pretrained initialisation of the graph branch** (the Hu et al. supervised plus
  masking GIN is already on disk at `data/pretrained_gnns/supervised_masking.pth`) and/or joint training (S4).
  This is a new hypothesis (H6) added after seeing S1 to S3; it is exploratory, and its result will be labelled as
  such in this log.

(2026-12-27, S4 fold 0 seen while S4 was still running; S4 not yet analysed) The leakage guard removed **715 molecules
(4.3% of the 16,460 joint training rows)** from fold 0's training set: the datasets overlap a lot (drugs in hERG,
Tox21 and ClinTox). A joint model trained without the guard would have seen test molecules of the other datasets.
Joint hERG scores in fold 0 (`e` 0.835 to 0.850, `sge_aug` 0.84) are below the single-dataset S2 numbers (0.863,
0.870); whether that is lost training molecules or interference between tasks is what S4c is for. The control was
added after seeing this, and is labelled that way.

(2026-12-27, plan change during S4) A joint fold took 35 minutes, almost half of it the v1-like `base` configuration.
To save about an hour, S4 folds 1 to 4 run `e` and `sge_aug` only; `base` joint exists for fold 0 only (3 seeds) and
is reported as such, without a pooled 5-fold number. The change was made before folds 1 to 4 produced any result.

### 2026-12-27, S4 (joint training hERG + Tox21 + ClinTox CTS5 fold, leakage guard on; all 5 folds, seeds 0 to 2)

Leakage guard removed 581 to 715 molecules per fold (3.5% to 4.3% of the joint training rows). hERG and Tox21 scores are
mean ± sd over 5 folds x 3 seeds (15 runs; `base`: fold 0 only, 3 runs), compared with the single-dataset screens S2/S3.
ClinTox is the pooled out-of-fold AUROC over the 5 folds, mean ± sd over 3 seeds, compared with S1.

| Config | hERG joint | hERG single | Tox21 joint | Tox21 single | CTS5 pooled joint | CTS5 pooled single | CTS5 per-fold mean joint / single |
|---|---|---|---|---|---|---|---|
| `e` | 0.838 ± 0.009 | 0.863 ± 0.004 | 0.700 ± 0.013 | 0.730 ± 0.011 | **0.640 ± 0.030** | 0.602 ± 0.021 | 0.648 / 0.600 |
| `sge_aug` | 0.822 ± 0.023 | 0.870 ± 0.003 | 0.683 ± 0.010 | 0.692 ± 0.013 | 0.579 ± 0.025 | 0.559 ± 0.009 | 0.599 / 0.555 |
| `base` (fold 0 only) | 0.706 ± 0.016 | 0.766 ± 0.004 | 0.710 ± 0.018 | 0.707 ± 0.004 | not computed | 0.492 | |

Reading, against H5 (joint training must not hurt hERG/Tox21 by more than one seed sd and must help CTS5):

* **H5 is not supported as stated.** Joint training lowers hERG by 0.025 (`e`) and 0.048 (`sge_aug`) and Tox21 by 0.030
  and 0.009, each larger than one single-dataset seed sd for hERG and `e`-Tox21.
* ClinTox benefits on both configurations (`e` +0.038 pooled, +0.048 per fold; `sge_aug` +0.020 and +0.044). The `e`
  gain is about 1.3 seed sd and at the +0.02 adoption margin, so it is suggestive, not established; it stays far below
  the forest (0.708).
* Not yet separated: how much of the hERG/Tox21 drop is "fewer training molecules after the guard" and how much is task
  interference. S4c (queued after S6) trains the single-dataset models on exactly the guarded rows.
* The ClinTox gain is the pattern one expects from shared supervision on related toxicity endpoints (hERG, stress
  response assays) helping a 40-positive task; whether it survives S4c-style controls for the larger models is open.

### 2026-12-27, independent review by Codex (resolved model printed by the tool: `gpt-6.1-terra`, reasoning effort xhigh)

Brief: `docs/research/smilesgnn-v3-codex-brief-2026-12-27.md`; Codex read the repository files itself. Findings I accept
(checked against the files or against primary sources):

1. **My brief overstated "encoders fail within an epoch or two."** On hERG the sequence-only model stops at about epoch 1
   but graph-only trains for about 22 epochs; Tox21 sequence-only averages 14.7. Only the sequence branch on hERG and the
   small ClinTox folds stop that early. The phrase is corrected here and in the proposals.
2. **The forest baselines saw more data than the neural models.** hERG and Tox21 forests were fitted on train plus
   validation (10,755 and 7,040 rows) while the neural models train on train only (9,411 and 6,258); the CTS5 forest uses
   the train and validation folds, while neural models hold a fold out for early stopping. Reruns on train only are queued.
3. CTS5 pooled AUROC mixes probabilities of five different fold models (scale differences); per-fold AUROCs and their
   mean are now reported next to it.
4. The shared tokenizer is built from the training molecules of all three datasets before any guard (unlabelled vocabulary
   exposure; the vocabulary is characters, so the effect is tiny). The bundle uses a fixed character vocabulary instead.
5. Repeated test exposure: seeds 10 to 14 on the same frozen test sets do not restore independence after many
   configurations were inspected. Treat the whole v2/v3 programme as exploratory and confirm one locked winner on an
   untouched set (external or temporal) before any positive claim.
6. A dropout diagnostic (encoder dropout 0.1 instead of 0.4 for `s`, `g`, `base`) is the first experiment to separate
   under-training from "no signal"; it goes into the v3 bundle as the first stage.

Literature leads cited by Codex, checked against primary pages (title and authors only, the stated contents are not
re-verified): Xu et al., "How Powerful are Graph Neural Networks?" (arXiv 1810.00826, sum aggregation and multisets);
Peng et al., "Balanced Multimodal Learning via On-the-fly Gradient Modulation" (arXiv 2203.15332); Wang et al., "What
Makes Training Multi-Modal Classification Networks Hard?" (arXiv 1905.12681); Yu et al., "Gradient Surgery for
Multi-Task Learning" (PCGrad, arXiv 2001.06782). The ECFP paper (PubMed 20426451) and MoleculeNet (PMC5868307) pages could
not be rendered for a title check; both papers are well known, MoleculeNet is also at arXiv 1703.00564.

### 2026-12-27, caveat on every result that uses the released Hu GIN (S6, v3 case B, E)

The released `supervised_masking` weights were pretrained with **graph-level supervised learning on bioassay labels**
(Hu et al., arXiv 1905.12265; the paper describes multi-task prediction of "a diverse set of supervised labels", and I
did not verify the exact corpus size or assay list). Assays of that kind can include off-target liability endpoints
such as hERG, and the molecules overlap public benchmark sets. Therefore any hERG, Tox21 or ClinTox number obtained with
this encoder is `overlap-unknown`: it may reflect label information absorbed during pretraining, not generalisation.
S6 results are to be read as exploratory under this caveat. Only the decontaminated route (`pretrain_ecfp.py`, no
labels, parents and near-duplicates of val/test removed) can support a leakage-free claim.

Observation made while testing the v3 code (not part of a registered stage, one run, CPU): on CTS5, a logistic
regression on the frozen released-weights GIN embedding gave pooled AUROC 0.732 against 0.639 for the same network with
random weights and 0.635 for logistic regression on ECFP (forest on ECFP: 0.714 in that script). It is the first
configuration in this study to exceed the forest on the cleaned ClinTox, and also the one most exposed to the caveat above.

### 2026-12-27, v3 bundle (for the owner's RTX 3090)

New cases proposed after S1 to S4 and the Codex review are documented in
`docs/research/smilesgnn-v3-architecture-proposals-2026-12-27.md` and implemented, with the staged run scripts, fair
baselines (train-only vs train+val, validation-tuned forest and Tanimoto-SVM), a leakage-controlled ECFP-distillation
pretraining pipeline and an external-set check, in `backend/predictor/research/studies/smilesgnn-v3-cases-2026-12-27/`.
The zip (`~/smilesgnn-v3-cases-2026-12-27.zip`, built by `build_bundle.sh`) was smoke-tested after unzipping into a clean
directory (CPU, 8 cases, no dead parameters, no absolute paths). Fair CTS5 baselines from the smoke run of
`sgnn3.baselines` (pooled out-of-fold AUROC, train only / train+val): RF 0.703 / 0.708, ExtraTrees 0.708 / 0.700, LR on
ECFP 0.665 / 0.678, Tanimoto-SVM 0.674 / 0.680, 5-NN 0.640 / 0.650, tuned RF 0.694 / 0.712. The full stages are not run.

### 2026-12-27, S6 (exploratory H6: released Hu GIN view), hERG and Tox21 parts; CTS5 part still running

Mean ± sd over seeds 0 to 2; **all four configurations are overlap-unknown** (see the caveat above). `pe_rand` is the
random-initialisation control. Reference single-dataset values: `e` hERG 0.863, Tox21 0.730; `sge_aug` 0.870 / 0.692.

| Config | Params | hERG val | hERG test | Tox21 val | Tox21 test |
|---|---|---|---|---|---|
| `p` (pretrained GIN alone) | 1.94 M | 0.845 | 0.852 ± 0.003 | 0.800 | **0.776 ± 0.005** |
| `pe` (+ ECFP MLP) | 3.08 M | 0.839 | 0.865 ± 0.003 | 0.757 | 0.734 ± 0.009 |
| `spe` (+ sequence) | 3.27 M | 0.834 | 0.874 ± 0.001 | 0.762 | 0.736 ± 0.006 |
| `pe_rand` (control, same architecture) | 3.08 M | 0.834 | 0.863 ± 0.004 | 0.735 | 0.719 ± 0.007 |

Reading, against the rule registered for H6 (`pe` must beat both `e` and `pe_rand` by +0.01 on validation):

* **H6 as registered is not supported.** hERG: `pe` is +0.001 over `e` and +0.005 over `pe_rand` on validation. Tox21: `pe`
  is +0.022 over `pe_rand` but only +0.007 over `e`.
* **Unregistered observation, large and consistent with the pretraining-helps story: the pretrained GIN alone beats everything
  else on Tox21** (0.776 test, 0.800 validation; the served ChemBERTa is 0.759, the ECFP forest 0.739, `e` 0.730) and is far
  above the from-scratch GATv2 (`g`, 0.611) and above the random-init control with ECFP (0.719). On hERG it reaches 0.852
  alone, below the ECFP model (0.863) and above every from-scratch graph or sequence model (0.76 to 0.77).
* **Adding ECFP to the pretrained view hurts on Tox21** (0.776 to 0.734) and the best epoch drops from 34 to 7: the pattern
  expected when a fast-learning fingerprint branch dominates (modality competition). This is the motivation for the anchored
  gate in case D and for running `B_p` without `e` in the bundle; it is a hypothesis, not shown here.
* Caveat on interpretation: the large gain of the pretrained encoder may be partly leaked supervision (assay labels in
  pretraining) rather than transferable chemistry. Only case G (decontaminated, label-free pretraining) separates the two.

### 2026-12-27, S6 CTS5 part (ClinTox, standardised, 5-fold, pooled out-of-fold AUROC; overlap-unknown)

| Config | Per-seed pooled AUROC | Seed-ensemble [95% CI] | mean val |
|---|---|---|---|
| `pe` (pretrained GIN + ECFP) | 0.626 ± 0.021 | 0.658 [0.582, 0.731] | 0.739 |
| `spe` | 0.615 ± 0.024 | 0.658 [0.582, 0.729] | 0.728 |
| `p` (pretrained GIN alone) | 0.601 ± 0.016 | 0.614 [0.530, 0.691] | 0.758 |
| `pe_rand` (control) | 0.534 ± 0.043 | 0.603 [0.516, 0.687] | 0.681 |
| for reference, S1: `e` | 0.602 ± 0.021 | 0.627 [0.547, 0.699] | 0.695 |
| for reference, S4 joint `e` | 0.640 ± 0.030 | | |
| for reference, forest on ECFP | | 0.708 [0.634, 0.779] | |

* H6 on CTS5 by the registered validation rule (+0.02 on CTS5): `pe` beats `e` (+0.044) and `pe_rand` (+0.058), so the rule is
  met on this dataset; but on test the pooled gain over `e` is +0.024 with overlapping intervals, and every fine-tuned variant stays
  below the ECFP forest (0.708) and below the frozen-embedding logistic regression seen in the v3 smoke run (0.732).
  Across the three datasets H6 is therefore met on CTS5 only by validation, missed on hERG and Tox21 (against `e`), and all
  of it is overlap-unknown.
* The ordering "random-init GIN < fingerprint MLP < pretrained GIN + fingerprint" on CTS5 and "random-init < fingerprint <
  pretrained alone" on Tox21 is what pretraining knowledge (or leaked pretraining labels) would produce; case G is designed to
  tell the two apart.

### 2026-12-27, S4c (control for S4; fold 0 only, seeds 0 to 2): is the joint-training loss "fewer molecules" or "task interference"?

Single-dataset models trained on exactly the rows the joint run used in fold 0 (guard removed 164 hERG and 365 Tox21 training
molecules), compared with the joint model and with the unguarded single-dataset screen. Test AUROC, mean ± sd over 3 seeds.

| Dataset, config | Unguarded single (S2/S3) | Guarded single (S4c) | Joint (S4, fold 0) |
|---|---|---|---|
| hERG, `e` | 0.863 ± 0.004 | 0.862 ± 0.003 | 0.841 ± 0.007 |
| hERG, `sge_aug` | 0.870 ± 0.003 | 0.865 ± 0.008 | 0.841 ± 0.001 |
| Tox21, `e` | 0.730 ± 0.011 | 0.709 ± 0.008 | 0.712 ± 0.008 |
| Tox21, `sge_aug` | 0.692 ± 0.013 | 0.692 ± 0.005 | 0.672 ± 0.012 |

* **hERG: the loss is task interference, not lost data.** Removing 164 training molecules costs 0.001 (`e`) to 0.005
  (`sge_aug`); joint training costs a further 0.021 and 0.024.
* **Tox21, `e`: the loss is lost data, not interference.** Removing 365 molecules (5.8% of the Tox21 training rows) already costs
  0.021; the joint model is as good as the guarded single-dataset model (0.712 vs 0.709). Those removed molecules are the
  drug-like ones that also appear in hERG or ClinTox evaluation sets, so this loss is a property of the guard, not of joint training.
* **Tox21, `sge_aug`:** guarded single equals unguarded (0.692); joint is 0.020 lower, so there is interference for the larger model.
* Fold 0 and 3 seeds only; differences of 0.01 are within the seed sd.
* Consequence for the plan: PCGrad (v3 case J) has a concrete target, the roughly 0.02 hERG interference loss. The ClinTox
  gain from joint training (+0.04 for `e`) is a separate, still unexplained effect.
