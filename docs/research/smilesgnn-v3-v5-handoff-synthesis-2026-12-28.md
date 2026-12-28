# SMILESGNN v3 to v5 from the RTX 3090 host: what was found, what was checked, what it means for tox-agent

Written for the project owner. Read on 2026-12-28 from
`backend/predictor/research/studies/smilesgnn-mlserver-handoff-2026-12-28/smilesgnn-v3-v5-handoff-2026-12-28.zip`
(126,382,600 bytes, SHA-256 `c0e95a27cec850482849424e941d7fe3433dc989bb4775723a289e45459ef8af`, zip
integrity test clean, 1871 entries). Extracted into a scratch directory and read as data; no script from the
package was run. Reading order followed `HANDOFF_INDEX.md`: `analysis/RESULTS_TABLE.md`, `V5_REPORT.md`,
`V4_REPORT.md`, `REPORT.md`, `LOG.md`, then the raw results.

## 1. What was checked against the raw files

| Claim in the package | Recomputed from | Result |
|---|---|---|
| `S_b1` hERG test 0.8895 (single, seeds 20-24), 0.8927 (5-seed ensemble); Tox21 0.7811 and 0.7838 | `results/preds/v4f_*/S_b1_s20..24.npz` | Reproduced exactly. Seed sd 0.0019 / 0.0041 with n-1; the package's 0.0017 / 0.0037 use the population sd |
| `e` 0.861 / 0.725 / 0.598 (seeds 20-24); seeds 0-2: 0.867 / 0.722 / 0.637 | same, and `z_*.jsonl`, `z_cts5_*` preds | Reproduced |
| SMILESGNN `base` 0.762 / 0.711 / 0.543; `Z1_sg_d01` 0.813 / 0.744 / 0.537 | `z_herg.jsonl`, `z_tox21.jsonl`, CTS5 preds | Reproduced |
| Fingerprint baselines 0.874 (tuned Tanimoto SVM, hERG), 0.742 (LR, Tox21) | `results/baselines.json` | Reproduced |
| External hERG: `S_b1` 0.693 (ensemble), `e` 0.611 | `Pe`/`Ye` in `v4f_herg` preds | Reproduced |
| ClinTox RF on MACCS 0.807 [0.748, 0.857], +0.086 [+0.022, +0.154] over RF on ECFP counts | Rebuilt independently from the CTS5 split CSVs (RDKit MACCS, RF 500 trees, balanced_subsample, `random_state` 0) | Reproduced to three decimals |
| `V4_REPORT.md` reference R: Tox21 0.7735, CTS5 0.736 | `analysis/out_da12_v4_final.txt` against `results/offsets/reference_R.json` (0.7757 and 0.7311) | **Two different RF fits, see 3.1** |

Not re-run: the stack training itself (needs the 22 MB feature caches that stayed on the host), the v5
base-learner search, Tox21 per task. Those rest on the package's own logs.

New measurements made here, not in the package:

* ClinTox RF repeated over five `random_state` values (below, 3.3).
* The three registered checkpoints scored on the same 1714 external hERG molecules (section 5).

## 2. Results by dataset, and what status each has

All numbers are test AUROC on the frozen splits, mean of single models over seeds 20-24 unless stated; the
"5-seed ensemble" is the mean of the five models' probabilities. `R` is the fixed random forest on the bank
(ECFP4 counts + atom pairs + MACCS + RDKit descriptors).

| | hERG (n = 2690) | Tox21 macro (n = 783) | ClinTox, CTS5 pooled (59 positives) |
|---|---|---|---|
| SMILESGNN as in the paper (sequence + graph, `base`) | 0.762 | 0.711 | 0.543 |
| Best sequence + graph variant (encoder dropout 0.1) | 0.813 | 0.744 | 0.537 |
| `e`, ECFP-count MLP | 0.861 | 0.725 | 0.598 |
| `R`, RF on the bank | 0.883 | 0.774 | 0.736 |
| `S_b1`, RF logit + MLP residual | **0.890** (ensemble 0.893) | **0.781** (ensemble 0.784) | 0.733 (ensemble) |
| RF on MACCS | not applicable | not applicable | **0.807** [0.748, 0.857] |
| Served ChemBERTa (artifact card, same frozen tests) | 0.837 | 0.760 | not applicable |

The served model's two numbers reproduce on the frozen splits (hERG 0.8372, Tox21 0.7595 against the
recorded 0.8372 and 0.7595), so the comparison is on the same molecules.

### 2.1 Met a criterion that was written before the run

Every one of these is still a candidate. The package says so itself: no second untouched external set exists and
the frozen tests have been used for many configurations.

* **Stack `S_b1` (A2b):** ensemble minus `R` is +0.0102 [+0.005, +0.016] on hERG and +0.0103 [+0.002, +0.018] on
  Tox21 against a criterion of +0.01 with an interval excluding 0. Met, at the edge (3.1).
* **ClinTox RF on MACCS (A6):** the criterion was "not worse and cheaper"; met. The paired gain over RF on
  ECFP counts excludes 0, from a comparison of 8 heads (and 18 more in v5) (3.3).
* **Optimisation check Z:** lowering encoder dropout from 0.4 to 0.1 lifts the graph encoder by +0.038 and the
  sequence + graph model by +0.051 on hERG, so part of the earlier verdict on from-scratch encoders was an
  optimisation artefact. They remain at least 0.054 below `e` on hERG.
* **Fingerprint-count model `F_b` (v3 stage 8):** met every applicable item of the protocol, including +0.064
  [+0.043, +0.084] over `e` on the external hERG set. It is later shown to be below `R` and `S_b1`, so what it
  demonstrates is that richer inputs help, not that its architecture does.

### 2.2 Tested and not met

* From-scratch sequence + graph models (`base`, `s`, `g`, all Z cases) are below `e` on every dataset and below the
  fingerprint baselines. The ClinTox figure of 0.9993 in the paper is the writing-style artefact already
  documented; on the protocol that removes it, every case that does not contain the forest is at 0.49 to 0.66 pooled (the top of that range is the overlap-unknown joint model `J_pe_pcgrad`; the leakage-controlled cases are at 0.49 to 0.64).
* Leakage-controlled pretraining `G_q` (case G): +0.043 on frozen hERG and +0.035 on Tox21 over random init, but on
  the external set the random-init control `B_r` beats it by 0.033 [0.012, 0.053]. Not supported.
* `D_sge_anchor` (+0.009 external), regularised bank MLP `V_b3` (A2a, -0.020 on Tox21), graph as residual
  learner (A3, -0.002 hERG), multi-target pretraining `G2_q` (A5, +0.003 over `G_q`), joint training with PCGrad (J).
  The package also states that dropping the sequence branch is not shown to be free on Tox21 (+0.008, interval
  contains 0).
* **v5:** nothing confirmed. Better base learners alone tie `S_b1`; the best Tox21 stack (ensemble 0.7945) is
  +0.011 [-0.003, +0.025] above the current best and was not adopted by the validation rule. hERG +0.0024
  [-0.0021, +0.0067].

### 2.3 Exploratory, or not interpretable as evidence

* **Overlap-unknown (the released Hu GIN weights were pretrained on supervised bioassay labels):** `B_p` Tox21 0.772
  (+0.051 over `e`), `B_pe_frozen`, ChemBERTa embeddings `H_c` (hERG 0.833), joint `J_pe_pcgrad`. Not usable as
  leakage-free results.
* **Descriptive only (the external hERG set was spent at stage 8):** `B_r` beating `e` externally by +0.059 to
  +0.063 (a reversal of the frozen-test order, reproduced over seeds but not over data), and every external number.
* **The reading that most of the gain is input information:** RF on counts + MACCS + atom pairs + descriptors
  already beats `e` by +0.036 on Tox21; the network residual adds about +0.01. The package presents this as a
  hypothesis for new data, not a result.

## 3. What the cross-check found that the package does not say

**3.1 The A2b margin is not robust to refitting the reference.** The package contains two fits of the
fixed RF: `reference_R.json` (hERG 0.8825, Tox21 0.7757, CTS5 pooled 0.7311) and the cross-fitted offsets that
`V4_REPORT.md` and `RESULTS_TABLE.md` use (Tox21 0.7735, CTS5 0.736). The stack is paired with the second, which
is the right pairing. But against the first, the Tox21 margin of `S_b1` is 0.7838 - 0.7757 = +0.0081, under the
+0.01 criterion. The verdict "met, at the margin" is therefore within the noise of refitting one random forest.
The package's own sentence ("the real effect is about +0.01, no larger") is the right reading.

**3.2 The low seed spread of `S_b1` does not include the forest.** All five network seeds start from one
RF fit's offsets, so a seed sd of 0.0017 (hERG) says nothing about how much a refit of the forest moves the
result. This was measured only for ClinTox (3.3); for hERG and Tox21 it was not.

**3.3 The ClinTox headline is the best of five forest seeds.** Repeating the rebuilt RF on MACCS over
`random_state` 0 to 4: pooled AUROC 0.807, 0.789, 0.793, 0.791, 0.798 (mean 0.795, sd 0.007). The reference
RF on ECFP counts is 0.721, 0.703, 0.707, 0.693, 0.707 (mean 0.706, sd 0.010), so its best seed is also the one
used. The gap between the two (+0.086 at seed 0, about +0.089 on the means) is steady. The accurate statement is
"about 0.80 at 59 positives, 95% interval roughly +/-0.05 to 0.06, after selecting among 26 heads". The package's own
table also says models closer than about 0.09 cannot be ranked at this size; `R` (0.736) is 0.071 below RF on MACCS.

**3.4 The frozen hERG test measures interpolation.** 52% of its molecules have a training neighbour at Tanimoto
0.7 or more, and 5-NN alone gets 0.83; for the external set the figure is 2.6%. This is why scores of 0.86 to 0.89
on the frozen test fall to 0.61 to 0.69 on the external set for every model, and why a high frozen-test number is
not evidence of generalisation to new chemistry.

**3.5 Two small data-quality facts.** 24 of the 2632 unique frozen hERG test parents also occur in train (0.9%),
five of the 38 cross-split parents carry conflicting labels, so the scaffold split is not perfectly parent-disjoint;
the stage-1 baselines used ECFP bits, which understate the forest (the log corrects this itself).

## 4. What it means for the SMILESGNN paper

The best-performing recipe in the package, `S_b1`, contains **no sequence branch and no graph branch**: it is a
random forest with a residual MLP on fingerprints and descriptors. Everything that is specific to SMILESGNN (the
sequence encoder, the graph encoder, their fusion) was tested in several forms and never beat a fingerprint
model on any of the three datasets. What the work does support is narrower and still useful: the ClinTox
artefact and the CTS5 protocol, the finding that input information matters more than architecture, the
characterisation of the datasets (interpolation versus extrapolation), and a set of negative results with
controls. Whether the paper gets a v2 on that basis (plan item A1e) remains the owner's decision.

## 5. What it means for tox-agent

**Predictor.** On the same frozen tests the served ChemBERTa (hERG 0.837, Tox21 0.760) is below the fixed forest
`R` (0.883, 0.774) and well below `S_b1` (0.890, 0.781). On the external hERG set (1714 molecules, descriptive;
none of the three checkpoints was ever tuned on it) the three registered checkpoints score
`herg-tox21-chemberta-v1` 0.626 [0.597, 0.651], `-quick-v1` 0.629 [0.600, 0.653], `-pubchem-v1` 0.625
[0.599, 0.654], against 0.693 for `S_b1`, 0.686 for `R`, 0.611 for `e` and 0.59 to 0.63 for the fingerprint
baselines. So the served models sit with the fingerprint baselines on new chemistry and about 0.06 under the stack.
This raises item A3 (a non-neural baseline in the frozen benchmark) from "todo" to the first thing to add: the
fixed forest on the bank is the bar, and it needs no GPU. It does not by itself justify serving `S_b1`: it is not
packaged for inference, has no calibration, no AUPRC and no per-task Tox21 numbers, and is a candidate rather than a
confirmed model.

**Explainer.** The token-level attribution work applies to the ChemBERTa family only. A forest or stack on
fingerprints has no token embeddings; explaining it would need a different method (for example tree attributions
over fingerprint bits mapped back to atoms), and the rule that a prediction and its explanation come from one model
(I11) means serving such a model would also mean building that explainer. The "every checkpoint" rollout therefore
stays within the three registered ChemBERTa-type checkpoints.

**Agents.** Two things follow. First, performance falls with similarity to the training set (for `e`, 0.904 at
similarity 0.7 or more, 0.713 below 0.3), so a statement about how much to trust a prediction should be conditioned
on similarity to the training data; this supports item C5 (a similarity-to-train baseline for Study 1). Second, the
external set (ChEMBL 2021 onward, 1714 molecules with labels) is a source of compounds where the served model is
often wrong, which fits item C1 (a confirming set the repair has never seen) and C2 (compounds measured after the
prediction). It has a trap: its labels are ChEMBL records, and the agent's evidence step reads ChEMBL, so it would
find the answer. It is usable only with a retrieval cut-off before 2021, which would have to be built and tested.

## 6. Open questions for the owner

1. Does the paper get a v2 on the narrower basis in section 4?
2. Should the fixed forest on the bank be added to the frozen benchmark now (A3)?
3. Is a stack or forest worth packaging as a second predictor, knowing it brings an explainer to build?
4. Is a second untouched external hERG set to be locked? Every positive claim in the package waits on one.

## 7. Update, 2026-12-29: v6, v7 and the master ranking

A later handoff (training-server session of 2026-12-28/29) added v6 and v7, a rescue of v7 on internal CV and a master
discrimination table over v3 to v7 and the served checkpoints. It is read in
[../results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md](../results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md).
What changes in this document's conclusions, and what does not:

- Question 4 above is unchanged: no second untouched external hERG set has been locked, and nothing in v6 or v7 was
  confirmed on one. The rescued v7 configurations were chosen on the folds they are scored on.
- Section 2.2's reading stands: the best recipe is still the forest with a tabular head; the new neural v7 ties the
  forest on hERG CV (0.8396 against 0.8395) and the gain is in the blend (0.8531), which is exploratory.
- The master table now ranks the served checkpoints inside the same cohorts: `ChemBERTa-v1` is 114th of 139 on the hERG
  frozen test and 40th of 139 on the Tox21 frozen test. Ranks hold only inside a cohort.
