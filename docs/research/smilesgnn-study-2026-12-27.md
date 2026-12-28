# SMILESGNN: theory, and application to the datasets ToxAgent holds

Written for the project owner and their advisor. Source paper: Nguyen et al.,
"SMILESGNN: Interpretable Clinical Toxicity Prediction via SMILES-Graph
Cross-Attention Fusion", arXiv 2609.28553v1 (23 Sep 2026), read in full (6 pages).
Study run on 2026-12-27 on this laptop (RTX 3050 6 GB), read-only with respect
to the product. This is part of the task list in
[../plans/paper-readiness-2026-12-27.md](../plans/paper-readiness-2026-12-27.md)
(item A1). Scripts: [`backend/predictor/research/studies/smilesgnn-2026-12-27/`](../../backend/predictor/research/studies/smilesgnn-2026-12-27/).
The `results/` folder there is git-ignored (`.gitignore:74`); the numbers below are the record.

## Findings in short

1. **The fusion block is not cross-attention in any operative sense.** Query,
   key and value are each one pooled vector per molecule, so the softmax runs
   over a single key and every attention weight is exactly 1. The output is an
   affine map of the graph vector and does not depend on the SMILES query.
   "Cross-attention versus concatenation" in the paper compares two forms of
   concatenation. 4.5% of the model's parameters (18,624 of 414,337) receive no
   gradient.
2. **No fusion variant helps.** On ClinTox a SMILES-only model matches or beats
   every fusion; on hERG (frozen test, n = 2,690) SMILES-only, graph-only,
   concatenation, the paper's fusion and a true token-to-atom cross-attention
   all land at 0.77 AUROC.
3. **ClinTox cannot show what the paper says it shows.** A logistic regression on
   character 1-3-grams of the SMILES string, with no chemistry, reaches AUROC
   0.998 on the paper's own scaffold split, above SMILESGNN (0.987) and the
   SMILES Transformer (0.995). The labels are confounded with how the molecules
   are written, and the test set has 10 positives.
4. **On the frozen hERG split an untuned ECFP4 random forest scores 0.868**,
   against 0.837 for the served ChemBERTa and 0.77 for every SMILESGNN variant
   trained here.
5. **The blocked ClinTox checkpoint is usable and its tokenizer is
   reconstructible.** Rebuilt from the cached DeepChem split, it reproduces the
   recorded test metrics to four decimals. That does not make the endpoint a
   toxicology model (finding 3).

## 1. The paper

Four claims carry the paper (its contributions 1 to 4):

| # | Claim | Evidence offered |
|---|---|---|
| C1 | A dual-pathway design allows GNNExplainer attribution of toxicophore-like substructures | Six highest-confidence ClinTox predictions, qualitative, SMILES embedding frozen; no faithfulness measure |
| C2 | AUC-ROC 0.987 ± 0.012 on ClinTox, above all graph baselines, higher minority-class F1 than the SMILES Transformer, with 0.4M parameters | Table I, 3 seeds, 148 test molecules |
| C3 | Under an identical backbone, cross-attention is competitive with concatenation while keeping a graph branch | ChemBERTa-2 + GATv2 concat 0.987 against SMILESGNN-PT 0.979 |
| C4 | SMILESGNN-PT generalises to a pretrained backbone; Tox21 mean AUC 0.750 | Table III, 3 seeds, 783 test molecules |

The paper is candid about its limits (qualitative explanations, small data, no
calibration or external validation). The points below go further than it does.

## 2. Theory

### 2.1 The fusion is degenerate

The paper (Section III-C) says the SMILES encoder is mean-pooled to
h_SMILES in R^96, the graph is Mean-Max pooled to h_graph in R^576 and projected
to 96, and "the SMILES representation serves as query, the projected graph as
key and value". The code (`research/legacy_backend/graph_models_hybrid.py`,
`_encode_fused`) does exactly that with
`nn.MultiheadAttention(q = smiles.unsqueeze(1), k = v = graph.unsqueeze(1))`.

With one key, `softmax(q k^T / sqrt(d)) = 1` for every query, so

    attended = W_o (W_v g + b_v) + b_o        and    fused = [ h_SMILES , attended ].

Checked numerically (`degenerate_attn.py`): attention weights have min = max = 1.0
over 8 molecules x 4 heads; changing the query changes the output by 0.0; the
output equals `out_proj(W_v g + b_v)` to 0.0; the effective linear map has rank
96 of 96. The same module keys are present in the trained checkpoint. With
autograd (`dead_params.py`): the gradients of W_q, W_k, b_q and b_k are exactly 0,
so 2 x 96 x 96 + 2 x 96 = 18,624 parameters never train (4.5% of the 414,337).

Consequences:

- "Cross-attention fuses the sequence and graph views" and "conditions sequence
  features on graph features" (Section III-C.3) do not hold: the SMILES vector
  never influences what is taken from the graph.
- C3 compares `concat(h_S, LN(W g))` to `concat(h_S, g)`. Both are concatenation,
  so "competitive" is the expected outcome and says nothing about attention.
- The SMILESGNN-PT description (ChemBERTa-2 mean-pool as query, projected graph
  as key/value) has the same structure.

What cross-attention would have to be: each SMILES token queries each atom of the
same molecule (an L x N attention matrix, masked), so the weights depend on both
modalities and can be read as a token-atom alignment. Section 4 tests that form.

### 2.2 What the explanation explains

GNNExplainer is run with the SMILES embedding frozen, so it optimises masks over
the graph pathway only. For f(s, G) = h([e(s), A(g(G))]) it answers "which parts
of G move the logit, given the fixed vector e(s)". That is the marginal role of
the graph branch, not a description of the model's decision. If the SMILES branch
carries the prediction, the graph masks describe the minor branch. The paper's own
Table II (SMILES-only 0.995, GATv2-only 0.819) and this study's ablation say it does.
No faithfulness test (deletion, sufficiency, random control) accompanies Figure 5.

### 2.3 Statistical resolution

ClinTox test = 148 molecules with **10 positives** (verified; 9 of the 10 have
`FDA_APPROVED = 0`). At that size a difference between 0.987 and 0.995 AUROC, or
between F1 0.906 and 0.896 (sd 0.04 and 0.05), is not distinguishable from zero.
The paper's text lists "142 of 148 agree", which means 6 disagreements, and
shows the 3 that favour SMILESGNN; the other 3 are not reported.

## 3. Data

### 3.1 Datasets present in ToxAgent

| Dataset | File | Rows | Task | Split in use | Note |
|---|---|---|---|---|---|
| ClinTox | `data/clintox.csv.gz` | 1,484 (1,480 parse) | CT_TOX, 112 positives (7.6%) | Scaffold 1,184 / 148 / 148 (reproduced; DeepChem cache `data/clintox-featurized`) | Not in the frozen manifests; endpoint blocked |
| Tox21 | `data/tox21.csv.gz` | 7,831 | 12 binary tasks, up to 30% missing | Frozen: 6,258 / 782 / 783 | 19 to 118 positives per task in the test set |
| hERG (Karim) | `data/herg_karim.tab` | 13,445 | Binary, 49.3% positive | Frozen (PyTDC scaffold): 9,411 / 1,344 / 2,690 | The ablation's test set is identical to the manifest (checked) |
| ChEMBL HQ bioactivity | `evals/bioactivity/` | 27 target-type tasks | **Regression** (pIC50 etc.), research branch, not served | Four frozen views | Not a SMILESGNN task as built: its heads are binary |

### 3.2 ClinTox labels are confounded with how molecules are written

All numbers are on the reproduced paper split unless stated (`clintox_probe.py`).

| Predictor | Test AUROC (95% bootstrap) |
|---|---|
| Logistic regression, 13 string/format features (length, components, charged atoms, stereo specified, brackets, ...) | 0.967 (0.929 to 0.993) |
| **Logistic regression, SMILES character 1-3-gram tf-idf** | **0.998 (0.989 to 1.000)**, AUPRC 0.977 |
| Random forest, ECFP4 | 0.793 (0.589 to 0.956) |
| Logistic regression, ECFP4 | 0.805 (0.660 to 0.939) |
| Paper: SMILES Transformer / SMILESGNN / DMPNN / ECFP MLP | 0.995 / 0.987 / 0.893 / 0.769 |

What drives it, over the whole file: non-toxic molecules carry on average 0.99
charged atoms against 0.07 for toxic ones; 12.5% of toxic molecules are
multi-component (salts or mixtures) and **none** of the non-toxic ones are;
94 of the 112 toxic molecules are `FDA_APPROVED = 0` and no molecule is both
non-approved and non-toxic. The two classes come from different sources written
in different conventions. Sequence models read that directly; fingerprints and
graphs, which see the atoms rather than the string, do much worse, which is the
pattern in the paper's Table I. There is no parent-compound leakage: 0 of the
148 test molecules share a salt-stripped, stereo-free parent with a training
molecule. This is a property of the data, not a split error.

### 3.3 Plain baselines on the frozen hERG and Tox21 splits

Single runs, default settings, no tuning, trained on every row outside the
frozen test set (hERG 10,755, Tox21 7,040) (`baseline_probe.py`):

| Dataset | ECFP4 random forest | SMILES char 1-3-gram LR | Served ChemBERTa | Paper |
|---|---|---|---|---|
| hERG AUROC | **0.868 (0.855 to 0.882)** | 0.802 (0.785 to 0.818) | 0.837 (0.821 to 0.851) | not run |
| Tox21 macro AUROC (12 tasks) | 0.739 | 0.731 | 0.759 | ECFP4 + XGBoost 0.706; ChemBERTa-2 0.752; SMILESGNN 0.720; -PT 0.750 |

The paper's fingerprint baseline (0.706) is weaker than a default random forest
on the same split (0.739).

## 4. Ablation of the fusion on ToxAgent's splits

`ablate.py`: the paper's architecture (hidden 96, 3 GATv2 layers, 2 Transformer
layers, jumping knowledge, Mean-Max pooling, dropout 0.4), AdamW 5e-4, up to 40
epochs, early stopping on validation AUROC (patience 8), 3 seeds (0, 1, 2),
test metrics at the best validation epoch. ClinTox: focal loss and balanced
sampler as in the paper. hERG: binary cross-entropy, batch 64. The ClinTox
tokenizer vocabulary is 69 tokens and the model has 414,337 parameters, matching
the paper's text.

Variants: `attn` (the paper's fusion); `concat`; `smiles_only` (graph vector
zeroed); `graph_only` (SMILES vector zeroed); `xattn` (every SMILES token queries
every atom, masked multi-head attention, 479,521 parameters including the
unused parent fusion block).

| Variant | ClinTox test AUROC (n = 148, 10 positives) | hERG test AUROC (n = 2,690) |
|---|---|---|
| `attn` (paper) | 0.997 ± 0.004 | 0.774 ± 0.010 |
| `concat` | 0.998 ± 0.002 | 0.772 ± 0.015 |
| `smiles_only` | **1.000 ± 0.000** | 0.773 ± 0.011 |
| `graph_only` | 0.630 ± 0.047 | 0.770 ± 0.002 |
| `xattn` (true cross-attention) | 1.000 ± 0.001 | 0.766 ± 0.005 |

Mean ± sd over 3 seeds. ClinTox AUPRC: `attn` 0.974, `concat` 0.975,
`smiles_only` 0.994, `graph_only` 0.178, `xattn` 0.994.

Reading:

- No fusion beats SMILES-only on ClinTox, and every variant is within one sd of
  every other on hERG. The graph branch contributes nothing measurable beyond the
  SMILES branch here, which is also what finding 3 predicts for ClinTox.
- Replacing the degenerate block by real token-atom attention changes nothing
  (hERG 0.766 against 0.774). C3's conclusion survives in a trivial sense: no
  fusion beats concatenation, and none beats not fusing.
- On hERG `graph_only` ties the others at 0.770. If graph-level explanations are
  wanted, a graph model alone costs no accuracy there.
- Every variant sits about 0.07 to 0.10 AUROC below the ECFP4 forest and the
  served ChemBERTa on hERG. These are untuned small models trained from scratch
  (the best validation epoch averaged 4 to 15); the result is about this configuration, not about the
  architecture's ceiling. The research checkpoints already in `.data/models/`
  (hERG 0.748 to 0.763) agree with it.

## 5. The blocked ClinTox checkpoint

`registry/models/clintox-smilesgnn-v1.yaml` blocks the endpoint because
`tokenizer.pkl` is missing and its identity was never recorded. `ckpt_check.py`
rebuilds the tokenizer from the cached DeepChem train split with the repository's
own `create_tokenizer_from_smiles` (vocabulary 69, the checkpoint's embedding is
69 x 96), loads `best_model.pt` with `strict=True`, and evaluates the cached test
split:

| | AUROC | AUPRC | accuracy | F1 |
|---|---|---|---|---|
| Rebuilt tokenizer | 0.9993 | 0.9909 | 0.9865 | 0.9091 |
| Recorded in `smilesgnn_model_metrics.txt` | 0.9993 | 0.9909 | 0.9865 | 0.9091 |

A different token order would scramble the embedding rows and the metrics would
not reproduce, so this is functional evidence that the vocabulary is the one the
checkpoint was trained with. SHA-256 of the ordered vocabulary (first 16 hex
characters): `8a3063de3a7c1012`. The registry's admission rule asks for hashes
from the training run, which do not exist; whether functional equivalence is
enough is the owner's decision. Separately, finding 3 argues against serving
this endpoint as a clinical toxicity predictor whatever its identity.

## 6. What this means

For the SMILESGNN paper (arXiv v1):

- Contribution 3 and the sentences that say the cross-attention couples or
  conditions the two views need to change; the implemented block is a
  concatenation with a projection.
- The ClinTox results cannot support claims about graph complementarity or about
  being competitive "with a strong SMILES Transformer": a character n-gram model
  matches them. A ClinTox claim needs a de-confounded version of the data first.
- The explanation claim needs a faithfulness measure and an acknowledgement that
  the SMILES branch is frozen.
- Add a tuned fingerprint baseline; the present one is weaker than a default
  random forest on Tox21.

For ToxAgent's predictor and paper: SMILESGNN is not a component worth
presenting. It is not served, it does not beat a plain baseline on any dataset
tested here, and its distinguishing feature does not do what it claims.
ChemBERTa (served) is itself below a random forest on hERG, which belongs in any
description of the predictor (items A3 and A6 of the task list).

## 7. Limits of this study

- Three seeds, no hyperparameter search, early stopping on a small number of
  epochs. Differences under about 0.02 AUROC between variants are not resolved.
- The probes and baselines are single untuned runs.
- The code audited is `research/legacy_backend/graph_models_hybrid.py`. The
  paper's text describes the same pooled-vector attention, so the degeneracy
  follows from the paper regardless of the code.
- ClinTox has 10 test positives: every ClinTox number here has a wide interval.
- Tox21 was not ablated (multi-task masked loss not wired into the harness).
- Not checked: the other "pending" models, calibration, or the paper's figures.
- `HybridDataset` pairs `smiles_list[idx]` with `pyg_dataset[idx]`, and
  `smiles_list_to_pyg_dataset` silently drops molecules it cannot featurise,
  which would misalign them. It did not trigger here (all 1,184 / 148 / 148 and
  9,411 / 1,344 / 2,690 molecules featurised), but is a latent risk.

## 8. Open items for the owner

1. Normalise ClinTox (neutralise charges, strip salts, standardise) and rerun the
   string-feature probe and the variants, to see whether any signal remains.
2. hERG: test whether a graph or hybrid model can reach the fingerprint baseline
   (ECFP concatenated into the head, pretrained graph initialisation, real
   tuning), with at least 5 seeds.
3. Tox21 ablation with the masked multi-task loss.
4. If graph-level explanation is wanted, evaluate it on the graph-only model with
   a faithfulness control (see task list B5).
5. Decide whether the ClinTox checkpoint is recorded as a research artifact with
   the reconstructed vocabulary hash.
6. Decide whether the paper receives a v2.

## Reproduction

From the repository root, with the `python3` environment that holds RDKit, torch,
PyG, DeepChem and PyTDC (the one used for the frozen benchmark):

```bash
S=backend/predictor/research/studies/smilesgnn-2026-12-27
python3 $S/degenerate_attn.py              # attention weights, query independence, rank
python3 $S/dead_params.py                  # zero gradients of W_q, W_k
python3 $S/clintox_probe.py                # ClinTox format artefacts and string baselines
python3 $S/baseline_probe.py               # ECFP4 forest and n-gram LR on frozen hERG / Tox21
python3 $S/ckpt_check.py                   # rebuilt tokenizer against the recorded metrics
python3 $S/ablate.py --dataset clintox --variants attn,concat,smiles_only,graph_only,xattn --out clintox.json
python3 $S/ablate.py --dataset herg    --variants attn,concat,smiles_only,graph_only,xattn --out herg.json
python3 $S/summ.py herg.json
```

The ablation takes about 20 minutes for hERG and 5 for ClinTox per set of four
variants on the laptop GPU. Run one process at a time.
