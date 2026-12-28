# SMILESGNN v3: architecture cases to test (theory, hypotheses, falsifiers)

Written 2026-12-27. Read `PROTOCOL.md` for how results must be judged and `README.md` for how to run. Everything here is
a **hypothesis to be tested**, not a result. Numbers quoted as "evidence" come from the laptop study (`evidence/`).

## 0. What the evidence says, and what it leaves open

| Observation (laptop, RTX 3050, 3 seeds, frozen scaffold splits) | Source |
|---|---|
| v1 "cross-attention" is degenerate (softmax over one key); concat, sequence-only and graph-only score the same | `evidence/smilesgnn-study.md` |
| ClinTox raw labels are predictable from SMILES writing style; after standardisation every probe is near chance | `evidence/experiments-log-v2.md` section 2 |
| An MLP on ECFP4 counts (`e`) matches or beats every from-scratch sequence/graph/multi-view model: hERG 0.863 vs 0.77 (`base`), Tox21 0.730 vs 0.707, CTS5 0.602 vs 0.492 | S1 to S3 |
| Adding sequence+graph on top of ECFP gives no gain on hERG (0.867 vs 0.863) and hurts on Tox21 (0.699) and CTS5 (0.523) | S2, S3, S1 |
| Joint training (hERG + Tox21 + ClinTox, leakage-guarded) lowers hERG by 0.025 and Tox21 by 0.03, raises CTS5 by 0.04 (`e`) | S4 |
| The released pretrained Hu GIN alone reaches hERG 0.852 (from-scratch GATv2 `g`: 0.765) and **Tox21 0.776** (`e` 0.730, ChemBERTa 0.759); adding ECFP gives hERG 0.865 (= `e` and = the random-init control 0.863) but lowers Tox21 to 0.734. Overlap-unknown | S6, hERG and Tox21 parts |
| Frozen pretrained-GIN embedding + logistic regression: CTS5 0.732; same net random-init: 0.639; ECFP logistic regression 0.635; ECFP forest 0.714 | one exploratory run, `sgnn3.shrink_clintox` |
| Fair forest baselines on CTS5 (train only): RF 0.703, ExtraTrees 0.708, Tanimoto-SVM 0.674, 5-NN 0.640; with train+val: RF 0.708 | `sgnn3.baselines` smoke run |

**Caveats that apply to every case.** (1) The forest baselines in the laptop study saw train+val while the neural models
saw train only, so gaps to the forest are slightly overstated; `sgnn3.baselines` reruns both. (2) The released Hu weights
were pretrained with supervised bioassay labels (Hu et al., arXiv 1905.12265): any result using them is
`overlap-unknown`, and hERG in particular may be label-contaminated. Only case G is leakage-controlled.
(3) Repeated use of the same frozen test sets across many cases inflates the best result; see `PROTOCOL.md`.
(4) An independent review (Codex, `evidence/codex-review.md`) judged that the laptop evidence supports "these encoders,
trained this way, show no reproducible benefit over the fingerprint model", not "learned encoders carry no signal".

## 1. Theory used (verified = the paper exists and the title/authors were checked on arxiv.org; the stated content is
the claim of the paper, not re-derived here)

* **Counts and aggregation.** Xu et al., "How Powerful are Graph Neural Networks?" (arXiv 1810.00826, verified): with
  sum aggregation a message-passing network can be as discriminative as the 1-WL test and is injective on multisets; mean
  and max are not (they map {a} and {a,a} to the same value). Softmax-normalised attention (GATv2) is a convex combination,
  i.e. mean-like. ECFP count vectors are exactly a histogram of neighbourhood environments, so a sum-aggregating,
  sum-reading network has the right inductive bias to express them, while GATv2 with mean+max pooling (v1) has not. Corso et
  al., "Principal Neighbourhood Aggregation" (arXiv 2004.05718, verified) argue that combining several aggregators helps.
* **Modality competition.** Wu et al. (arXiv 2202.05306, verified), Huang et al. (arXiv 2203.12221, verified) and Peng et al.
  (arXiv 2203.15332, verified) describe multimodal networks that rely on the quickest-learning modality and under-fit the
  others; Wang et al. (arXiv 1905.12681, verified) propose Gradient Blending (per-modality losses with weights). Remedies
  such as per-view auxiliary losses and view dropout are heuristics from this line of work, not guarantees. Here ECFP is the
  fast modality and the learned encoders are the slow ones, which matches sge < e on Tox21 and CTS5.
* **Non-degenerate fusion.** Attention is informative only if the query depends on one modality and there are several
  distinguishable keys from the other: token-to-atom attention fixes the algebra (tested in v2: no gain). Fine-grained
  alignment of SMILES tokens to graph nodes is prior art (UniMAP arXiv 2310.14216 and MolFusion arXiv 2406.18020, both
  verified to exist; MolPROP, mapping heavy-atom tokens to graph nodes, is an unverified lead from a search snippet); it is
  not proposed again here.
* **Negative transfer.** Yu et al., "Gradient Surgery for Multi-Task Learning" (PCGrad, arXiv 2001.06782, verified):
  project each task gradient off the others it conflicts with.
* **Pretraining on fingerprints.** Money-Kyrle et al., "On Improving Graph Neural Networks for QSAR by Pre-training on
  Extended-Connectivity Fingerprints" (arXiv 2605.10722, verified to exist; I read only the first lines of the abstract).
  Case G is a leakage-controlled version of that idea; its reported results were not checked.
* **Optimisation of small post-LN Transformers.** Xiong et al., "On Layer Normalization in the Transformer Architecture"
  (arXiv 2002.04745, verified): post-LN Transformers need learning-rate warm-up; PyTorch's `TransformerEncoderLayer` is
  post-LN by default and the v1/v2 sequence encoder uses it with no warm-up or schedule. This is a plausible reason for its
  validation optimum at epoch 0 to 2 on hERG (hypothesis Z2, not a finding).

## 2. Cases

Each entry: config names (`sgnn3/cases.py`), what changes, why, hypothesis, controls that can falsify it, failure mode.
Effect-size ranges are **speculative absolute AUROC changes**, written before any run on the new machine.

### Z. Diagnostics: is the weak encoder just under-trained? (run first)
* Configs: `Z1_{s,g,sg}_d01` (encoder dropout 0.4 to 0.1), `Z2_{s,g,sg}_sched` (cosine schedule with 200-step warm-up and
  EMA weights 0.99, 40 epochs). References: `s`, `g`, `base`, `e`.
* Why: the review pointed out that "adds nothing" can be an optimisation artefact; the sequence branch stops at epoch about 1
  on hERG, the graph branch trains for about 22 epochs.
* Hypothesis: if Z1 or Z2 lifts `s` or `g` clearly (more than +0.03 on hERG) the v2 conclusion about from-scratch encoders
  is partly an artefact and cases A, D deserve more weight; if not, it stands. Expected: +0.00 to +0.04.
* Falsifier: no change in validation across 3 seeds. Failure mode: a fix that helps training loss but not validation.

### A. Count-aware graph encoder
* Configs: `A_n` (GINE, sum aggregation, sum+mean readout), `A_m` (same net, mean readout only: the control), `A_ne`, `A_me`
  (each plus the ECFP view).
* Modules: node embedding 25 to 96, 3 x GINEConv(MLP 96-192-96, edge features 17 to 96), LayerNorm, residual, jumping
  knowledge (cat, 288), readout sum (batch-normalised) concatenated with mean: 576.
* Hypothesis: `A_n` > `A_m` by at least 0.02 on hERG if counts matter, and `A_n` >= `g` (GATv2). Expected `A_n` vs `g`:
  -0.02 to +0.05. With ECFP added (`A_ne`) the gain over `e` is expected to be small (-0.01 to +0.01).
* Failure modes: sum readout scales with molecule size; local features still lack ECFP's bias; no gain over `e`.

### B. Pretrained graph (Hu et al. GIN) with controls
* Configs: `B_p` (pretrained, alone), `B_pe` (+ECFP), `B_r`, `B_re` (random-init controls, same architecture),
  `B_pe_lr01` (backbone learning rate x0.1), `B_pe_frozen` (backbone frozen).
* Why: laptop S6 on hERG: `p` alone 0.852 vs `g` 0.765, so pretrained features carry signal that from-scratch GATv2 does not,
  but with ECFP the pretrained view equals the random-init control.
* Hypothesis (revised after the laptop's S6 Tox21 result, so not pre-registered): the pretrained view alone (`B_p`) beats `e`
  on Tox21 (laptop: 0.776 vs 0.730) and CTS5, and adding the ECFP view lowers it (0.734) because the fast ECFP branch
  dominates; `D_pe_anchor` tests whether the anchored gate avoids that loss. Not expected on hERG (0.852 vs 0.863).
  Expected `B_p` vs `e` on Tox21: +0.02 to +0.06, partly or wholly attributable to label overlap (see status below).
* **Leakage status: overlap-unknown.** Supervised bioassay labels in pretraining; do not report as leakage-free.

### C. Late blend of independently trained models (offline, `sgnn3.blend`)
* Pairs to try: `e` with `A_n`, `e` with `B_p`, `e` with `H_c`, `F_b` with `B_p`; logit mean and a validation-fitted two-weight
  blend. No joint training, hence no modality competition. A stricter cross-fitted blend is described in `PROTOCOL.md`.
* Hypothesis: gain over the better single model of +0.005 to +0.02 if the errors are not too correlated; zero if one model
  dominates. Falsifier: simple mean not better than the best single model. Failure: validation-fit overfits (it has few
  parameters, but few validation positives on ClinTox).
* An untested extension that is probably the best practical ensemble: blend a neural case with the tuned forest from
  `sgnn3.baselines` (not wired: baseline predictions are not saved with validation probabilities).

### D. Multi-view with per-view auxiliary losses, view dropout and an ECFP-anchored gate
* Configs: `D_sge_aux` (fused head + 0.25 x per-view auxiliary heads, each non-anchor view blanked with p = 0.3),
  `D_sge_anchor` (logit = anchor head(ECFP) + sigmoid(gate) x head(other views), gate initialised at 0.12, plus the same
  auxiliary and view-dropout terms), `D_ne_anchor`, `D_pe_anchor`.
* Why: sge < e on Tox21 and CTS5. The anchored form is boosting-like: extra views can only add to a model that already
  matches `e`, and the gate lets the optimiser shut them off.
* Hypothesis: D_sge_anchor >= e on all three datasets (never clearly below), and above it by 0 to +0.02 somewhere.
  Falsifier: D_sge_anchor still below `e` on Tox21 (then the extra views are net-negative at this data scale, a clean
  negative result). Failure mode: auxiliary losses spend capacity on weak branches.

### E. Low-capacity ClinTox head on frozen embeddings (`sgnn3.shrink_clintox`)
* Frozen graph embedding (300) and/or ECFP, standardised, L2 logistic regression with C chosen on the fold's validation split.
* Why: about 40 training positives per fold; capacity is the enemy. The exploratory run gave 0.732 (released weights) against
  0.639 (random init) and ECFP-LR 0.635.
* Hypothesis: with the decontaminated encoder of case G (`--emb q`) the CTS5 pooled AUROC is at least the forest's 0.70.
  Falsifier: `--emb q` at or below the random-init control. **Leakage status of `--emb p`: overlap-unknown.**

### F. A stronger fingerprint anchor: multi-fingerprint bank plus RDKit descriptors
* Configs: `F_b` (ECFP6 counts, FCFP4 counts, atom-pair counts, MACCS: 4,263 dims, plus about 210 quantile-normalised RDKit
  2D descriptors fitted on the training rows only, MLP 512 to 128), `F_be`, `F_bne` (anchored, with the count-aware graph).
* Why: the cheapest way to raise the bar that every learned view has to clear; descriptors add global physicochemical
  information (lipophilicity, polar surface, basic centres) that local substructures only encode indirectly. A hERG study
  found descriptor-based models strong under scaffold splits (RSC Adv. 2022, d1ra07956e; an unverified lead from a search
  snippet, not read).
* Hypothesis: `F_b` > `e` by +0.00 to +0.03 on hERG, about 0 on Tox21 and CTS5. Falsifier: `F_b` <= `e` on hERG.

### G. Leakage-controlled pretraining: graph encoder taught to reproduce ECFP counts
* Pipeline: `python -m sgnn3.pretrain_ecfp --corpus data/corpus/zinc250k.csv --out ckpt/hu_ecfp.pt` (see `README.md` for the
  download). Removes corpus molecules whose standardised parent or ECFP4 near-duplicate (Tanimoto >= 0.8) matches any
  hERG/Tox21 validation or test molecule or any ClinTox molecule; no labels used; `ckpt/hu_ecfp.pt.report.json` records the
  counts. Then `G_q`, `G_qe`, `G_qe_anchor` fine-tune it; `python -m sgnn3.shrink_clintox --emb q --pt ckpt/hu_ecfp.pt`.
* Why: this is the only pretraining route whose leakage can be audited, and ECFP counts are the target the evidence says is
  most useful. Training the encoder to predict them on 10^5 to 10^6 unlabelled molecules lets it represent the same
  substructure histogram and go beyond hashing collisions and a fixed radius.
* Hypothesis: `G_qe` > `B_re` (random init) and `G_qe` >= `e`; expected vs `e`: -0.02 to +0.03. If `G_q` alone approaches 0.85
  on hERG without ECFP input, the encoder has learned the fingerprint information; that alone is a result.
* Failure modes: encoder reproduces ECFP but adds nothing beyond it; corpus domain (ZINC drug-like) differs from Tox21.
  Larger corpora (ChEMBL, see README) are the obvious scale-up; repeat the decontamination for each.

### H. Frozen chemical language model embedding as a view (`sgnn3.embed_ext`)
* Configs: `H_c`, `H_ce`, `H_cne` (anchored). Embedding from ChemBERTa-77M-MTR by default (what the product serves).
* Why: the served ChemBERTa dual head is the best single model on Tox21 here (0.759); as a frozen view it can be combined
  with ECFP without fine-tuning cost. Hypothesis: `H_ce` > `e` on Tox21 by +0.00 to +0.04.
* **Leakage status: overlap-unknown** (public pretraining corpus).

### J. Joint training with gradient surgery (run with `--datasets herg,tox21,clintox`)
* Configs: `J_e_pcgrad`, `J_pe_pcgrad` versus plain joint `e`, and the control for the laptop's S4: single-dataset training on
  the guard-filtered rows (`--guard_against herg,tox21,clintox`).
* Why: S4 lowered hERG and Tox21 and raised ClinTox. The laptop control S4c (fold 0, 3 seeds) split the loss: on hERG it is
  task interference (guarded single-dataset 0.862 vs joint 0.841, `e`), on Tox21 for `e` it is lost data (guarded single 0.709 vs
  joint 0.712), for the larger `sge_aug` there is about 0.02 of interference on both. PCGrad targets the interference.
* Hypothesis: PCGrad recovers at least half of the hERG gap (0.862 to 0.841) while keeping the ClinTox gain (+0.04). Falsifier:
  joint-PCGrad hERG no better than plain joint. Rerun the guarded single-dataset control on all folds (`06_joint.sh`) because
  the laptop control used fold 0 only.

## 3. Not proposed, and why

* Token-to-atom cross-attention again (null result twice in v2; the idea is prior art).
* Cross-view contrastive pretraining and 3D conformer models: plausible, but need corpus and engineering beyond this bundle;
  cases G and H cover the external-knowledge question first.
* Per-task hyper-parameter search across all cases: the multiplicity problem in `PROTOCOL.md` grows faster than the benefit.

## 4. Suggested order and the three I would run if time is short

Z (decides how much to believe the null results) -> baselines (fair yardstick) -> A and F (cheap, clean) -> D -> G (the one
leakage-controlled external-knowledge route) -> B, E, H as an explicitly exploratory block -> J -> C offline blends.
With only three slots: **Z, G, and A/D together with the tuned baselines**. The independent review chose A, B (with
controls) and C; the difference is that I rank the leakage-controlled G above the overlap-unknown B.
