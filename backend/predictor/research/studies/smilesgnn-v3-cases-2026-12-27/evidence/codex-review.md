# Independent architecture review by Codex (2026-12-27)

Tool-reported run header: `codex-advise new`, model `gpt-6.1-terra`, reasoning effort xhigh, read-only sandbox; the reviewer
opened the repository files itself. Brief given to it: `docs/research/smilesgnn-v3-codex-brief-2026-12-27.md` (not in this
bundle; the numbers it contained are in `experiments-log-v2.md`). Text below is its final answer, unedited. Citations marked
`verified` by the reviewer were re-checked against arxiv.org by title and author (not content) before use; see CASES.md.

1. **Reading of the evidence**

The defensible conclusion is narrower than “from-scratch sequence and graph encoders add nothing at this data scale”: **these particular encoders, training settings and fusion methods show no reproducible benefit over the fingerprint model in the reported screens**. Tox21 even shows a sizeable decline when the views are combined. That is evidence against adopting the current complexity, not proof that learned graph or sequence representations have no useful signal.

The early epochs do not establish the cause. In particular, the brief’s generalization that both encoders fail to optimize within an epoch or two conflicts with the hERG log: graph-only’s **mean best epoch is 21.7**, while sequence-only’s is 0.7. Tox21 sequence-only averages 14.7. The brief’s table otherwise agrees with the reported S1–S3 summaries. The S4 figures are interim: the [experiment log](/home/minhquang/tox-agent/docs/research/smilesgnn-v2-experiments-2026-12-27.md) has not yet analyzed all folds, and the raw files currently contain an incomplete fifth-fold `sge_aug` run.

My first intervention would be **one controlled dropout change**: rerun `s`, `g` and `base` with encoder dropout 0.1 instead of 0.4, leaving the head dropout and all other settings unchanged. Use matched seeds and log training loss and validation AUROC each epoch. Better training fit and validation ranking would implicate underfitting or optimization under the present regularization; better training fit alone would suggest overfitting; no change would narrow, but not eliminate, optimization explanations. It cannot establish a universal architectural ceiling.

There are two comparison qualifications. The hERG/Tox21 forest in the study notes uses **train plus validation**, while neural models train on train alone. The CTS5 forest likewise uses train plus validation folds; neural models hold a fold out for early stopping. Also, CTS5’s pooled out-of-fold AUROC compares probabilities produced by different fold models, so fold-to-fold score scales affect it.

2. **Theory**

**Counts.** `verified`: [Xu et al.](https://arxiv.org/abs/1810.00826) analyze multiset aggregation and show that suitably constructed sum aggregation can distinguish multisets that mean or max cannot, under their stated assumptions. For example, mean and max both map `{a}` and `{a,a}` identically; a sum can retain multiplicity. Normalized attention has a similar limitation when identical inputs are duplicated. This does not mean every GAT loses every count: node features, neighborhood structure and readout can encode size indirectly.

`verified`: [ECFPs](https://pubmed.ncbi.nlm.nih.gov/20426451/) encode circular molecular environments. The repository’s count vector gives the learner an explicit, hashed count of such environments; collisions and limited radius mean it is not a complete molecular representation. A sum-readout GNN offers a related inductive bias, not automatic equivalence to ECFP or a guarantee of better generalization.

**Competition.** `verified`: [Wang et al.](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf) report that modalities can overfit at different rates and propose Gradient Blending; [Peng et al.](https://arxiv.org/abs/2203.15332) study dominant modalities and gradient modulation. These are candidate mechanisms here, not diagnoses: SMILES, graph and fingerprint are different encodings of largely the same molecule, and standalone graph weakness also matters. Auxiliary branch losses, separate training followed by late blending, or modality dropout are inexpensive tests; none guarantees a gain.

**Fusion.** The v1 code has one pooled query and one pooled key, so the attention weight is one and the query cannot change the attended value. Token-to-atom attention removes that algebraic degeneracy if it has multiple unmasked, distinguishable keys and query-dependent scores. It can still be ignored by the head, attend uniformly, or learn irrelevant associations. Check query perturbations, attention entropy and prediction changes, and compare against matched concatenation. Attention weights alone do not establish faithful chemical explanations.

**Negative transfer.** `verified`: [PCGrad](https://papers.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Review.html) targets conflicting task gradients by projection. In this harness, changing the training set, shared representations, task frequencies and validation objective can all affect joint scores. First run the queued matched-removal control; then try dataset-specific heads, balanced batches or limited sharing. Gradient surgery is a later experiment, not proof that conflict caused the observed decline.

**Small-data bias.** `verified`: [MoleculeNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC5868307/) reports that kernel and tree methods can be robust under data scarcity and uses scaffold splits to probe generalization. That is not a theorem that fingerprints always win under scaffold splitting. Here, their useful local chemical features are supplied before training; a learned model must acquire comparably transferable local structure from scarce labels or suitable pretraining, while also controlling variance.

3. **Five v3 cases**

The ranges below are **speculative absolute AUROC differences**, not results or confidence intervals. For Tox21 they mean macro AUROC; for ClinTox they mean pooled CTS5 AUROC. Each case uses masked binary cross-entropy unless stated otherwise.

**A. Count-aware graph.** Use a three-layer edge-aware GIN, node states `N × 96`, sum and mean graph readouts concatenated into `192`, then a small task head. This tests whether explicit multiplicity helps the weak graph branch. Expected change versus `g`: roughly **−0.02 to +0.05**. Falsify with the same GIN and mean-only readout under matched training; if sum does not improve validation across seeds, the count hypothesis has little support. Failure: sum scales with molecule size, and learned local features still lack ECFP’s useful bias.

**B. Pretrained graph plus fingerprint.** Use the queued Hu-style GIN, atom states `N × 300`, graph pooling to `300`, and ECFP `2048 → 128`; concatenate to `428 → head`. Compare frozen and modest fine-tuning rates. This targets inadequate learned chemistry; expected change versus `e`: **−0.02 to +0.04**, especially uncertain on hERG. Falsify with pretrained graph alone, `e` alone, and the identical `pe_rand` architecture. Failure: fine-tuning overfits or the pretrained view contributes nothing beyond ECFP.

For a clean pretraining claim, obtain the actual pretraining corpus and labels; standardize identities consistently and remove downstream validation/test parents, including salt, tautomer and stereochemical variants according to a declared conservative matching policy. For CTS5, exclude the entire CTS5 set from pretraining, or build separate filtered pretraining corpora for each fold. Audit both supervised and self-supervised stages. If the released checkpoint’s provenance or overlap cannot be audited, label it **overlap-unknown exploratory**, not leakage-free. Exclude target-assay labels and near-duplicate assay records as well.

**C. Separately trained residual blend.** Train `e` and the best graph encoder independently, producing one logit per task each; fit a regularized two-logit blend on out-of-fold training predictions, with a fixed or validation-selected weight and an option for zero graph weight. This tests competition without jointly suppressing either branch. Expected versus `e`: **−0.01 to +0.02**. Falsify by testing whether the locked blend improves paired validation predictions over `e` and over a simple probability average. Failure: errors are too correlated, or the blend overfits. Cross-fitting is essential; do not fit the blend on the final test.

**D. Auxiliary-supervised multimodal model.** Project `s: 96`, `g: 576 → 128` and `e: 128` to separate logits, and concatenate their features for a fused logit. Train with `L_fused + 0.25(L_s + L_g + L_e)`, optionally dropping one whole view per training example. This addresses branch starvation. Expected versus `e`: **−0.03 to +0.02**. Falsify with matched fused-only training and independently evaluated branch heads; if branches do not improve or fusion still loses to `e`, reject the mechanism. Failure: auxiliary objectives spend capacity on weak branches and hurt the strong one.

**E. ClinTox shrinkage transfer.** Use a leakage-audited pretrained graph embedding `300` plus ECFP `2048 → 128`, concatenate to `428`, freeze the graph encoder initially, and train a strongly regularized logistic or small `428 → 32 → 1` head. Use unweighted BCE first; choose any weighting on inner folds only. This targets the 59-positive regime by limiting trainable capacity. Expected versus the CTS5 forest: **−0.10 to +0.03**; the interval is deliberately wide. Falsify with a matched regularized ECFP-only head and forest under identical fold training data. Failure: the retained 59 positives are a selected subset, and the small validation folds make even a real effect hard to identify.

4. **Three to run**

First run **A**, because it tests a specific representational hypothesis with an inexpensive ablation. Run **B** with the random-initialization and fingerprint controls, because it tests whether external chemical information adds value. Run **C** using the best audited graph candidate, because it directly asks whether that candidate supplies complementary predictions without joint-training competition. Reserve time for the matched-removal S4 control and fair baseline reruns.

I would defer **D** until a standalone learned branch is competitive; otherwise it adds machinery to a weak input. I would defer **E** as a positive ClinTox claim unless a leakage-audited checkpoint and a credible validation plan are available. The proposed dropout diagnostic should precede architecture selection and can share runs with case A’s controls.

5. **Evaluation traps**

The biggest trap is repeated test exposure. Fresh seeds measure training variability; they **do not restore independence** after many configurations have been inspected on the same frozen test. Treat these results as exploratory and confirm a locked winner on a genuinely untouched external or temporal set. Predeclare one primary endpoint and comparison, a meaningful improvement threshold, and how multiple cases and datasets will be handled.

Match training data and tuning budget for forest, kernel, pretrained and neural baselines. Include a tuned fingerprint forest and a Tanimoto-kernel model. Report per-task Tox21 results and valid-label counts, not just the macro mean. Use paired bootstrap differences on the same molecules, retaining all task labels together; consider scaffold-group resampling and report its limitations with few groups. Seeds quantify optimization variability, not uncertainty over chemical populations.

For CTS5, report per-fold AUROCs and a prespecified within-fold aggregate alongside pooled out-of-fold AUROC. Calibration across fold models matters for the pooled score; molecule bootstrap intervals alone do not capture retraining or fold-assignment uncertainty. The fold construction uses labels to balance positives, and removing conflicting parents changes the target population. Describe both explicitly.

The harness builds its shared tokenizer from training molecules of **all** datasets before applying the joint leakage guard, even for single-dataset runs. Audit whether another dataset’s training molecules overlap a target validation/test set; this is unlabeled vocabulary exposure, distinct from supervised label leakage, but should be reported or removed. Also audit featurization failures and sequence truncation by split and label.

Finally, report AUPRC with prevalence, calibration slope/intercept and Brier score, and choose any threshold using validation data only. For applicability domain, show performance and coverage by nearest-training fingerprint similarity and scaffold novelty; abstention thresholds need independent validation.

6. **A defensible paper claim**

Yes: a careful **negative architecture and benchmark study** is defensible if it presents the degenerate fusion derivation, the ClinTox writing-style and parent-conflict audit, fair fingerprint baselines, and uncertainty without claiming that all sequence–graph fusion is useless. The contrast between raw and standardized ClinTox is particularly valuable, provided the selected population after conflict removal is made explicit.

For a positive architecture claim, the smallest convincing result would be one prespecified case that improves a strong, equally trained fingerprint baseline by a practically meaningful amount—say **at least 0.02 AUROC on a primary endpoint**—with a paired interval excluding zero on an untouched external set, no unacceptable loss on the other endpoints, and an ablation showing that the learned view causes the improvement. If it only matches the forest, a claim of **competitive prediction with a measured additional benefit**, such as validated explanation faithfulness or a useful accuracy–coverage tradeoff, would need direct evidence for that benefit. Matching alone does not justify the added complexity.
