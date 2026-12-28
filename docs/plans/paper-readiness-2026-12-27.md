# Paper readiness: what has to be done before results go into a manuscript

Written for the project owner and their advisor. Started 2026-12-27 from an
investigation of the predictor, the explainer and the agent layer, read against
the writing handbook's chapter 5 (claim ladder, two gates). It is a task list
with the evidence behind each item, not a result. Update the status column and
the log at the bottom as work lands; do not rewrite history.

Branch at the time of writing: `bench/ladder-2026-12-24` (many uncommitted
changes; see the last section).

## Corrections to what was assumed

| Assumed | Found |
|---|---|
| The predictor is SMILESGNN | The served predictor is `herg-tox21-chemberta-v1` (ChemBERTa-77M-MTR, dual head). SMILESGNN is ClinTox only and blocked: `tokenizer.pkl` is missing (`registry/models/clintox-smilesgnn-v1.yaml`). Its hERG / Tox21 research variants live in `.data/models/` and are not served |
| The explainer is GNNExplainer on atoms and bonds | The served explainer is `grad_x_input_v2` on input embeddings of a character-level SMILES tokenizer. GNNExplainer exists only in `backend/predictor/research/legacy_backend/gnn_explainer.py` and has never produced a result (every item of `docs/results/bm1-explainer-benchmark-analysis.md` is unchecked) |
| The agent architecture is a novelty | Claim-level verification and release gates are an active area; the defensible differences are narrower and none is measured (see Track C) |

## Status

Legend: `todo`, `active`, `pending` (deliberately later), `done`.

### Track A: predictor

| # | Item | Status | Notes |
|---|---|---|---|
| A1 | SMILESGNN: theory from the source paper (arXiv 2609.28553), then application to the datasets ToxAgent holds | done (phase 1) | [smilesgnn-study-2026-12-27.md](../research/smilesgnn-study-2026-12-27.md). Fusion is degenerate (attention weights are exactly 1); no fusion variant helps on ClinTox or hERG; ClinTox is solved by a character n-gram model (AUROC 0.998); ECFP4 forest beats every SMILESGNN variant and the served model on hERG |
| A1a | ClinTox: normalise the data (neutralise, strip salts, standardise), rerun the string-feature probe and the variants | probes done; model runs in S1 | Probes: char n-gram 0.998 -> 0.912 (canonical) -> 0.870 (largest fragment) -> 0.619 (neutralise); toxic rows are never written in lowercase-aromatic style (0% vs 73.8%). Details: v2 experiments doc, section 2 |
| A1b | hERG: can a graph or hybrid model reach the ECFP4 forest (0.868)? ECFP in the head, pretrained graph init, real tuning, 5 seeds | in progress (S2 screen) | Owner decided 12-27: contribute SMILESGNN v2 that generalises over ClinTox, hERG and Tox21. Protocol and decision rules: docs/research/smilesgnn-v2-experiments-2026-12-27.md |
| A1c | Tox21 ablation of the fusion variants with the masked multi-task loss | in progress (S3 screen) | Masked multi-task loss is now in the v2 harness (v2lib.py) |
| A1d | Decide: record the ClinTox checkpoint with the reconstructed vocabulary hash (`8a3063de3a7c1012...`)? | todo, owner's call | Rebuilt tokenizer reproduces the recorded metrics to 4 decimals; the endpoint should still not be served as a clinical predictor (A7) |
| A1e | Decide whether the SMILESGNN paper gets a v2 (cross-attention wording, ClinTox claims, explanation faithfulness, fingerprint baseline) | todo, owner's call | |
| A2 | Re-evaluate every candidate model on the frozen manifests (`eval-split-v1.json`), 5 seeds, with intervals | pending | The ranking in `.data/models/dualhead_model_ranking.csv` mixes splits and single seeds; only hERG is verified to share one test set (n = 2,690, prevalence 0.4933) |
| A3 | Add a non-neural baseline to the frozen benchmark (ECFP + tree ensemble / kNN) | todo, raised in priority | The frozen benchmark has no baseline; B0-B2 exist only in the bioactivity branch. A1 found an untuned ECFP4 random forest at hERG AUROC 0.868 (0.855 to 0.882) against 0.837 for the served model, and Tox21 macro 0.739 against 0.759 |
| A4 | Calibration: hERG ECE 0.12 | pending | Fit on validation only |
| A5 | Compare against published numbers (TDC hERG_Karim, a Tox21 leaderboard) | pending | Not verified at all yet |
| A6 | Decide which model is presented (the served one ranks 6th of 10; ensembles reach hERG AUROC 0.869) | pending | Depends on A2 |
| A7 | Check the ClinTox AUROC of 0.9993 for leakage before it is ever quoted | done in A1 | Not leakage by parent compound (0 of 148 test parents in train); the labels are confounded with how molecules are written (charged atoms, salts, source). A character n-gram logistic regression reaches 0.998. The vocabulary is built from the training split, not the whole corpus (the earlier suspicion was wrong) |
| A8 | Audit the Tox21 label handling of the first SMILESGNN run | pending | `n_valid` is identical across tasks, which suggests missing labels were imputed as negatives (an inference, not yet checked). Low priority: that model is not served |
| A9 | Models other than SMILESGNN (MolFormer, PubChem RoBERTa, GIN, GATv2, AttentiveFP, GPS) | pending | Owner's decision: after A1 |
| A10 | SMILESGNN v3: new architecture cases, run on the owner's RTX 3090 | run 2026-12-27/28 (v3 to v5), results read 2026-12-28: [synthesis](../research/smilesgnn-v3-v5-handoff-synthesis-2026-12-28.md). No claim confirmed. The best recipe (`S_b1`: forest + MLP residual) has no sequence or graph branch; hERG 0.890, Tox21 0.781, ClinTox 0.807 (RF on MACCS); bundle notes: | `docs/research/smilesgnn-v3-architecture-proposals-2026-12-27.md` (cases Z, A to H, J), zip at `~/smilesgnn-v3-cases-2026-12-27.zip`, rebuild with `build_bundle.sh`. Independent review by Codex in `docs/research/smilesgnn-v3-codex-brief-2026-12-27.md` + bundle `evidence/codex-review.md`. Leakage status per case is stated; the released Hu weights are overlap-unknown. |
| A11 | SMILESGNN v6, v7 and the master discrimination ranking (server session of 2026-12-28/29) | results read 2026-12-29, exploratory: [report](../results/smilesgnn-v7-rescue-and-master-ranking-2026-12-29.md). On train-split scaffold CV the rescued v7 P1b ties the RF (hERG 0.8396 vs 0.8395) and the RF blend is ahead (0.8531 hERG, 0.8057 Tox21), but those configurations were chosen on the same folds; no frozen test or external hERG result exists for them, and `comparisons` has not run. Ranks are per cohort (the frozen-test leaders are maxima over 139 models on a test earlier versions used). The served `herg-tox21-chemberta-v1` is 114th of 139 on the hERG frozen test (0.8372) and 40th of 139 on Tox21 (0.7594). No served model changed. Data and checkpoints are in the research store, indexed in `backend/predictor/research/studies/smilesgnn-handoff-2026-12-29/left_out_of_git.json` |

### Track B: explainer

| # | Item | Status | Notes |
|---|---|---|---|
| B1 | Make Integrated Gradients the explanation method and re-measure | measured 2026-12-27; switch waits for the owner | Confirmed on molecules that did not choose the method ([explainer-token-faithfulness-2026-12-27.md](../research/explainer-token-faithfulness-2026-12-27.md)): paired gain in mask-occlusion Spearman +0.28 on hERG (n = 1000) and +0.11 to +0.21 on all twelve Tox21 tasks (n = 499), every registered rule met, IG about 0.4 s per request at 32 steps (128 steps close the completeness tail on the two tasks tried). One model, one tokenizer. Not applied: the default also lives in the control plane's measurement statement and OpenAPI snapshot, and the live site runs from this laptop. Magnitude (`importance`) does not improve consistently (NR-AhR -0.03) |
| B2 | Replace the deletion benchmark by a token-mask protocol with enough molecules | done 2026-12-27 (harness and first run) | `evals/xai/token_faithfulness.py`: every token testable, 1000 hERG and 499 Tox21 molecules, decision rules written before the runs. The old benchmark covers 28.3% of atoms and none aromatic; its 34 molecules only detect a win rate of 0.71 or more. Whether to retire `benchmark.py` is not decided |
| B3 | Chemistry ground truth: SMARTS structural-alert rationale set (the BM1 plan) | todo | Occlusion agreement is not chemical truth |
| B4 | Decide what to say about bonds | todo | 85.4% of bonds (770 of 902 on the 42-molecule panel) have no token, so a bond score is the mean of two atoms. Either drop bond-level claims or define a fragment-occlusion score |
| B5 | GNNExplainer on the graph models | pending | Only meaningful for a graph model that is also the predictor; otherwise it breaks the rule that a prediction and its explanation come from one model (I11) |
| B6 | Move the diagnostic scripts into the repository with tests | done 2026-12-27 | `backend/predictor/evals/xai/token_faithfulness.py` and `token_coverage.py`, 31 unit tests. `token_coverage.py` reproduces 770 of 902 bonds without a token of their own (85.4%), 28.3% of atoms deletable, 0 aromatic, and 0.713 as the smallest detectable win rate for n = 34 |

### Track C: agent and benchmarks

| # | Item | Status | Notes |
|---|---|---|---|
| C1 | Pick one registered hypothesis and a confirming set the repair has never seen | todo | Round 2 of Study 2 was a repair on its own cases |
| C2 | A non-circular set for the ladder (compounds with no measurement at prediction time, measured later) | todo | Study 1 is circular by construction |
| C3 | Expert or laboratory grading of the blind packet | todo | Every grade so far is a language model |
| C4 | More than one backbone | todo | Everything ran on `qwen/qwen4-35b-a3b` |
| C5 | A baseline stronger than the applicability check for Study 1 | todo | The check flagged 1 of 2,690 molecules. Use a similarity-to-train or ensemble-disagreement domain method |
| C6 | Recompute per-arm intervals clustered by case (Study 2 round 2) | done 2026-12-27 | [ladder-study2-case-clustered-intervals-2026-12-27.md](../research/ladder-study2-case-clustered-intervals-2026-12-27.md). Effective sample about 7 answers per product arm (ICC 0.72 to 0.80). The paired interval 0.00 to 0.39 is reproduced; the sign test counted by case is p = 0.50, not the report's 0.25 |
| C7 | Write the plan-B page and the claim-ladder placement (handbook 4.3.2, 5.5) | todo | |
| C8 | Literature check of the agent's claimed novelty | partly done 2026-12-27 | [agent-related-work-2026-12-27.md](../research/agent-related-work-2026-12-27.md). Ten papers opened, most only to the abstract or the first 40,000 characters. The release gate is not novel as a mechanism; the compound-level independent-evidence step found no match in a narrow search; the harness-sensitivity point is general, the release gate as the varied setting was not found. Not read: the weight-of-evidence guidance and the QSAR applicability-domain literature |

### Track D: reproducibility

| # | Item | Status | Notes |
|---|---|---|---|
| D1 | Commit and tag the exact product state behind each reported number | todo | Round 2 ran on `41457cd` plus uncommitted changes |
| D2 | Archive the benchmark records somewhere durable | todo | `.data/benchmarks/` is git-ignored and on one laptop |
| D3 | Archive or hash the raw PubChem / ChEMBL / openFDA responses behind Study 1 | todo | Not checked whether they are stored |
| D4 | Sync stale documents | todo | `docs/results/benchmark-metrics-guide-2026-12-25.md` still says Study 4 is running |

## Direction chosen so far

Do not present the predictor, the explainer and the agent as three
contributions. The strongest honest story today is a benchmark-and-protocol
paper (handbook framework BENCH, protocol-finding branch): small changes in
the release gate moved the ladder's measured effect from -25 to +17 points, more
than any effect of the ladder itself. The predictor and the explainer are the
test bed described in Methods. This stays provisional until Tracks A to C
change what can be claimed.

## Log

- 2026-12-27: list created. Explainer diagnostic run (scripts in the session
  scratchpad `xai/`). Owner asked to start Track A with SMILESGNN (A1) and to
  leave the other models pending (A9).
- 2026-12-27 (later): A1 phase 1 done. Paper read; fusion block shown
  degenerate; ablation (5 variants, 3 seeds) on ClinTox and the frozen hERG
  split; ClinTox string-artefact probe; plain baselines on frozen hERG and
  Tox21; blocked ClinTox checkpoint reproduced with a rebuilt tokenizer.
  Scripts in `backend/predictor/research/studies/smilesgnn-2026-12-27/`
  (results folder is git-ignored). New items A1a to A1e. B5 note: on hERG a
  graph-only model ties the fusion variants, so a graph-based explanation does
  not require the fusion.

## Uncommitted state at the time of writing

Modified: the ladder harness and studies, SciFact judges and product arm,
`standing.py`, `context.py`, `pubchem_assays.py`, the capability matrix, the
protocol and the results report. Untracked: `scifact_full.py`, `study4.py`,
`test_ladder_study4.py`, `agents_enhance.md`.

- 2026-12-27 (late): S4 joint training done (hERG -0.025, Tox21 -0.03, ClinTox CTS5 +0.04 for `e`); Codex architecture review obtained; v3 bundle (cases, baselines, pretraining pipeline, scripts) built and smoke-tested from an unzipped copy; S6 (pretrained GIN, laptop) and S4c control still running at the time of writing.
- 2026-12-27 (night): Explainer B1, B2, B6 done as evidence: token-level faithfulness harness and tests, hERG 1000 and Tox21 3 x 499 molecules, IG far ahead of `grad_x_input` on signed attribution, not on magnitude; served default NOT changed (control-plane statement, OpenAPI snapshot, live site). C6 done (case-clustered intervals; the sign test by case is p = 0.50). C8 partly done (ten papers opened, mostly abstracts; weight-of-evidence guidance not read). Predictor unit suite 296 passed.
- 2026-12-28: explainer extended to all twelve Tox21 tasks (every paired difference positive, lowest lower bound +0.091); more IG steps close the completeness tail without changing the result; `--ig-steps` added. Still not applied to the served default.
- 2026-12-28 (handoff): SMILESGNN v3 to v5 package read and cross-checked against raw predictions (A10). Reproduced the table's main rows; rebuilt the ClinTox RF independently (0.807, but the best of five forest seeds; mean 0.795). The A2b margin on Tox21 depends on which of two RF fits is the reference (+0.0103 or +0.0081). Served checkpoints on the 1714-molecule external hERG set: 0.625 to 0.629, with the fingerprint baselines and about 0.06 under `S_b1`. A3 (non-neural baseline in the frozen benchmark) is now the first predictor action. Questions for the owner are listed at the end of the synthesis.
