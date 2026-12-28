# Explainer: results so far and the work to put them into toxagent (2026-12-28)

Written for: whoever integrates a better token attribution into the served predictor
and the control plane (the owner, or a later session). It is a working handoff, not a
result report. The measurement protocol and full tables are in
[explainer-token-faithfulness-2026-12-27.md](../research/explainer-token-faithfulness-2026-12-27.md);
the loop rules and dated log are in
[explainer-agents-loop-2026-12-28.md](explainer-agents-loop-2026-12-28.md). This file
says what is established, what is not, and what has to change in the code.

**State on 2026-12-28:** nothing in served code, the control plane, the OpenAPI
snapshot or the frontend has been changed. The served default is still
`grad_x_input` (response method id `grad_x_input_v2`). The public stack is stopped
(containers `docker stop`ped 2026-12-25), so editing source in the working tree does
not change a live service. Deploying is the owner's step.

## 1. What is established, and at which level

| Claim | Level | Where |
|---|---|---|
| Integrated Gradients (IG) agrees with token occlusion much better than the served `grad_x_input`, on hERG and on all 12 Tox21 tasks | **Confirmed** on molecules not used to choose IG; rules registered before the run | section 2 |
| IG removal of its top-ranked tokens changes the logit far more than `grad_x_input` does | **Confirmed**, same sample | section 2 |
| Order of methods on the decision measure D: occlusion at the top, then Expected Gradients (EG), KernelSHAP and IG, then `grad_x_input` and SmoothGrad | **Development** only (validation molecules, one round) | section 3 |
| EG is better than IG | **Not established.** D favours it, but D is not independent of EG (section 3.2); independent measures show EG about equal to IG | section 3.2 |
| Any method is chemically right (finds the substructure that changes the label) | **Not measured.** Matched-pair code exists, not run on candidates | section 4 |
| A method reads the trained weights (sanity gate) | **Not run** on candidates, code and tests exist | section 4 |

Scope of every number below: **one model** (`herg-tox21-chemberta-v1`, ChemBERTa-77M-MTR
with a dual hERG and Tox21 head, character-level SMILES tokens), one tokenizer, the
frozen test or validation molecules, **no labels used** by the metric. Faithfulness to
the model is measured, not agreement with chemistry.

## 2. Confirmed: IG against the served method

Mean Spearman agreement with mask-occlusion, IG minus `grad_x_input`, on molecules
disjoint from the 191 on which IG was first chosen:

| Target | n | IG minus `grad_x_input` |
|---|---|---|
| hERG | 1000 | +0.280 [+0.269, +0.292] |
| 12 Tox21 tasks | 499 per task | +0.114 (SR-ARE) to +0.206 (SR-MMP); lowest lower bound +0.091 |

Agreement with attention-drop occlusion: gains +0.195 to +0.327. Removing the three
top-ranked tokens (mask) lowers the logit by 0.38 to 0.86 for IG and 0.15 to 0.35 for
`grad_x_input`. A random attribution scores about 0. Magnitude (`importance`) is mixed:
IG better on 5 tasks, tied on 6, NR-AhR lower by 0.030.

Reference points, **post hoc** (computed after seeing the results; for orientation
only): the ceiling, the agreement between mask and attention-drop occlusion, is +0.68
on hERG and +0.60 to +0.63 on Tox21 validation molecules. IG reaches about 0.68 of it
on hERG and 0.45 to 0.60 on Tox21. Per molecule, IG is below 0 on 0% of hERG molecules
and on 3 to 11% of Tox21 ones (`grad_x_input`: 15 to 22% on Tox21).

IG details that matter for porting: 32 steps leave 9 to 47% of molecules with a
completeness gap above 0.10; 128 steps close most of that tail (SR-ATAD5 55% to 16%,
NR-AR-LBD 37% to 6%) with unchanged faithfulness (99 molecules, 2 tasks only). IG with a
pad baseline is about the same as the zero baseline. Served-path latency for IG was a
median 0.36 s, maximum 0.71 s, against a 30 s budget (128 steps not timed).

## 3. Development: the candidate methods, round 1

Validation split, hERG 250 molecules and Tox21 200 molecules for each of NR-AR, SR-MMP,
NR-AhR; seed 20261229. `D` is the mean over k of the logit drop when removing the top-k
tokens minus the drop when removing the bottom-k tokens, by substituting random SMILES
tokens (3 draws, the same for every method). A random attribution scores 0 by
antisymmetry. `rho_mask` and `rho_attn` are the mean Spearman agreement with mask
occlusion and with attention-drop occlusion (they do not use random-token substitution).

| Method | hERG D | hERG rho_mask | hERG rho_attn | NR-AR D | NR-AhR D | SR-MMP D |
|---|---|---|---|---|---|---|
| `occ_mask` (mask occlusion) | 1.08 | 1.00 | +0.68 | 1.24 | 2.11 | 2.36 |
| `occ_attn` (attention-drop occlusion) | 1.07 | +0.68 | 1.00 | 1.10 | 1.87 | 2.25 |
| `eg64` (Expected Gradients, random-token baselines, 64 samples) | 0.98 | +0.46 | +0.43 | 1.07 | 1.95 | 2.27 |
| `kshap_mask` (KernelSHAP, 256 coalitions) | 0.76 | +0.43 | +0.36 | 0.89 | 1.61 | 2.24 |
| `ig32` | 0.79 | +0.46 | +0.40 | 0.67 | 1.01 | 1.76 |
| `ig128` | 0.79 | n/a here | n/a here | 0.66 | n/a | n/a |
| `sg_gxi` (SmoothGrad of gradient x input) | 0.22 | +0.18 | +0.06 | 0.24 | 0.38 | 0.54 |
| `gxi` (served `grad_x_input`) | 0.21 | +0.17 | +0.06 | 0.25 | 0.38 | 0.53 |
| `random` | 0.00 | | | 0.00 | 0.00 | 0.00 |

Cost per molecule and target: `ig32` 0.14 to 0.19 s, `eg64` 0.27 to 0.37 s, occlusion
0.06 to 0.29 s (harness timings, batched; not the served path).

### 3.1 What stands

* `grad_x_input` and SmoothGrad are at the bottom on every measure; IG, EG, KernelSHAP
  and occlusion are far above them. Replacing the served method is justified.
* More IG steps (128) and SmoothGrad change nothing.
* Occlusion leads D, and D is independent of it. It is slower at serving time and is not
  a gradient (no completeness property).

### 3.2 What does not stand: "EG beats IG"

Round 1 reported EG above IG by +0.19 (hERG), +0.40 (NR-AR), +0.94 (NR-AhR) and +0.51
(SR-MMP) on D. The harness draws EG baselines from the same token pool that D uses to
replace tokens (`rng.choice(substitute_ids)` in `attr_eg` and in
`compute_attributions`), so D can reward EG for resembling its own measuring stick. The
earlier statement that no candidate uses random-token substitution internally was
wrong for EG and has been corrected in the loop plan and in the harness docstring.
On the two agreement columns, which do not use that substitution, EG is about equal to
IG: hERG +0.46 / +0.40 (IG) against +0.46 / +0.43 (EG); NR-AR +0.36 / +0.28 against
+0.33 / +0.28; NR-AhR +0.26 / +0.29 against +0.30 / +0.34; SR-MMP +0.35 / +0.36 against
+0.38 / +0.43. Agreement with occlusion is not ground truth either, so this does not
show EG is not better; it shows the evidence for it is not independent. The registered
rule from now on is in the loop plan log (2026-12-28 correction): an EG variant is
credited with a margin over IG only if the margin also appears on the agreement columns
or on a second D that uses a perturbation EG does not (replacement by `<mask>`, to be
added before round 3).

### 3.3 Round 2: hERG read, Tox21 stopped part way

Candidates fixed in advance: `eg128`, `eg256`, `eg_perm64` (baselines are the molecule's
own tokens in random order, no outside list), and the z-score blends `occ_avg`, `occ_eg`,
`occ_egperm`; references `gxi`, `eg64`, `occ_mask`, `random`. The molecules and the seed
are the same as in round 1, **but the random-token draws are not**: per-molecule D for the
same method differs between the two runs by up to 0.85 to 1.8 logit (mean shift 0.004 to
0.011 for real methods; the `random` floor moved from 0.00 to -0.055, standard error 0.022).
Within one run every method shares the same draws, so comparisons inside a run are paired;
comparisons between rounds are not, and differences under about 0.05 in D are noise.

hERG, 250 validation molecules (`dev-round2-herg.rows.jsonl`, summary next to it):

| Method | D (95%) | D minus gxi (paired) | rho_mask | rho_attn | s per molecule |
|---|---|---|---|---|---|
| `occ_eg` (blend: mask occ, attn occ, `eg64`) | +1.219 (+1.157, +1.284) | +1.002 | circular | circular | 0.54 |
| `occ_egperm` (blend with `eg_perm64`) | +1.203 (+1.144, +1.266) | +0.986 | circular | circular | 0.54 |
| `occ_avg` (blend: mask occ, attn occ) | +1.141 (+1.080, +1.205) | +0.924 | circular | circular | 0.34 |
| `eg256` | +1.079 (+1.020, +1.143) | +0.862 | +0.518 | +0.497 | 0.82 |
| `occ_mask` | +1.068 (+1.008, +1.133) | +0.851 | 1.000 | +0.681 | 0.17 |
| `eg128` | +1.050 (+0.993, +1.111) | +0.833 | +0.497 | +0.477 | 0.41 |
| `eg64` | +0.988 (+0.928, +1.050) | +0.771 | +0.467 | +0.441 | 0.21 |
| `eg_perm64` | +0.984 (+0.933, +1.038) | +0.767 | +0.477 | +0.485 | 0.21 |
| `gxi` (served) | +0.217 (+0.164, +0.271) | | +0.173 | +0.061 | 0.01 |
| `random` | -0.055 (-0.100, -0.013) | -0.272 | -0.007 | -0.010 | 0.00 |

Read under the rule registered in the loop plan (2026-12-28 correction):

* The agreement columns of the blends contain the occlusions themselves and are not
  evidence; they are marked circular. Only D is read for blends.
* EG margin over IG32 on the independent columns, molecule by molecule (the same 250 molecules; these columns do not
  depend on the random draws; `read_rounds.py`): agreement with mask occlusion `eg64` -0.001 (-0.018 to +0.016),
  `eg128` +0.040 (+0.021 to +0.057), `eg256` +0.061 (+0.044 to +0.077); agreement with attention-drop occlusion
  `eg64` +0.033 (+0.015 to +0.051), `eg128` +0.077 (+0.060 to +0.095), `eg256` +0.097 (+0.081 to +0.115). So on hERG
  there is a margin for EG at 128 to 256 samples that does not rest on D; at 64 samples it is about zero on the mask
  column and small on the other. Part of the gain is the Monte Carlo noise shrinking with samples, not a better
  method; the cost is 0.41 to 0.82 s against about 0.17 s for IG32. (An earlier version of this note called `eg64`
  equal to IG on both columns; the paired reading shows +0.033 on the attention-drop column.)
* `eg_perm64` has baselines from the molecule's own tokens, not the pool D uses, yet it
  scores the same D as `eg64` (0.984 against 0.988) and equal or higher agreement. This
  argues that the alignment of `eg64` with D (section 3.2) is not what drives its D.
* `occ_avg` has no EG inside and both parts are independent of D: averaging the two
  occlusions gains +0.07 over `occ_mask` (1.141 against 1.068). The blends that add EG
  gain a further +0.08 and +0.06 on D; `occ_egperm` gains as much as `occ_eg`, so this is
  also not a pool artefact.
* Leader on hERG is the blend `occ_eg` at D 1.22 against 1.07 to 1.08 for `occ_mask`
  (about +13% relative), above the 3% rule, so a round 3 is warranted if the Tox21 read
  agrees. A blend costs three attributions (0.54 s) and the product has no ready
  contract for a blend of occlusion and EG; section 5 would have to define one.

**Tox21 round 2 was stopped by a machine shutdown** at 45 of 200 molecules (135 rows,
all valid JSON lines, in `dev-round2-tox21.rows.jsonl`). It was **not read**. The run
skips finished (molecule, task) pairs, so re-running the same command resumes it:

```
cd backend/predictor
export MODELS_ROOT=/home/minhquang/tox-agent/.data/models PYTHONPATH=src
SPL=research/studies/smilesgnn-v3-cases-2026-12-27/data/splits
nice -n 10 python evals/xai/explainer_search.py run --endpoint tox21 --tasks NR-AR,SR-MMP,NR-AhR \
  --split-csv $SPL/tox21_val.csv --n 200 \
  --methods gxi,eg64,occ_mask,random,eg128,eg256,eg_perm64,occ_avg,occ_eg,occ_egperm \
  --out evals/xai/token-results/dev-round2-tox21.rows.jsonl
python evals/xai/explainer_search.py summarise --rows evals/xai/token-results/dev-round2-tox21.rows.jsonl
```

About 12 minutes for the remaining 155 molecules at the earlier pace. The whole next stage (finish this, round 3 with
every scenario's candidates, the sanity gate) is scripted for the SSH machine in
[explainer-runbook-2026-12-28.md](explainer-runbook-2026-12-28.md), with the registered reading rules and the
scenarios for what to do if performance is poor.

## 4. Still to run before a method can be frozen

Rules fixed in the loop plan; summarised here.

1. **Sanity gate** (`explainer_search.py sanity`): re-run the leading candidates on a
   model with randomised weights (head, top, all layers). A method that still scores
   well is reading the input, not the model. Pass condition is in the loop plan.
2. **Freeze one method and confirm it** on test molecules in no earlier sample: hERG
   about 1435 remain; Tox21 only about 257 (after the 191 exploratory molecules, the
   1000 hERG and the 500 Tox21 of the IG confirmation are removed). Criteria are the
   ones registered in the loop plan, read on measures independent of the method.
3. **Matched molecular pairs** (`explainer_search.py pairs`, `matched_pairs.py`):
   single-cut acyclic bonds, opposite experimental labels; does the attribution
   localise on the changed fragment? hERG has 1066 opposite-label pairs with neither
   molecule in training (746 with both in test). Tox21 has 0 to 10 held-out pairs per
   task, so the Tox21 check must use trained molecules and say so.

## 5. Integration work list

Paths verified on 2026-12-28 (`toxpred` is the predictor package name).

### 5.1 Predictor

* `backend/predictor/src/toxpred/scientific/providers/herg_tox21_chemberta.py` around
  lines 235 to 340: `ATTRIBUTION_METHOD = "grad_x_input_v2"`; `attribute(...)` accepts
  `method` in `{"grad_x_input", "integrated_gradients"}` and `ig_steps` 8 to 256
  (default 32); response method id is `integrated_gradients_v1` for IG. Any new method
  (EG, occlusion) has to be implemented here. The harness versions are in
  `backend/predictor/evals/xai/explainer_search.py`: `attr_gxi`, `attr_ig`, `attr_eg`,
  `attr_eg_perm`, `attr_sg_gxi`, and the occlusion and KernelSHAP code inside
  `compute_attributions`. Port by calling the same functions or by a test that checks the
  provider output equals the harness output on fixed molecules (the batched IG matched
  the served IG to 1e-6; do the same).
* `backend/predictor/src/toxpred/api/schemas.py` lines 75 and 127: two request models
  with `method: Literal["grad_x_input", "integrated_gradients"] = "grad_x_input"`.
* `backend/predictor/src/toxpred/application/attribution.py` line 33 to 35 and
  `application/explain.py` line 48 to 50: default `method`. `explain.py` applies the
  token to atom alignment (`token_structure_align_v2`); re-check it for a signed,
  differently scaled score (occlusion is not zero-sum like a gradient method).
* Predictor tests that name the default: `tests/contract/test_explain_route.py`,
  `tests/contract/test_v1_api.py`, `tests/unit/test_explain_model_selection.py`,
  `tests/unit/test_explain_service.py`.
* Determinism: EG and SmoothGrad are stochastic. A served version must seed from the
  input (for example a hash of the canonical SMILES and the target) so the same request
  returns the same numbers; the old validation statement measures determinism and
  spelling invariance. Token-level methods depend on the SMILES spelling.

### 5.2 Control plane

* `backend/control/src/toxagent/domain/explainer_validation.py`: `SERVED_METHOD =
  "grad_x_input_v2"` (line 33) and the statement of "what has been measured" shown beside
  every attribution, in the schema of the old deletion benchmark (determinism, spelling
  invariance, wins against random, medians). `integrated_gradients_v1` is `not_measured`
  there, so the product would call the new method unvalidated. Recording the results
  above needs a token-level field in that schema; the old counts do not carry them.
* `backend/control/src/toxagent/predictor/contract_snapshot.json`: OpenAPI snapshot that
  carries the method enum and default; regenerate after the predictor schema change.
* Control tests that name the method: `tests/contract/test_predictor_client.py`,
  `tests/contract/test_predictor_contract.py`, `tests/e2e/test_session_api.py`,
  `tests/integration/test_answer_v2_prose_numbers.py`,
  `tests/integration/test_tool_runner.py`, `tests/support/predictor.py`,
  `tests/unit/test_explainer_readiness.py`, `tests/unit/test_explainer_validation.py`.
* `test_every_result_file_on_disk_is_represented` requires `backend/predictor/evals/xai/results/*.json`
  to hold only old-benchmark files. New outputs live in `evals/xai/token-results/`.

### 5.3 Documents and frontend

* `docs/reference/capability-matrix.{md,json}`: the explainer rows report the old
  deletion benchmark (for example `herg-tox21-chemberta-v1`, hERG, `grad_x_input_v2`,
  15 of 34 detectable wins, `not_better_than_random_control`, dated 2026-09-09). Both
  files carry uncommitted edits from the ladder work; edit with care. The new
  measurement is a different test and must be added beside the old one, not replace it.
* `docs/reference/model-card.md` line 9 names `grad_x_input_v2`.
* Frontend: `frontend/src/features/analysis/AttributionPanel.test.tsx` and
  `frontend/src/features/workbench/report/ReportBlock.test.tsx` name method strings.
  Check how the panel colours signed scores before a method with a different sign
  convention is shown. A push to `main` that touches `frontend/**` deploys the live site
  automatically, so the deploy is handed to the owner.

### 5.4 Which checkpoints

Registered attribution-capable checkpoints: `herg-tox21-chemberta-v1`, `-quick-v1`,
`-pubchem-v1`. `clintox-smilesgnn-v1` has no attribution provider and is skipped. All
numbers above are for the first only. Before rollout to the other two, re-run at least
the sanity gate and D on their own validation molecules; do not carry results over by
assumption. Check the tokenizer and head layout of each.

## 6. Acceptance checks for the port

1. Provider output equals the harness output on fixed molecules (tolerance 1e-6).
2. Same request, same numbers (determinism); canonical and non-canonical spelling
   behaviour recorded.
3. Latency on the served path under the 30 s budget, measured, per method.
4. The confirmation criteria (section 4, item 2) hold for the frozen method on the
   served path, not only in the harness.
5. The control-plane statement shows the new measurement and says it is one model, no
   labels, faithfulness not chemistry.

## 7. Decisions that belong to the owner

* Change the served default now to IG (confirmed, smaller change), or wait for the
  loop to freeze a method (larger, better, not yet confirmed).
* Whether to keep the old deletion benchmark and its `not_better_than_random_control`
  verdict visible next to the new measurement.
* Rollout to the other two checkpoints, and the deploy itself.
* Bond-level claims and the SMARTS ground truth (B3, B4 in the paper-readiness plan):
  the explainer is token-level; 770 of 902 bonds have no token of their own and 28.3%
  of atoms are deletable.

## 8. Reproducing and where things are

```
cd backend/predictor
export MODELS_ROOT=/home/minhquang/tox-agent/.data/models PYTHONPATH=src
SPL=research/studies/smilesgnn-v3-cases-2026-12-27/data/splits
nice -n 10 python evals/xai/explainer_search.py run --endpoint herg --split-csv $SPL/herg_val.csv --n 250 --out evals/xai/token-results/<name>.rows.jsonl
nice -n 10 python evals/xai/explainer_search.py run --endpoint tox21 --tasks NR-AR,SR-MMP,NR-AhR --split-csv $SPL/tox21_val.csv --n 200 --out ...
python evals/xai/explainer_search.py summarise --rows <name>.rows.jsonl
```

Tests: `backend/predictor/tests/unit/test_xai_token_faithfulness.py`,
`test_xai_token_coverage.py`, `test_xai_explainer_search.py`, `test_xai_matched_pairs.py`.
The laptop has about 4.9 GB RAM: one heavy process at a time, niced.

Results on disk: `backend/predictor/evals/xai/token-results/`
(`token-faithfulness-*` confirmation, `ceiling-v1-*`, `dev-round1-*`, `dev-round2-*`).

## 9. Log

* 2026-12-28: document written. Confirmed result (section 2), round 1 (section 3),
  correction that D is not independent of EG (3.2); round 2 hERG read, Tox21 round 2
  stopped at 45 of 200 molecules by a shutdown and not read (3.3); sections 4 to 6 not started.
