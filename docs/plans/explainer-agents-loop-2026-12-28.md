# Explainer, then agents: the improvement loop

Written for the project owner. Started 2026-12-28 from three goals the owner gave:
(1) research the explainer further for the binary (hERG) head and for Tox21 until
it performs well; (2) when it does, roll it out to every model checkpoint that can
carry it, skipping the ones that cannot; (3) loop until the explainer is stable,
then turn to the agents, see whether the architecture can be raised or more
measures added, and evaluate again. This file fixes what "performs well" and
"stable" mean **before** the loop starts, so the loop cannot move its own goalposts.
Update the status table and the log; do not rewrite earlier entries.

## How the goals are read

* "Binary" is read as the hERG head. ClinTox is also binary, but the only ClinTox
  model (SMILESGNN) is a blocked checkpoint with a different architecture and is
  out of scope here.
* "Every model checkpoint" is read as: every checkpoint **registered** in
  `backend/predictor/registry/models/` whose provider can carry token attribution
  (today: `herg-tox21-chemberta-v1`, `-quick-v1`, `-pubchem-v1`, all served by
  `herg_tox21_chemberta`). `clintox-smilesgnn-v1` has no attribution provider and is
  skipped. Unregistered checkpoints under `.data/models/` (MolFormer, ensembles,
  graph models) are used only as extra evidence that a result is not specific to one
  model; admitting them to the registry is a separate decision.
* Rollout means changing the code and tests in the working tree. It does not mean
  deploying: the public stack is stopped (containers `docker stop`ped on 2026-12-25)
  and bringing it back is the owner's step.

## What "performs well" means, and why it needs more than one number

An explainer tuned against one metric can win that metric by construction; the
cleanest example is that **occlusion itself scores 1.0 on agreement with
occlusion**. So the loop uses several measures, fixed here:

| Measure | What it asks | Used for |
|---|---|---|
| D (headline) | Remove the k most positive tokens and the k most negative tokens by substituting random SMILES tokens: does removing the top drop the logit more than removing the bottom? Logit units, k = 1 to 8, mean | Choosing between methods. The perturbation (random-token substitution) is independent of occlusion, KernelSHAP and the IG/gradient methods, but **not of the Expected Gradients variants whose baselines are random tokens** (`eg64`, `eg128`, `eg256`); see the 2026-12-28 correction in the log |
| Agreement | Spearman against mask occlusion and against attention-drop occlusion | Secondary; reported, never the deciding number. Circular for perturbation-based candidates |
| Ceiling | The two occlusion signals' agreement with each other, per target | Reference for the Spearman values |
| Sanity | The attribution of a model whose head and last layers are re-initialised must lose its agreement with the real model's behaviour | Gate: a method that survives this is not reading the model |
| Chemistry | Matched molecular pairs that differ at one site and have opposite experimental labels: does attribution fall on the differing fragment more than chance? | Reported for the final method; an external check, independent of the model's own perturbations |
| Cost | Seconds per request on this CPU | Gate |

## Loop rules

1. **Development and confirmation never share molecules.** Development uses the
   **validation** split of hERG and Tox21 (never used for any explainer result so
   far). Confirmation uses test molecules that were in no earlier explainer sample
   (the 191 exploratory molecules and the 1000 hERG / 500 Tox21 of the 2026-12-28
   confirmation are excluded). The confirmation set is touched once per frozen method.
2. **Candidates are fixed before a round runs**; a round may add candidates for the
   next one, never change the one under test.
3. **Stop** when, on the confirmation set, the chosen method (a) beats `grad_x_input`
   on D with a paired interval above 0 on every target, (b) passes the sanity gate,
   (c) costs at most 5 s per request, and (d) the Spearman values reach at least
   0.6 of the per-target ceiling, **or** after the fourth round, **or** when two
   consecutive rounds improve the development D by less than 3% relative. In the
   last two cases the best method so far is frozen and the shortfall is written down;
   it is not a failure to stop.
4. The 0.6 in (d) is a first guess made before the ceilings were measured and is
   revisited once, in writing, after they are (log entry), not afterwards.

## Agents phase (starts when the explainer loop stops)

Starting point is `agents_enhance.md`: scope the repair turn to the flagged claim
(one claim cost 23 tool calls, 5 model calls and 120,340 tokens), and add a lookup
route that reads a bound artifact instead of investigating. New evaluation of the
agent costs model calls, and the benchmark key was exhausted on 2026-12-25; its
remaining credit is checked before any run and a budget is requested from the owner
if it is insufficient. Recorded runs can be replayed without cost and will be used
first. The stop rule for this phase is written when it starts, with the same
discipline: measures first, then changes, then one confirmation.

## Status

| # | Item | Status |
|---|---|---|
| L1 | Per-target ceilings for all 13 heads | done |
| L2 | Candidate methods and the D metric, tested | done (round 2 blends and EG variants added, 25 unit tests) |
| L3 | Development rounds on validation molecules | round 1 done; round 2 hERG read, Tox21 round 2 stopped at 45 of 200 molecules (resume command in the integration handoff, 3.3) |
| L4 | Sanity gate | code and tests done, not yet run on the candidates |
| L5 | Confirmation of the frozen method | todo |
| L6 | Chemistry check (matched pairs) | code and tests done; 1066 held-out hERG pairs, Tox21 has almost none held out |
| L7 | Rollout to the registered checkpoints that can carry it | todo |
| L8 | Agents phase | not started |

## Log

- 2026-12-28: plan written. Registered: three attribution-capable checkpoints, one
  without a provider. Public stack stopped, so edits to served code do not change a
  live service.
- 2026-12-28: harness `evals/xai/explainer_search.py` built and tested (16 unit tests). Round 1 candidates, fixed before the run: `gxi`, `ig32`, `ig128`, `eg64` (expected gradients, 64 samples), `sg_gxi` (SmoothGrad of gradient x input, 32 copies), `occ_mask`, `occ_attn`, `kshap_mask` (KernelSHAP, 256 coalitions, `<mask>` replacement) and the `random` floor. Development molecules: validation split, hERG 250 and Tox21 200 (tasks NR-AR, SR-MMP, NR-AhR), seed 20261229. Decision measure D (random-token substitution). Not run in round 1: attention rollout (weak, needs eager attention) and layer-wise attribution (round 2 if gradient methods lead).
- 2026-12-28 (L1 done): per-target ceilings on 300 validation molecules per head (`evals/xai/token-results/ceiling-v1-*.json`): hERG +0.68; Tox21 +0.60 to +0.63 (NR-AR +0.62, NR-AhR +0.61, SR-MMP +0.63). IG measured on the confirmation sample sits at about 0.68 of the ceiling on hERG and 0.45 to 0.60 on Tox21, so the 0.6 bar of rule 3(d) is already met on hERG and not on most Tox21 tasks. **One revision of rule 3(d), written before any round-1 result is read:** the bar stays at 0.6, but the agreement is read only against the perturbation the method does not itself use (for `occ_mask` and `kshap_mask` the attention-drop reference; for `occ_attn` the mask reference; for gradient methods the mean of the two). Otherwise a perturbation method meets the bar by construction. No other change.


- 2026-12-28 (round 1 read): development molecules, hERG 250 and Tox21 200 x 3 tasks (validation split), measure D (random-token substitution), `random` floor at 0.00 on all four targets. Order identical everywhere: `occ_mask` ~ `occ_attn` ~ `eg64` above `kshap_mask` ~ `ig32` ~ `ig128`, far above `sg_gxi` ~ `gxi`. D on hERG: occ_mask 1.08, occ_attn 1.07, eg64 0.98, ig32 0.79, ig128 0.79, kshap_mask 0.76, sg_gxi 0.22, gxi 0.21, random 0.00; Tox21 NR-AR 1.24 / 1.10 / 1.07 / 0.67 / 0.66 / 0.90 / 0.24 / 0.25 / 0.00 (same method order). Expected gradients (random-token baselines) beat Integrated Gradients by +0.19 (hERG), +0.40 (NR-AR), +0.94 (NR-AhR), +0.51 (SR-MMP), at 0.27 to 0.37 s against 0.14 to 0.19 s. More IG steps (128) change nothing. SmoothGrad changes nothing. KernelSHAP with 256 coalitions is below plain occlusion (probably too few coalitions for about 50 tokens; not tested). Round 2 candidates (fixed before reading round 1 on Tox21, after reading it on hERG): `eg128`, `eg256`, `eg_perm64` (baselines are the molecule's own tokens in random order, no outside token list), `occ_avg`, `occ_eg`, `occ_egperm` (z-scored blends).

- 2026-12-28 (correction, written before round 2 was read; round 2 on validation molecules was running, 130 of 250 hERG molecules done): the statement that random-token substitution is "a perturbation no candidate uses internally" was wrong for the Expected Gradients variants, whose baselines are drawn from the same token pool (`rng.choice(substitute_ids)`) that D uses to replace tokens. D therefore may reward `eg64`, `eg128` and `eg256` for resembling the measuring stick. Cross-check on the round 1 rows with the two agreement columns, which do not use random-token substitution (mean Spearman against mask occlusion / attention-drop occlusion, IG32 against EG64): hERG +0.46 / +0.40 against +0.46 / +0.43; Tox21 NR-AR +0.36 / +0.28 against +0.33 / +0.28; NR-AhR +0.26 / +0.29 against +0.30 / +0.34; SR-MMP +0.35 / +0.36 against +0.38 / +0.43. So on measures independent of EG's baselines, EG is about equal to IG, while D gave EG +0.19 (hERG), +0.40, +0.94 and +0.51 (the three Tox21 tasks). What stands: occlusion at the top by D (independent of it); IG, EG and KernelSHAP above `grad_x_input` and SmoothGrad on every measure (for example mask agreement +0.46 against +0.17 on hERG). What is not established: that EG beats IG. **Registered change for reading round 2 and later:** an EG variant is credited with a margin over IG only if it also shows it on the agreement columns (reading `rho_attn` for all, `rho_mask` for non-masking methods), or on a second D computed with a perturbation EG does not use (to be added before round 3: replacing by `<mask>`, which is independent of EG, IG and attention occlusion but not of `occ_mask` or KernelSHAP, so those are read on the other perturbation). `eg_perm64` (baselines are the molecule's own tokens permuted) is also a token swap, so it gets the same treatment. The round 2 rows were produced before this entry and are read under it.
- 2026-12-28 (round 2 hERG read; the machine was shut down during Tox21): hERG, 250 validation molecules, D: `occ_eg` +1.219, `occ_egperm` +1.203, `occ_avg` +1.141, `eg256` +1.079, `occ_mask` +1.068, `eg128` +1.050, `eg64` +0.988, `eg_perm64` +0.984, `gxi` +0.217, `random` -0.055. On the agreement columns that do not use random-token substitution: `eg64` equal to IG32, `eg128` slightly above, `eg256` above (rho_attn +0.50 against +0.40); `eg_perm64` scores the same D as `eg64` with baselines outside D's pool, which argues against alignment as the driver. `occ_avg` (no EG inside) gains +0.07 over `occ_mask`. Leader `occ_eg`, about +13% over `occ_mask`, so a round 3 is warranted if Tox21 agrees. **Measurement note:** the same molecules and seed do not give the same random-token draws in two runs with different method lists (per-molecule D differs by up to 0.85 to 1.8 logit; the `random` floor was 0.00 in round 1 and -0.055, SE 0.022, in round 2); compare methods inside a run only, and treat differences under about 0.05 as noise. Tox21 round 2: 135 of 600 rows written, not read; resumable.
- 2026-12-28 (SSH package): the next stages are packaged for the owner's SSH machine in a zip (code, the three registered checkpoints, splits, all results, scripts) with [explainer-runbook-2026-12-28.md](explainer-runbook-2026-12-28.md). Registered there before any run: round 3 is **every scenario's candidates in one run** (`occ_avg`, `occ_span2`, `occ_span3`, `occ_span`, `occ_all`, `occ_ig`, `eg256`, `eg512`, `eg_perm256`, `occ_eg256`, `kshap512`, `kshap1024`, with `gxi`, `ig128`, `occ_mask`, `occ_attn`, `random`); a credit rule (a method beats another only on a measure that does not favour it; ties under 0.05 go to the cheaper deterministic method); a second D (`D_mask`, replacement by `<mask>`); the confirmation clause for blends that contain both occlusions; numeric sanity thresholds (scope `all` at most null + 0.20, scope `head` at most 0.80); a fallback to `ig128` if confirmation fails; hERG confirmation uses 1000 of the 1467 untouched molecules and keeps 467 in reserve. Code added to the harness: parametric method names (`eg<N>`, `eg_perm<N>`, `ig<N>`, `kshap<N>`, `occ_span<W>`), window occlusion, stable random streams (`--stable-draws`), shards and merge, `selfcheck`, `read_rounds.py`, `make_confirm_pool.py`. Legacy mode reproduces the earlier rows exactly (572 values, worst difference 0). Paired reading of hERG round 2 against round 1 on the draw-free columns: EG256 above IG32 by +0.061 (mask) and +0.097 (attention-drop), both intervals above 0; EG64 about zero on the mask column.

