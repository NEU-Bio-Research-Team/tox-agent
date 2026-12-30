# Explainer: token-level faithfulness of the served attributions

Written for the project owner and their advisor. Items B1, B2 and B6 of
`docs/plans/paper-readiness-2026-12-27.md`. The decision rules in section 2 were
written **before** the confirmatory runs; section 4 is filled in afterwards and
nothing above it is edited in light of the results.

## 1. Why this measurement exists

The served explainer is `grad_x_input_v2`: gradient times input embedding on the
character-level SMILES tokens of ChemBERTa-77M-MTR (`herg-tox21-chemberta-v1`).
Two things were known going in:

* The old deletion benchmark (`evals/xai/benchmark.py`, 15/34 wins on hERG)
  covers 28% of atoms and no aromatic atom, and 34 molecules can only detect a
  true win rate of 0.71 or more. It cannot show that the method works or fails.
* An exploratory CPU diagnostic (2026-12-27, n = 191 hERG molecules, scratch
  scripts) found token-occlusion Spearman 0.19 for `grad_x_input` against 0.44
  for Integrated Gradients (IG), which the provider already implements but does
  not use by default. That sample is what suggested IG, so it cannot also confirm
  it.

## 2. Protocol (fixed before the confirmatory runs)

Script: `backend/predictor/evals/xai/token_faithfulness.py` (tests:
`tests/unit/test_xai_token_faithfulness.py`).

**Molecules.** Drawn with a fixed seed (20261228) from the frozen test split in
`eval-split-v1.json`, excluding: salts and mixtures (any `.`), the 42 golden
panel molecules, and the 150 further molecules of the exploratory diagnostic
(rebuilt exactly from its seed; 191 distinct SMILES in all). hERG: n = 1000. Tox21: n = 500 from the Tox21
test split, three tasks that share the same molecules (NR-AR, SR-MMP and
NR-AhR; the first two were looked at in the diagnostic, NR-AhR was not). The
diagnostic attributed the Tox21 heads on hERG molecules; this run uses Tox21
molecules.

**Methods.** `grad_x_input` and `integrated_gradients` as the provider computes
them (IG: 32 steps, zero-embedding baseline); `ig_pad` (baseline = the `<pad>`
embedding on real tokens, special tokens kept), which is exploratory and is not
adopted in this round; a random attribution as the floor. The IG used for the
bulk of the run puts the 32 interpolation steps in one batch; on the first three
molecules of every run it is compared with the provider's own loop and the run
aborts if the relative difference exceeds 1e-3.

**Reference signal.** The logit change caused by removing one token, two ways:
replace it by `<mask>`, or drop it from attention. This is agreement with a
perturbation of the same model. It is not chemistry.

**Metrics, per molecule then averaged over molecules.**

1. Spearman between the signed attribution and the signed occlusion effect over
   all real (non-special) tokens. Variants: atom tokens only, attention-drop
   perturbation, and the magnitude version |attribution| against |effect|
   (the API reports `importance` = magnitude, so that is what a reader sees).
2. Comprehensiveness: logit drop after removing the k top-attribution tokens
   minus the drop after removing k random tokens (mean of 5 draws), k = 1, 3, 5.
3. IG completeness: |sum(attribution) - (f(x) - f(baseline))| / |f(x) - f(baseline)|.

**Uncertainty.** Percentile bootstrap over molecules (5000 resamples); paired
differences resample molecules jointly. Molecules are the unit; tokens within a
molecule are not treated as independent.

**Decision rules.**

* P1 (primary, hERG): the paired difference IG minus `grad_x_input` in
  mask-occlusion Spearman over all real tokens has a 95% interval whose lower
  bound is above +0.10.
* P2 (hERG): IG top-3 removal minus random-3 removal (mask) has a lower bound
  above 0.
* P3 (hERG): mean IG completeness gap below 0.10.
* Switch rule for the served default: change the default `method` from
  `grad_x_input` to `integrated_gradients` only if P1, P2 and P3 hold on hERG and
  the P1 difference is positive with a lower bound above 0 on each of the three
  Tox21 tasks, **and** the median IG latency on this CPU stays well inside the
  service's 30 s attribution budget.
* Everything else (attention-drop, atoms only, magnitude, k = 1 and 5, `ig_pad`)
  is reported whatever it shows. If the magnitude metric does not improve, that
  is a finding about what the interface displays, not a reason to skip it.

**Limits stated in advance.** One model, one tokenizer. The sample is the frozen
test split, which the explainer never trained on, but the method was chosen after
looking at 191 molecules from the same split; the exclusion above removes those
molecules, not the possibility that the whole split is easier or harder than
another. Occlusion agreement does not establish chemical correctness (that is
B3). A smoke run of 6 molecules (2026-12-27) was looked at while debugging the
script; it is not part of any number below.

## 3. Runs

| Run | Command | Output |
|---|---|---|
| hERG | `run --endpoint herg --n 1000` | `evals/xai/token-results/token-faithfulness-herg-20261227.rows.jsonl` |
| Tox21 | `run --endpoint tox21 --tasks NR-AR,SR-MMP,NR-AhR --n 500` | `evals/xai/token-results/token-faithfulness-tox21-20261227.rows.jsonl` |

### 3.1 Extension registered 2026-12-28, before it was run

The remaining nine Tox21 tasks (NR-AR-LBD, NR-Aromatase, NR-ER, NR-ER-LBD,
NR-PPAR-gamma, SR-ARE, SR-ATAD5, SR-HSE, SR-p53), on the same 500 molecules
(same seed and exclusions), same metrics, written to
`evals/xai/token-results/token-faithfulness-tox21-rest-20261228.*`. No new
threshold. Per task, "IG tracks occlusion better than `grad_x_input`" counts as
supported when the paired mask-Spearman difference has a lower bound above 0, and
any task where it does not is reported as such. This was run after the three-task
result was known, so it checks whether that result carries over to the other
assays; it cannot be read as an independent first look.

## 4. Results (filled in after the runs; sections 1 to 3 were not changed)

Runs finished 2026-12-27 on a CPU (torch 2.11, 4 threads): hERG 1000 molecules in
586 s, Tox21 500 molecules x 3 tasks in 501 s. In both, the batched IG matched the
provider's own IG to a relative difference of 1.3e-6 (hERG) and 5.8e-7 (Tox21), so
the comparison is of the served method. **One deviation from section 2:** one
Tox21 molecule has fewer than 6 tokens, which the script excludes by design, so the
Tox21 runs have 499 molecules, not 500. Rows, summaries and run metadata are in
`backend/predictor/evals/xai/token-results/token-faithfulness-*-20261227.*`.

### 4.1 Agreement with token occlusion (Spearman, mean over molecules)

Mask occlusion, all real tokens (the registered primary metric). The paired
difference resamples molecules jointly; 95% interval in brackets.

| Target | Molecules | `grad_x_input` | IG | IG minus `grad_x_input` | Random attribution |
|---|---|---|---|---|---|
| hERG | 1000 | +0.18 | +0.46 | **+0.280** (+0.269 to +0.292) | -0.00 |
| Tox21 NR-AR | 499 | +0.18 | +0.33 | **+0.148** (+0.125 to +0.171) | -0.00 |
| Tox21 NR-AhR | 499 | +0.15 | +0.28 | **+0.121** (+0.097 to +0.145) | -0.02 |
| Tox21 SR-MMP | 499 | +0.17 | +0.38 | **+0.206** (+0.183 to +0.228) | +0.00 |

Attention-drop occlusion tells the same story, more sharply: `grad_x_input`
+0.04, +0.01, +0.03, +0.03 against IG +0.40, +0.25, +0.30, +0.36 (paired
differences +0.36, +0.25, +0.26, +0.33, every interval well above 0). Atom tokens
only gives the same picture as all tokens (hERG +0.17 against +0.44).

**Magnitude, the quantity the API reports as `importance`.** Mask occlusion,
|attribution| against |effect|:

| Target | `grad_x_input` | IG | IG minus `grad_x_input` |
|---|---|---|---|
| hERG | +0.18 | +0.27 | +0.099 (+0.085 to +0.112) |
| Tox21 NR-AR | +0.14 | +0.18 | +0.041 (+0.019 to +0.063) |
| Tox21 NR-AhR | +0.16 | +0.13 | **-0.030** (-0.050 to -0.009) |
| Tox21 SR-MMP | +0.21 | +0.22 | +0.018 (-0.002 to +0.037) |

IG's gain is a gain in the *signed* attribution. For magnitude it is smaller,
absent on SR-MMP and slightly negative on NR-AhR. The depiction and the control
plane's explanation service read `signed_contribution`; `importance` and
`relative_importance` are still used by the coverage calculation, so they are not
irrelevant.

### 4.2 Removing the top-attributed tokens (mask) against removing random ones

Mean drop in the target logit, top-k minus random-k, 95% interval, and the share of
molecules where the top-k removal moved the logit more.

| Target | k | `grad_x_input` | IG |
|---|---|---|---|
| hERG | 3 | +0.075 (+0.054 to +0.097), 0.60 | **+0.317** (+0.296 to +0.338), 0.85 |
| Tox21 NR-AR | 3 | +0.188 (+0.147 to +0.230), 0.68 | **+0.418** (+0.367 to +0.468), 0.79 |
| Tox21 NR-AhR | 3 | +0.330 (+0.257 to +0.404), 0.69 | **+0.671** (+0.604 to +0.740), 0.82 |
| Tox21 SR-MMP | 3 | +0.146 (+0.070 to +0.225), 0.57 | **+0.642** (+0.577 to +0.712), 0.84 |

k = 1 and k = 5 give the same order everywhere (IG wins on hERG 0.73 and 0.91,
`grad_x_input` 0.56 and 0.62). The random attribution is at zero in every row, so
the floor works.

Two readings that differ from what was said before. `grad_x_input` is **not**
indistinguishable from random on tokens: it is weakly better than random on every
target (its intervals exclude 0), which the atom-deletion benchmark could not show.
And "uncorrelated with occlusion" holds for attention-drop occlusion (+0.01 to
+0.04) but not for mask occlusion (+0.15 to +0.18).

### 4.3 Integrated Gradients: is 32 steps enough?

Relative completeness gap |sum(attribution) - (f(x) - f(baseline))| / |f(x) - f(baseline)|:

| Target | Mean (95% interval) | Median | 90th percentile | Share above 0.10 |
|---|---|---|---|---|
| hERG | 0.033 (0.031 to 0.036) | 0.027 | 0.051 | 0.03 |
| Tox21 NR-AR | 0.058 (0.046 to 0.074) | 0.033 | 0.091 | 0.09 |
| Tox21 NR-AhR | 0.159 (0.108 to 0.240) | 0.050 | 0.253 | 0.28 |
| Tox21 SR-MMP | 0.216 (0.142 to 0.313) | 0.045 | 0.316 | 0.28 |

Typical molecules are fine (medians 0.03 to 0.05). On two Tox21 tasks about 28% of
molecules have a gap above 10%, a tail that is not explained here (it is when
f(x) - f(baseline) is small, which makes the ratio unstable, but this was not
separated from a real under-integration). Whether 64 steps closes it was not tested.
The `<pad>`-baseline variant is indistinguishable from the zero baseline (paired
difference in mask Spearman +0.002, +0.012, +0.002, -0.007) and was not adopted.

### 4.4 Cost

Provider path on this CPU, one request: `grad_x_input` 0.010 s (typical, 52
tokens), IG 0.36 s median and 0.5 s at most over 20 typical molecules; for the 5
longest of the sample (87 tokens at most) 0.02 s against 0.63 s median, 0.71 s at
most. The service's attribution budget is 30 s. Two threads instead of four made
no material difference.

### 4.5 Against the registered rules

| Rule | Result |
|---|---|
| P1: paired IG minus `grad_x_input` (mask Spearman, hERG) with lower bound above +0.10 | **Met**: +0.280, lower bound +0.269 |
| P2: IG top-3 minus random-3 (mask, hERG) with lower bound above 0 | **Met**: +0.317, lower bound +0.296 |
| P3: mean IG completeness gap on hERG below 0.10 | **Met**: 0.033 |
| P1 positive with lower bound above 0 on each Tox21 task | **Met** on all three (+0.148, +0.121, +0.206) |
| Latency well inside the 30 s budget | **Met** (about 0.4 s, 0.7 s at most) |

The switch rule in section 2 is therefore satisfied. It was not applied: see
section 6.

### 4.6 Is +0.46 high or low? (post hoc, added after the results above)

Spearman runs from -1 (opposite ranking of the tokens) through 0 (unrelated) to +1
(same ranking), computed within each molecule over its roughly 50 tokens and then
averaged over molecules. Two reference points, neither registered in advance:

* **Floor.** A random attribution scores -0.02 to +0.00 on every target.
* **A practical ceiling.** The two occlusion signals are different perturbations of
  the same model, and they do not agree perfectly with each other:
  `token_faithfulness.py ceiling` (first 400 hERG molecules of the sample) gives
  mask versus attention-drop Spearman +0.68 (median +0.69; 5th to 95th percentile
  +0.47 to +0.83), atoms only +0.65, magnitude +0.45. An attribution cannot be
  expected to match one reference more than the references match each other. This
  is a rough reference, not a bound: it is one model and two similar perturbations,
  and it was measured on hERG only.

On hERG that puts `grad_x_input` at +0.18, about a quarter of the ceiling, and IG
at +0.46, about two thirds of it. For the magnitude metric the ceiling is +0.45;
IG's +0.27 is about 60% of it and `grad_x_input`'s +0.18 about 40%. The Tox21
ceilings were not measured, so no fraction is given for them.

The spread across molecules matters as much as the mean (mask Spearman, 5th /
25th / 50th / 75th / 95th percentile; share of molecules below 0; share above +0.5):

| Target | Method | 5% | 25% | 50% | 75% | 95% | below 0 | above +0.5 |
|---|---|---|---|---|---|---|---|---|
| hERG | `grad_x_input` | -0.11 | +0.07 | +0.18 | +0.30 | +0.45 | 15% | 2% |
| hERG | IG | +0.18 | +0.36 | +0.47 | +0.57 | +0.71 | 0% | 42% |
| Tox21 NR-AR | IG | -0.02 | +0.19 | +0.33 | +0.48 | +0.64 | 6% | 22% |
| Tox21 NR-AhR | IG | -0.08 | +0.13 | +0.30 | +0.42 | +0.60 | 11% | 14% |
| Tox21 SR-MMP | IG | +0.02 | +0.26 | +0.40 | +0.51 | +0.67 | 4% | 29% |

(`grad_x_input` on the Tox21 tasks: 18% to 22% of molecules below 0 and 4% to 5%
above +0.5.) So the reading is "moderate to fairly good on hERG, moderate on
Tox21", with a lower tail even for IG: a quarter of the hERG molecules sit below
+0.36 and, on NR-AhR, 11% are below 0.

### 4.7 All twelve Tox21 tasks (nine added 2026-12-28 under section 3.1)

Same 499 molecules for every task. Mask-occlusion Spearman; the paired difference
is IG minus `grad_x_input` with a 95% interval over molecules. "Top-3" is the mean
logit drop of removing the top-3 tokens minus random-3 (mask).

| Task | `grad_x_input` | IG | IG minus `grad_x_input` | Top-3, `grad_x_input` | Top-3, IG | IG gap: median, share above 0.10 |
|---|---|---|---|---|---|---|
| NR-AR | +0.18 | +0.33 | +0.148 (+0.125 to +0.171) | +0.19 | +0.42 | 0.033, 9% |
| NR-AR-LBD | +0.15 | +0.34 | +0.188 (+0.166 to +0.209) | +0.21 | +0.65 | 0.073, 41% |
| NR-AhR | +0.15 | +0.28 | +0.121 (+0.097 to +0.145) | +0.33 | +0.67 | 0.050, 28% |
| NR-Aromatase | +0.17 | +0.30 | +0.137 (+0.109 to +0.163) | +0.22 | +0.44 | 0.058, 35% |
| NR-ER | +0.17 | +0.32 | +0.157 (+0.132 to +0.180) | +0.15 | +0.38 | 0.033, 15% |
| NR-ER-LBD | +0.17 | +0.30 | +0.132 (+0.107 to +0.157) | +0.15 | +0.41 | 0.066, 37% |
| NR-PPAR-gamma | +0.14 | +0.29 | +0.150 (+0.124 to +0.175) | +0.24 | +0.53 | 0.066, 36% |
| SR-ARE | +0.19 | +0.30 | +0.114 (+0.091 to +0.136) | +0.26 | +0.55 | 0.033, 25% |
| SR-ATAD5 | +0.15 | +0.32 | +0.161 (+0.139 to +0.183) | +0.35 | +0.86 | 0.093, 47% |
| SR-HSE | +0.17 | +0.31 | +0.140 (+0.117 to +0.162) | +0.22 | +0.50 | 0.030, 10% |
| SR-MMP | +0.17 | +0.38 | +0.206 (+0.183 to +0.228) | +0.15 | +0.64 | 0.045, 28% |
| SR-p53 | +0.16 | +0.36 | +0.203 (+0.179 to +0.225) | +0.24 | +0.73 | 0.048, 31% |

* **The rule in 3.1 holds for every task.** The lowest lower bound is +0.091
  (SR-ARE); all twelve paired differences are between +0.114 and +0.206, against
  +0.280 on hERG. IG's own Spearman is +0.28 to +0.38 on Tox21 (hERG +0.46) and
  `grad_x_input`'s is +0.14 to +0.19.
* The attention-drop version agrees (paired differences +0.195 to +0.327), and
  IG's top-3 removal beats `grad_x_input`'s on all twelve (+0.38 to +0.86 against
  +0.15 to +0.35).
* **Magnitude (`importance`) is mixed, as before:** IG is better with an interval
  above 0 on 5 tasks (NR-AR, NR-ER, NR-PPAR-gamma, SR-HSE, SR-p53), indistinguishable
  on 6, and worse on 1 (NR-AhR, -0.030).
* The share of molecules where IG's Spearman is below 0 is 3% to 11% per task.
* The completeness tail is widespread: 9% to 47% of molecules above a 10% gap at
  32 steps, with medians of 0.03 to 0.09. See 4.8.

### 4.8 Does more integration steps close the tail? (post hoc, 2026-12-28)

Two tasks with the longest tails (SR-ATAD5, NR-AR-LBD), 99 molecules from a fresh
100-molecule draw of the same pool (so not the same molecules as 4.7), the same
molecules at 32 and at 128 steps (`--ig-steps`). The batched IG matched the
provider's IG at 128 steps to a relative difference of 5e-7.

| Task | Steps | Gap median (mean) | Share above 0.10 | Mask Spearman | Top-3 minus random |
|---|---|---|---|---|---|
| SR-ATAD5 | 32 | 0.119 (0.300) | 55% | +0.276 | +0.817 |
| SR-ATAD5 | 128 | 0.022 (0.057) | 16% | +0.280 | +0.806 |
| NR-AR-LBD | 32 | 0.072 (0.197) | 37% | +0.327 | +0.592 |
| NR-AR-LBD | 128 | 0.016 (0.034) | 6% | +0.330 | +0.596 |

At 128 steps the tail largely closes and the faithfulness numbers do not move
(the per-molecule change in mask Spearman averages +0.003, 5th to 95th percentile
-0.015 to +0.026). So the tail was under-integration, and it does not change the
conclusions above. Not tested: 64 steps, hERG, the other ten Tox21 tasks. A
service default of more than 32 steps would cost about four times the 0.4 s
measured in 4.4; that was not timed at 128 steps.

## 5. What this does and does not show

It shows that, for this model and these molecules, the served default method
tracks what happens to the model's own output when a token is removed far less
than Integrated Gradients does, and that the difference is large (0.12 to 0.28 in
Spearman, 2 to 4 times as much logit change for the top-3 tokens) and stable
across one hERG sample and three Tox21 tasks.

It does not show that any attribution matches chemistry (B3), that IG's
absolute agreement is high (0.28 to 0.46 is moderate), that the result carries
over to another model or tokenizer, or that the magnitude shown as `importance`
improved. The method was chosen on a different sample (191 molecules), which the
confirmatory sample excludes; the choice of thresholds was made before the runs
and is in section 2.

## 6. The served default was changed (decision 2026-12-31)

The switch rule of section 2 was met on 2026-12-27 and not applied then, because the change
reaches the live site and the control plane's statement of what has been measured. The owner
decided on 2026-12-31 to adopt Integrated Gradients as the default; it was applied with the
change list below.

* **Predictor.** The default of `method` is `integrated_gradients` in both request models
  (`api/schemas.py`), `AttributionService.attribute`, `ExplainService.explain` and the
  provider's `token_attribution`; the response method id is `integrated_gradients_v1`. The
  previous method is still available by asking for `grad_x_input`. The step count stays at 32,
  the configuration every number above was measured at.
* **Control plane.** `domain/explainer_validation.py` keeps the 2026-09-09 deletion benchmark
  for gradient times input and adds `TOKEN_AGREEMENTS`, one record per row of 4.1 and 4.7,
  held to this document by `tests/unit/test_explainer_validation.py`. For Integrated Gradients
  the answer to "better than a random control" stays `not_measured`, because that benchmark was
  never run on it; the statement a model sees says what 4.1 to 4.7 show and what they do not
  (section 5). The OpenAPI snapshot (`contract_snapshot.json`) carries the new default.
* **What is not changed.** 128 steps (4.8) would close the completeness tail at about four times
  the cost and was not timed or run on hERG; it stays a candidate for a later default, not part of
  this decision.
* **Models that cannot be explained.** The SMILESGNN v2 models (ADR 0019) have no per-token
  attribution. The predictor reports `supports_attribution` per model, and asking one for an
  explanation is a 409 `attribution_not_supported`, not an outage.

The rows, summaries and run metadata named in 4 are kept outside Git, in the owner's research
store; they are the source of the tables above.
