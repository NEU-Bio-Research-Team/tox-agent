# Explainer runbook for the SSH machine (2026-12-28)

Written for: the owner, running the explainer loop unattended on the SSH machine and bringing the results
back. It extends the loop plan ([explainer-agents-loop-2026-12-28.md](explainer-agents-loop-2026-12-28.md)),
whose rules still hold, and the integration handoff
([explainer-integration-handoff-2026-12-28.md](explainer-integration-handoff-2026-12-28.md)), which says what
has to change in toxagent once a method is chosen. Everything below that decides something is **registered
here before the runs it governs**. Do not edit a candidate list or a rule after a run that uses it has started;
write the change in the log (section 10) and apply it to the next run only.

## 1. What you are running, in one paragraph

The served explainer (`grad_x_input`) is far below the alternatives (confirmed for Integrated Gradients, n = 1000
hERG and 499 per Tox21 task). The loop is choosing the best replacement: occlusion, Expected Gradients (EG),
KernelSHAP, window occlusion and blends of them, judged on validation molecules, then confirmed once on test
molecules nobody has used, then checked on matched molecular pairs and on the other two checkpoints. This
package has the code, the three registered checkpoints, the splits, all earlier results and scripts that run
every stage. The harness is **CPU only** (it refuses a GPU provider); use many cores, not the GPU.

## 2. Setup (about 10 minutes)

```
unzip explainer-handoff-2026-12-28.zip && cd explainer-handoff-2026-12-28
sha256sum -c MANIFEST.sha256 | grep -v ': OK$' || echo "all files verified"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-handoff.txt            # see ENV.md; pick the torch build for this machine
chmod +x backend/predictor/evals/xai/scripts/*.sh
export JOBS=4 THREADS=2                            # JOBS x THREADS <= cores; each shard needs about 2 GB RAM
backend/predictor/evals/xai/scripts/stage0_check.sh
```

Stage 0 prints versions, runs the 122 unit tests and a **selfcheck**: deterministic attributions on three
molecules compared with values stored on the laptop (tolerance 0.2% of the vector scale). If the selfcheck
reports `MODEL MISMATCH` or `DIFFERS`, stop and send me the log; do not run anything else, because every later
number would be unreadable against the earlier rounds.

## 3. Where things stand (2026-12-28)

* **Confirmed:** Integrated Gradients beats `grad_x_input` on every target (agreement with occlusion +0.28 on
  hERG, +0.11 to +0.21 on the 12 Tox21 tasks).
* **hERG round 2 (250 validation molecules)** by D: `occ_eg` 1.22, `occ_egperm` 1.20, `occ_avg` 1.14, `eg256` 1.08,
  `occ_mask` 1.07, `eg128` 1.05, `eg64` 0.99, `eg_perm64` 0.98, `gxi` 0.22, random -0.06. Against IG32 molecule by
  molecule on the columns that do not use random-token substitution: `eg64` +0.00 (agreement with mask occlusion)
  and +0.03 (attention-drop), `eg128` +0.04 and +0.08, `eg256` +0.06 and +0.10, all intervals above 0 except
  `eg64` on the mask column. So EG at 128 to 256 samples has a margin over IG on hERG that does not depend on D.
* **Tox21 round 2:** 45 of 200 molecules done, 135 rows, **not read**. Stage 1 finishes it.
* **Two measurement facts:** (1) D is not independent of EG, whose baselines are random tokens, so an EG margin
  on D alone is not credited. (2) Before `--stable-draws`, the random-token draws changed with the method list,
  so D from different runs is not comparable (per-molecule D moved by up to 1.8 logit; the random floor moved
  from 0.00 to -0.055). Every new run uses `--stable-draws`; D is then comparable across runs of the same sample.
* **Pools:** validation molecules for development (hERG 1324, Tox21 751). Untouched test molecules for
  confirmation: hERG 1467, Tox21 256 (`token-results/confirm-pool-*.csv`, built by `make_confirm_pool.py`).

## 4. Stage map

Times are measured on the 4.9 GB laptop with 3 threads; divide by roughly JOBS on a larger machine.

| Stage | Script | What it does | Laptop time |
|---|---|---|---|
| 0 | `stage0_check.sh` | environment, unit tests, selfcheck | 5 min |
| 1 | `stage1_finish_round2_tox21.sh` | finish Tox21 round 2 (resumes, old draw mode on purpose) | 12 min |
| 1b | `stage1b_read_round2.sh` | read round 2 against round 1, circular columns blanked | seconds |
| 2 | `stage2_round3_union.sh` | **round 3: every scenario's candidates in one run** (section 5) | 70 to 80 min |
| 2b | `stage2b_read_round3.sh` | read round 3 | seconds |
| 3 | `run_round.sh NAME METHODS` | round 4 and any exploratory run (section 7, 8) | 30 min per 10 methods |
| 4 | `stage4_sanity.sh [METHODS]` | the sanity gate on validation molecules | 20 to 40 min |
| 5 | `stage5_confirm.sh METHOD` | confirmation of the frozen method on untouched molecules, **once** (hERG 1000 of 1467, Tox21 all 256 on all twelve tasks) | 30 to 60 min |
| 6 | `stage6_pairs.sh METHOD` | matched molecular pairs, frozen method only | 15 to 30 min |
| 7 | `stage7_checkpoints.sh METHOD` | the two other registered checkpoints (development run and sanity gate each) | `quick` about 40 min; `pubchem` is a larger model, about 10 s per row measured on a 9-row test, so 2 to 3 h on the laptop |
| - | `run_overnight.sh` | stages 0, 1, 1b, 2, 2b, 4 in a row, then stops | 2 to 2.5 h (estimate; stages 2 and 4 were only timed on small samples) |
| - | `pack_results.sh` | zip of results and logs to bring back, with SHA-256 | seconds |

Run the long ones with `nohup ... &` so a dropped SSH session does not kill them. Every run is **resumable**:
run the same command again and finished molecules are skipped. All scripts log to `logs/`.

**Recommended first move:** `nohup backend/predictor/evals/xai/scripts/run_overnight.sh > overnight.out 2>&1 &`,
then `pack_results.sh` and bring the zip back, or read section 6 yourself.

## 5. Round 3: the registered candidate set

`stage2_round3_union.sh` runs, on the same validation molecules as rounds 1 and 2 (hERG 250; Tox21 200 for NR-AR,
SR-MMP, NR-AhR; seed 20261229), with `--stable-draws --second-d`:

| Candidate | What it is | Why it is in |
|---|---|---|
| `gxi` | the served method | reference |
| `ig128` | Integrated Gradients, 128 steps, zero baseline | the confirmed fallback |
| `occ_mask`, `occ_attn` | single-token occlusion by `<mask>` and by attention-drop | the ceiling's two halves |
| `random` | random attribution | the floor (D = 0 in expectation) |
| `occ_avg` | mean of the two occlusions (z-scored) | deterministic, 0.34 s, gained +0.07 over `occ_mask` on hERG |
| `occ_span2`, `occ_span3` | window occlusion (2 and 3 tokens by `<mask>`), per-token mean of covering windows | most bonds have no token of their own (770 of 902), so a window can carry what one token cannot |
| `occ_span` | `occ_mask` + `occ_attn` + `occ_span2` | blend |
| `occ_all` | `occ_mask` + `occ_attn` + `occ_span2` + `occ_span3` | blend |
| `occ_ig` | `occ_mask` + `occ_attn` + `ig128` | deterministic blend, no random baselines, so D is not aligned with it |
| `eg256`, `eg512` | Expected Gradients, 256 and 512 samples | `eg256` had a margin on hERG; 512 tests whether more samples help |
| `eg_perm256` | EG with the molecule's own tokens as baselines | not drawn from D's pool |
| `occ_eg256` | `occ_mask` + `occ_attn` + `eg256` | the hERG leader's family at the better sample count |
| `kshap512`, `kshap1024` | KernelSHAP with 512 and 1024 coalitions | 256 was below plain occlusion; the test is whether more coalitions fix it |

`D_mask` is the same removal measure as D but replacing tokens by `<mask>` instead of random tokens. It needs no
random draws.

## 6. Reading the rounds, freezing a method, confirming it (registered)

### 6.1 What each measure favours (so nobody is credited for resembling its own measuring stick)

| Measure | Favours | Does not favour |
|---|---|---|
| D (random-token substitution) | EG variants and blends containing one (`eg*`, `eg_perm*`, `occ_eg*`, `occ_egperm`) | occlusion, window occlusion, KernelSHAP, IG, `gxi` |
| D_mask (`<mask>` substitution) | mask occlusion, window occlusion, KernelSHAP and blends containing them | EG, IG, `gxi`, attention-drop occlusion |
| rho_mask (agreement with mask occlusion) | the same as D_mask | the rest |
| rho_attn (agreement with attention-drop occlusion) | attention-drop occlusion and blends containing it | the rest |

`read_rounds.py` blanks the circular cells and refuses to compare D across runs that did not share draws.

### 6.2 Credit rule

A method A is credited with beating B **only on a measure that does not favour A**. If A is favoured by both D and
D_mask (for example `occ_eg256`), it must lead on both measures over the best of its own parts. A difference
under **0.05** in D or D_mask is a tie, and a tie goes to the deterministic and cheaper method. A paired interval
that includes 0 is a tie whatever its size.

### 6.3 Freeze rule

1. Remove every method that fails the sanity gate (6.5).
2. On each of hERG, NR-AR, SR-MMP and NR-AhR, rank the rest under 6.2. If one method is first or tied for first on
   all four, freeze it.
3. If no single method is within 0.05 (D and D_mask) of the per-target best on all four, a **per-head** choice is
   allowed (hERG head one method, Tox21 head another). The API already names the head. Write it down.
4. Stop rules of the loop plan apply: stop after round 4, or when two consecutive rounds improve the leader's D
   by less than 3% relative. Round 3 and round 4 share the sample and the stable draws, so this is evaluable.
5. If the frozen method is a blend, say what it costs: three attributions (`occ_avg` 0.34 s, `occ_eg256` about
   1.0 s on the laptop) and that the product has no contract for a blend yet (integration handoff, section 5).

### 6.4 Confirmation criteria (loop plan rule 3, restated, plus one clause for blends)

On the untouched test molecules (`stage5_confirm.sh`, once per frozen method), all four must hold:

* (a) the method beats `gxi` on D with a paired interval above 0 on every target;
* (b) it passed the sanity gate (6.5);
* (c) it costs at most 5 s per request on this class of CPU;
* (d) its agreement values reach at least 0.6 of the per-target ceiling (`token-results/ceiling-v1-*.json`),
  **read only on columns that do not favour it**. For a blend that contains both occlusions no such column exists;
  clause (d) is then replaced by: its D and its D_mask are each at least those of the best of its parts, with the
  paired interval of the difference not below 0.

### 6.5 Sanity gate (numbers registered here; first guesses, written before any run)

`stage4_sanity.sh` prints, per method and scope, the Spearman between the trained model's attribution and the
re-initialised model's (`trained vs random`) and between two independent re-initialisations (`random vs random`,
the null). A method **passes** when, with every weight re-initialised (scope `all`), trained-vs-random is at most
the null's mean plus 0.20, and, with only the heads re-initialised (scope `head`), it is at most 0.80. A value
within 0.05 of a threshold is reported as borderline and decided by the owner. The gate is read on validation
molecules and does not use up the confirmation set.

## 7. If performance is not good: scenarios

Each row says what you see, what it means and exactly what to run. Rows are independent; more than one can apply.

| # | What you see | What it means | What to run |
|---|---|---|---|
| S1 | EG variants lead on D but not on `D_mask`, `rho_attn` or `rho_mask` (the paired differences against `ig128` are about 0) | The EG margin was an alignment artefact | Drop EG. Choose among `occ_avg`, `occ_span`, `occ_all`, `occ_ig`, `ig128`, all already in round 3. Nothing new to run |
| S2 | The blends are within 0.05 of `occ_mask` | The extra cost buys nothing | Freeze `occ_mask` (0.17 s, deterministic). If `occ_avg` is within 0.05 of it, still prefer `occ_mask` |
| S3 | Tox21 and hERG have different leaders | Heads behave differently | Rule 6.3 item 3 (per-head). Run round 4 per head only if one head has no method within 0.05 of its best |
| S4 | No method reaches 0.6 of the ceiling on Tox21 (clause d) | The ceiling may not be reachable by these families | Ladder, in order, stop at the first that passes: (1) **fidelity**, `run_round.sh dev-round4 "gxi,occ_mask,<leader>,eg1024,eg_perm512,kshap2048,kshap4096,occ_span4,occ_span5,ig256"`; (2) **all twelve tasks**, `TASKS="$TOX21_ALL" run_round.sh dev-round4-all12 "<leader>,gxi,occ_mask"` to see whether only some tasks fail; (3) accept: freeze the best, write the shortfall. Stopping at 3 is not a failure (loop plan rule 3) |
| S5 | A method fails the sanity gate | It is reading the input, not the model | Remove it. If every gradient and EG method fails but occlusion passes: occlusion family only. If occlusion also fails the gate, it is a bug: stop and send me the log |
| S6 | Confirmation fails a clause | The development win did not hold | Do **not** re-pick on the same confirmation molecules. Fall back to `ig128`, which is already confirmed against `gxi` (n = 1000 hERG, 499 per Tox21 task, at 32 steps; the 128-step version is not timed). Write the failure. After a 1000-molecule hERG confirmation 467 untouched hERG molecules remain (rebuild the pool: `python evals/xai/make_confirm_pool.py --endpoint herg --results-dir evals/xai/token-results --out evals/xai/token-results/confirm-pool-herg.csv`); Tox21 has none left |
| S7 | The chemistry check shows no localisation above chance (`stage6_pairs.sh`) | The method is faithful to the model but the model may not use the chemistry, or tokens are the wrong unit | Report it as a limit. Do not tune on the pairs. Optionally run the same script for `occ_span`/`occ_all`, since 85% of bonds have no token of their own, and report both as exploratory |
| S8 | On another checkpoint the method is no better than `gxi`, or fails the gate | The result is model specific | Skip that checkpoint, as instructed. Say so in the log |
| S9 | A blend is too slow in service | Latency is the sum of its parts | Use its cheapest part, or the deterministic blend (`occ_avg`, 0.34 s) |
| S10 | Out of memory or a crashed shard | Each shard needs about 2 GB | Lower `JOBS`; re-run the same command (it resumes) |
| S11 | Selfcheck differs | A different torch or CPU can move values by 1e-4, not 1e-1 | Tolerance is 0.2% of scale. A larger difference is a real problem: stop |
| S12 | Two methods are tied within noise and the choice matters | More molecules | Exploratory run X1 below |

## 8. Exploratory runs (not decision rules; they sharpen a decision)

These may be run at any time, are labelled exploratory, and never replace a registered step.

* **X1, more molecules for ties:** `N_HERG=500 N_TOX=400 run_round.sh dev-x1 "<the tied methods>,gxi,random"`. The hERG
  sample is a different draw from the first 250, so compare only inside this file.
* **X2, all twelve Tox21 tasks in development:** `TASKS="$TOX21_ALL" run_round.sh dev-x2 "<top three>,gxi,random"`.
* **X3, larger windows:** `run_round.sh dev-x3 "occ_span4,occ_span5,occ_span6,occ_mask,gxi,random"`.
* **X4, deeper integration paths:** `run_round.sh dev-x4 "ig256,eg1024,eg_perm512,occ_mask,gxi,random"`.
* **X5, a new blend:** add one line to `BLENDS` in `explainer_search.py` (name, parts), add its name to
  `ALL_METHODS`, run the unit tests, then `run_round.sh`. The reader and the parametric names handle the rest.
* **X6, round 4 refinements:** any blend of the three best round-3 methods, by the same route as X5.

## 9. What to bring back, and what happens next

1. `pack_results.sh` prints the zip name and its SHA-256. Bring back that zip (results and logs only; a few tens
   of megabytes).
2. Send the SHA-256 and say which stages ran. I verify the zip before reading it.
3. With a frozen and confirmed method the next step is the integration handoff (section 5 there): port the method
   into the provider with an equality test against this harness, extend the control-plane statement, regenerate
   the OpenAPI snapshot, update the tests. The default change and the deploy stay with you.

## 10. Log

* 2026-12-28: runbook written. Round 3 candidate set, reading rules, confirmation clause for blends and the sanity
  thresholds registered before any round-3 run. Round 2 on Tox21 was 45 of 200 molecules when the laptop was shut
  down; stage 1 completes it in the old draw mode so the file stays in one mode.
