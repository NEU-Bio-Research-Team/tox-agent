# Scientific status

2026-12-17, `main` at `0b3d3c0`. One page that separates what was **reproduced today**,
what is **historical** (recorded, not re-run), and what is **waiting on data that does
not exist yet**. No new experiment was run for it: the reproductions below re-ran
commands the repository already documents.

## A. Reproduced today

Runtime for all of A unless stated: Python 3.10.20, CPU, 4 threads, torch 2.11.0
(conda `drug-tox-env`), rdkit 2025.09.6, numpy 2.2.6, transformers 4.56.2; the model
artifact `herg-tox21-chemberta-v1` with every file hash-verified against its manifest.

| Claim | Where stated | Result today | Command |
|---|---|---|---|
| hERG test AUROC **0.8372**, PR-AUC 0.8310, ECE (10-bin) **0.12**, Brier 0.1816, balanced accuracy 0.7613, MCC 0.523, F1 0.7644, sensitivity 0.786, specificity 0.7366, threshold 0.4133 (n = 2,690) | model card; `evals/benchmark/results/benchmark_report.json` (generated 2026-09-03) | all ten recomputed values are **identical** to four decimals | `run_benchmark.py` below |
| Tox21 macro AUROC **0.7594** (model card rounds it to 0.759, the manifest note to 0.760, the artifact's own record is 0.7595: one quantity), macro PR-AUC 0.3353, 12 of 12 assays (n = 783) | same | identical | same |
| The recomputation reproduces the artifact's own recorded test metrics | `run_benchmark.py` | PASS, deltas 2e-5 / 3e-5 / 7e-5 against a 5e-3 tolerance; also under torch 2.6.0 with rdkit 2025.09.6 and 2026.03.6 | `... --require-reproduction` |
| Golden parity on the 42-molecule panel | `tests/golden` | 7 of 7 at 1e-6, under torch 2.11.0, under torch 2.6.0 with rdkit 2026.03.6 (the image), and torch 2.6.0 with rdkit 2025.09.6 | `TOXPRED_REQUIRE_GOLDEN=1 python -m pytest -m golden backend/predictor/tests/golden` (with the predictor package installed, as CI does) |
| The explanation method is deterministic (42/42), invariant to how a SMILES is spelled (40/40), and **not measurably more faithful than deleting random atoms**: hERG 15 of 34 wins, median Δp 0.0340 vs 0.0294; Tox21 NR-AR 14 of 35, 0.0383 vs 0.0449 | model card; `evals/xai/results/*-20260909.json` | every numeric field of both summaries identical to the 2026-09-09 files | `evals/xai/benchmark.py --endpoint herg` and `--endpoint tox21 --task NR-AR` (seeded) |
| The evaluation split is the one that was frozen | `eval-split-v1.json`, content hash `0f0a45cf...` | the five split tests run again and pass (they had been skipped since 2026-09-08; the file is byte-identical to the commit that froze it) | `pytest backend/predictor/tests/unit/test_split_manifest.py` |

```
PYTHONPATH=backend/predictor/src:backend/predictor MODELS_ROOT=.data/models \
  python backend/predictor/evals/benchmark/run_benchmark.py --out <dir> --require-reproduction
```

What A does **not** establish: that the labels are right (they are the public hERG
(Karim) and Tox21 labels, taken as given), that the model is good outside this split,
or that raw probabilities are calibrated (the artifact card says no calibration
artifact is admitted; the ECE of 0.12 is a measurement of the gap, not a claim of
calibration). ClinTox is not served (section C).

## B. Historical: recorded, not re-run

None of these can be re-run offline: each needs a live model through OpenCode with
provider credentials. Each states its own limits; this repeats them.

| Record | What it is | What it can and cannot say |
|---|---|---|
| `docs/results/tab-suite-live-2026-09-17.md`; manifests `backend/control/evals/manifests/live-*` | First live TAB-Suite runs, branch `feat/ads-w0-baseline`. Release verdict **no-go** (2 of 12 gates pass) | Engineering conformance of the agent, not toxicology |
| `docs/results/agent-protocol-v2-technical-live-2026-10-22.md`, `agent-benchmark-briefing-2026-10-22.md` | Four arms on 12 synthetic technical cases, `openai/gpt-6-luna`, one trial each, plus four prespecified repeats | Invented compounds and numbers, `synthetic_engineering_gold`, two LLM graders (one not blind): evidence about the machinery, "never about a molecule" |
| arm E runs, 2026-10-29/30 (described in `docs/research/status.md`) | A check that the new layer runs; a source of defects | Not graded; its outcomes are not results |
| 2026-11-07 ToxBench adversarial v2 pilot (`docs/results/toxbench-agent-layer-v2-pilot-2026-11-07.md`, **a local file, not in Git**) | Ten hand-picked real compounds through the agent layer vs ChatGPT and Gemini web outputs | Regex flags are not verified hallucinations; labels and citations not independently verified by an expert; one trial per case; no ranking possible |
| `backend/control/evals/benchmark_comparative/runs/2026-09-30/` (its README) | The first three-way run: the predictor (`POST /v1/predict`, SMILES only) against ChatGPT and Gemini web answers collected by a team member; the web model ids and dates were not recorded. The agent was measured separately, on eight cases built around the predictor's own errors | The table is the predictor's, not the agent's; web conditions not controlled |
| `docs/results/bm1-explainer-benchmark-analysis.md` | An analysis of the plan against the code. **It contains no measurements**: its own table says the metrics script does not exist | Nothing to reproduce |

## C. Waiting on data or work that does not exist

| Item | What is missing |
|---|---|
| SME-verified gold: #51 (T1 to T6 task set), #52 (24-case pilot), #53 (metrics, blind grading), #72 (reviewer false-accept / false-block against human gold) | The gold itself. Until it exists no agent number is about toxicology. |
| #50 four-arm harness; #78 arm C v2 (generic agent with code execution) | Arm C is being redefined; the primary comparison D vs C is not locked. |
| #64 H1 study; #56 scientific freeze and report | The paired cases, the ablation, and the locked results table. |
| #36 `training_eligible` filter applied to validation and test, skewing the B0 figure | A re-run of ACT-D2 on the SAIR dataset. |
| ClinTox | Its tokenizer (`smilesgnn_model/tokenizer.pkl`) is missing; the 2026-09-03 baseline already recorded the `FileNotFoundError`. Restore it or retrain. |
| Chemistry-lab grading | The packets `lab-1` (`backend/control/evals/investigation/runs/pilot-2026-09-25/packets/`) and `lab-pe-1` (`.../predictor-error-2026-09-30-budget900/packets/`) exist in Git (114 and 53 files) and have not been sent. |
| The reviewer's real error rates | Human gold (above). `evals/reviewer_agreement.py` took `partially_supported` as blocking whatever the deployed policy; since the H3 follow-up it takes the policy as an argument ([followups.md](followups.md)). |
| Calibration, conformal uncertainty, applicability domain | No admitted artifact (artifact card), and no code: the unwired prototypes were deleted 2026-12-21 ([decisions](decisions.md)). |

## D. Corrected along the way

* `docs/reference/artifacts/herg-tox21-chemberta-v1.md` pointed to `benchmarks/results/`
  and `benchmarks/manifests/`, which no longer exist; it now names the real paths.
* Phase 0 to 2 corrected the status and hypotheses pages (`docs/research/`), which had
  said mechanisms were unimplemented that are, and omitted the November pilot.
* The benchmark's reproduction check had been skipped silently since 2026-09-08 and
  the split-integrity tests since the same move; both run again, and the reproduction
  check can now fail a run.
