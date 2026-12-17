# ToxAgent recovery, Phase 0: emergency stabilization

Baseline `main` at `0b3d3c0`, audit of 2026-12-15
([PROJECT_STATUS_2026-12-15.md](../PROJECT_STATUS_2026-12-15.md)). Work done on
branch `recovery/phase-0`, 2026-12-15, on the laptop that hosts the deployment.

Scope: restore correctness, reproducibility and operational safety. No new
features, no architecture change, nothing deleted, nothing deployed, the public
API not started.

## 1. Summary

| Area | Result |
|---|---|
| `supply-chain`, `pinned-artifacts` | Fixed. In-app doc routes were read as repository paths. |
| `control-integration` | Fixed. One test scripted a verdict that stopped triggering a repair in `1ea0dbf`. |
| `scientific-regression` (install) | Fixed. Two torch pins disagreed; golden parity holds under both runtimes, so the pin follows what ships. |
| `runtime-contracts` (scheduled) | **Not changed, on purpose.** It is a policy decision, and the credential alone would not make it pass (see 8, H1). |
| Defects found while tracing the job | Four more, all of the kind "a check that silently did not run", plus one RDKit-version dependence they exposed. Fixed or recorded (section 6). |
| Scientific regression | Golden parity 7/7 at 1e-6 under three runtimes; benchmark reproduction check PASS again. |
| Preservation | Done and checksum-verified, but **on the same disk**: not yet off-machine (H5). |
| Public API | Not started. Tailscale Funnel is on and points at a port nothing listens on. |
| CI after this PR | `scientific-regression` and `runtime-contracts` will still be red on a schedule, for the reasons in section 8. That is the honest state. |

## 2. Audit vs repository

Verified on 2026-12-15. "Confirmed" means a command was run today.

| Audit claim | Status | Note |
|---|---|---|
| `main` at `0b3d3c0`, one untracked file | Confirmed | The untracked file is the audit; committed as its own commit so the PR can drop it. |
| CI red since 2026-11-13, scheduled runs failing | Confirmed | Latest scheduled run 49370740419 (2026-12-14): `supply-chain`, `runtime-contracts`, `scientific-regression`. |
| Cause of `supply-chain` / `pinned-artifacts` | Confirmed | Reproduced locally: 10 links. Failing CI step is the `pytest` step in both jobs. |
| Cause of `control-integration` | Confirmed | Reproduced: 1 failed, 6 passed. |
| Torch pins conflict | Confirmed, **path was wrong** | The file is `backend/predictor/research/constraints/py310.txt`, not `research/constraints/py310.txt`. CI log: `toxpred ... depends on torch==2.6.0 / The user requested (constraint) torch==2.11.0`. |
| `runtime-contracts` fails by design without the credential | Confirmed | Step "Credentialed OpenCode matrix", `status.json` = `not_evaluated`. |
| Public API down | Confirmed | No `toxagent-public` container; volumes `toxagent-public_toxagent-postgres` / `-state` exist. Funnel: on, proxying to `127.0.0.1:18080`, nothing listening. Not re-probed over the internet. |
| 24 flags, 12 past `remove_by`, 6 expire 2026-12-23 | Confirmed | Counted from `FLAGS` in `platform/flags.py` (a regex undercounts: 14 of 24 declare `remove_by` explicitly, the others use the default 2026-12-12). |
| Stack turns agent flags on, docs say off | Confirmed | `user-ai.yaml` defaults them to 1. |
| `.env` turns reviewer and gate off | Confirmed, with a consequence | Compose resolves both to `"0"` for the public stack (section 7). |
| Benchmarks only on this laptop; one 9 KB backup | Confirmed | `.data/benchmarks` 27 MB, `backups/` one file from 2026-11-12. |
| 27 merged local branches; unmerged `Agent_Benchmark`, `finetune`, `frontend`, `improvement_plan`, `backup-before-rollback-*` | Confirmed | Nothing deleted. |
| Worktrees `~/tox-agent-deploy`, `~/.cache/toxagent-bench/wt` | Confirmed | Untouched. |
| 38 open issues, 1 PR (#57) | Confirmed | Nothing closed. |

Not in the audit:

* `check_workspace.py --strict` fails on this laptop because of `legacy/`. It is gitignored, so a CI checkout never sees it. Local only.
* `backend/control/.venv` (Python 3.13) has no `pytest` and no `greenlet`; CI uses 3.10. Tests here were run from a throwaway 3.10 environment outside the repository.

## 3. Preservation

Made before any change, in `~/toxagent-backups/phase0-20261215/` (mode 700, outside the repository and outside `/tmp`). The public stack was **not** started to take it: `up --public` would have exposed the API through the live Funnel. The Postgres and state volumes were copied cold, through a throwaway container with `--network none`, 256 MB, and the volume mounted read-only.

| File | Content | Check |
|---|---|---|
| `tox-agent-all-refs.bundle` (90 MB) | every branch, tag and ref, including the unmerged ones | `git bundle verify` OK |
| `benchmarks.tar.gz` (3.1 MB) | `.data/benchmarks/` raw results | listed in `SHA256SUMS` |
| `models.tar` (1.8 GB) + `models.sha256` | all of `.data/models/`, 167 files | extracted and compared: **167/167 OK** |
| `toxagent-public_toxagent-postgres.tar.gz` (10.4 MB) | public database volume, 1553 entries | cold copy |
| `toxagent-public_toxagent-state.tar.gz` | public state volume | cold copy |
| `toxagent-local.db`, `toxagent.db` | local SQLite, via the SQLite backup API | `integrity_check` = ok |
| `SHA256SUMS` | hash of each file above | |

```
2bc3f2ce8b434bbcca6ae32b944e91365e9d3bea5d2ba8fa0063a57e6ee24bee  models.tar
bc56a1b67298f34870d4a2cb97d944fb8ed8b0073944732a2a1f621b24430b6d  benchmarks.tar.gz
ccc902916963b7d128021638a0ae3c2f14ec88b2f7d97cce2e78a6b16fc777e9  toxagent-public_toxagent-postgres.tar.gz
f6c5f2c83fc2d576c69f6203edf74c3fdf69ed6c448ec2b8615a36375676aea1  toxagent-public_toxagent-state.tar.gz
dff0ebefd71df8a5966fe34034b87ec3c0054cd23f05782718e5e1ef8d29d124  tox-agent-all-refs.bundle
8ede3dc516a68bac3240e3216220cbf6166ccc21561333a8eb120bc2bb8db045  toxagent-local.db
1c200fae6439583a59d68c7afb8d38fc103b363a3df1b0b7408d96a9bd11f53a  toxagent.db
```

Caveats:

* **Same disk, same WSL VM.** This protects against my changes, not against losing the laptop. See H5.
* The Postgres volume is **PostgreSQL 16** (`PG_VERSION`). Restore it into `postgres:16`, not the `postgres:15-alpine` I used only to run `tar`.
* The two volume tarballs are owned by root (written from a container), so `chmod 600` failed. The directory is mode 700.
* Deliberately **not** copied: `.env` (secrets; unchanged by this work), `.data/opencode-auth` (credentials), the development volumes `tox-agent_*`, `graphify-out/`.

## 4. Commits

`recovery/phase-0`, ten atomic commits plus this report. Each leaves its own tests green.

| Commit | Change |
|---|---|
| `0811d24` fix(release) | `handoff.py` skips root-absolute links under `frontend/src/features/docs/content/` only; regression test for both halves |
| `413a274` docs(internal) | the audit this work starts from (droppable) |
| `00310aa` test(control) | `test_fixed_workflow_arm.py` scripts `not_supported` instead of `partially_supported` |
| `48ea4fc` fix(predictor) | `py310.txt`: `torch==2.11.0` to `2.6.0`, with the evidence in the header |
| `30fd46c` test(devops) | the three torch declarations must agree |
| `6fbe999` fix(benchmark) | `run_benchmark.py`: `ROOT` `parents[5]` to `[4]`; relative `--out` no longer crashes; regression test |
| `f8c279d` ci | `scientific-regression` installs `[dev,benchmark]` |
| `09c520b` fix(benchmark) | `eval-split-v1.json` restored byte-for-byte to the commit that froze it |
| `d7d692f` test(predictor) | split guards point at the real manifest and fail if it is missing |
| `b2e5956` ci(predictor) | the predictor unit lane installs under the pinned scientific runtime (`py310.txt`) instead of floating rdkit |

## 5. Root causes of the four CI failure categories

### 5.1 `supply-chain` and `pinned-artifacts`: link validation

`handoff.py` checks that no shipped Markdown links to a withheld file. Since `af96786` the app's own docs live in `frontend/src/features/docs/content/*.md` and link to React routes (`/settings`, `/analyze`, `/docs/reading-results`). Those were resolved as repository paths and reported as dead. `router.tsx` defines all three routes, and every `/docs/<slug>` has a source file, so this was a false positive, not a hidden dead link.

Fix: a link starting with `/` is skipped **only** under that directory. Elsewhere it is resolved and reported as before. Limit: inside that directory **every** root-absolute link is now skipped, so a mistyped route is no longer caught by this scanner; the routes present today were checked by hand against `router.tsx` and the seven slug files. A real route check is follow-up work. A mutation check (exemption pointed at a nonexistent directory) reproduces the finding.

```
$ pytest devops/tests/test_handoff_allowlist.py        12 passed
$ pytest devops/tests (incl. release manifest)         100 passed
$ python devops/release/handoff.py --check             handoff: 1861 included, 489 withheld, 0 undecided   (exit 0, with this report and every test added by the PR tracked)
$ python devops/checks/check_docs.py                   documentation OK
```

### 5.2 `control-integration`: stale expectation

`1ea0dbf` removed `partially_supported` from `BLOCKING_VERDICTS` (recorded, no repair turn; "trades a stricter gate for about a minute per affected run") and updated `test_release_gate.py`, adding `test_a_partially_supported_claim_is_released_without_a_repair`. It missed `test_fixed_workflow_arm.py`, which scripted that verdict to force a repair. Failure: `state["profiles"]` lacks the repair and second-review turns.

Fix: the test scripts `not_supported`, the verdict that still repairs. Every assertion is unchanged (four profile turns, `repaired_and_reviewed`). No test removed or loosened. Whether the policy itself is right is H3.

```
before:  tests/e2e/test_fixed_workflow_arm.py            1 failed, 6 passed
after:   + tests/e2e/test_release_gate.py + tests/unit/test_release_gate.py   33 passed
full CI scope: pytest tests/integration tests/e2e        490 passed, 6 skipped in 510s
         skipped: 5 PostgreSQL gate (no TOXAGENT_TEST_DATABASE_URL here; CI has Postgres 16), 1 live OpenCode
```

The five PostgreSQL tests were **not run locally**.

### 5.3 `scientific-regression`: conflicting torch constraints

`pip install -e backend/predictor[dev] -c backend/predictor/research/constraints/py310.txt` was unsatisfiable: `pyproject.toml` requires `torch==2.6.0` (the version `deploy/Dockerfile` installs), the constraint file said `2.11.0`. The conflict dates from `d8622b3` (2026-09-29), matching "failing since 2026-09-28". Nothing compared the three declarations.

Which side is right was an empirical question about the artifacts. The golden baseline was captured under torch 2.11.0+cu130; the image serves 2.6.0. Golden suite (tolerance 1e-6, `TOXPRED_REQUIRE_GOLDEN=1`, Python 3.10, CPU, 4 threads, artifacts sha256-verified against the manifest):

| Runtime | torch | rdkit | Result |
|---|---|---|---|
| Baseline capture (conda `drug-tox-env`) | 2.11.0 | 2025.09.6 | **7 passed** |
| Production image (Dockerfile + `requirements.lock`) | 2.6.0+cpu | 2026.03.6 | **7 passed** |
| What the job installs after this change | 2.6.0+cpu | 2025.09.6 | **7 passed** |

So the artifacts accept both and the torch pin follows what ships: the job should test the served runtime. (Torch only: the job keeps rdkit 2025.09.6 while the image locks 2026.03.6; see H10.) Resolver, before and after: `Because toxpred depends on torch==2.6.0 and torch==2.11.0 ... unsatisfiable`, then `numpy==2.2.6 rdkit==2025.9.6 torch==2.6.0 transformers==4.56.2`. `unified-baseline-v1.json` records the capture runtime and was not touched.

A guard (`test_predictor_runtime_pins.py`) now fails if pyproject, Dockerfile and constraints disagree; it fails against the old file with `pyproject 2.6.0, Dockerfile 2.6.0, ... constraints 2.11.0`. The guard says the pins agree, not that a version is right; that needs the golden suite.

### 5.4 `runtime-contracts`: credential policy

Left as is. The scheduled job runs the deterministic runtime tests, then a step that writes `not_evaluated` and **fails on schedule when `TOXAGENT_LIVE_RUNTIME` is absent** (P0-05: "a missing credential is not a green nightly"). That is the designed behaviour and the repository has no such secret (only `DOCKERHUB_*` and `FIREBASE_*`). Making it green would mean making it say something it does not know. See H1.

## 6. Defects found while tracing the job past its first failure

Rows 1 to 4 are checks that were configured and did not run; row 5 is what running them again exposed. All were found by running the job's steps, not by reading them.

| # | Defect | Effect | Fix |
|---|---|---|---|
| 1 | `run_benchmark.py`: `ROOT = parents[5]`, the repository root is `parents[4]`. The script moved from `benchmarks/` in `ce49f5d`. | `recorded_path` (the artifact's own test metrics) pointed at nothing, and `if recorded_path.exists()` **silently skipped the reproduction check** since 2026-09-08. Also `relative_to(ROOT)` crashed the run after the work on a relative `--out`, which is how CI calls it. | `parents[4]`; `--out` resolved; test |
| 2 | `test_split_manifest.py` looked in `benchmarks/manifests/`, which no longer exists, under `skipif(not exists)`. | The five tests that say whether the evaluation split was edited were **skipped, silently**. | Path corrected, skip removed (the file is tracked, so absence is a bug) |
| 3 | With defect 2 fixed, `test_content_hash_matches` **failed**: recorded `0f0a45cf...`, recomputed `864af82d...`. | The split manifest differed from what was frozen. | See below |
| 4 | `unified-ci.yml` installs `[dev]`; `run_benchmark.py` imports scikit-learn (extra `benchmark`). | The benchmark step would die on `ImportError` once artifacts exist. | `[dev,benchmark]` |
| 5 | With defects 2 and 3 fixed, `test_molecules_are_canonical_and_unique` still failed **on CI only**: `fast-pr (predictor)` installs with no constraints and got rdkit 2026.9.2. | In RDKit >= 2026.3.6, 2 of the 3473 split molecules (both Tox21, conjugated polyenes with stereo double bonds) have a different canonical SMILES than in the 2025.9.6 that wrote the split. hERG: 0 of 2690. The check only means something under the RDKit that froze the split. | The unit lane installs under `py310.txt` (section 7 shows the science is unchanged); which RDKit the split and the image should share is H10 |

Known limit of defect 1's fix: the reproduction check now runs, but it reports rather than gates. `run_benchmark.py` returns 0 whatever the comparison says, a missing reference file skips it, and a missing endpoint shrinks it. Making CI fail on a failed or skipped comparison is follow-up work.

Defect 3, investigated before touching anything. The hash matched at the commit that created the file (`ecfb6fd`, 2026-09-03) and stopped matching at the move (`ce49f5d`, 2026-09-08). The whole difference is one provenance string: `"loader": "backend.data.load_tox21 (...)"` became `"research.legacy_backend.data.load_tox21 (...)"`, a mechanical path rewrite. Molecules, labels and indices are unchanged, but `content_sha256` covers every field. Nothing cites the post-move bytes; the committed benchmark report cites `split_sha256 0f0a45cf...`, and no application code reads `loader`. So the string was put back and the file is **byte-identical to `ecfb6fd`**. Re-hashing would have changed the split's identity and left the report citing a hash no file has. This edits a frozen scientific artifact, so it is flagged in H9.

## 7. Scientific regression status

Under the CI-shaped runtime (torch 2.6.0+cpu, numpy 2.2.6, transformers 4.56.2, rdkit 2025.09.6; relative `--out`, 4 threads):

```
hERG   n=2690 auc=0.8372        Tox21  n=783 macro_auc=0.7594 (12/12 tasks)        ClinTox skipped: not served
reproduction vs artifact-recorded test metrics: PASS (tolerance 5e-3)
  herg.auc_roc        recorded=0.8372  recomputed=0.8372  delta=0.00002
  herg.pr_auc         recorded=0.8310  recomputed=0.8310  delta=0.00003
  tox21.macro_auc_roc recorded=0.7595  recomputed=0.7594  delta=0.00007
```

The same benchmark and golden suite under the other RDKit releases (torch 2.6.0 throughout):

| rdkit | Golden 1e-6 | Benchmark hERG AUROC / Tox21 macro AUROC | Reproduction check | Split canonical-form test |
|---|---|---|---|---|
| 2025.09.6 (baseline, pinned lane) | 7 passed | 0.8372 / 0.7594 | PASS | pass |
| 2026.03.6 (production image lock) | 7 passed | 0.8372 / 0.7594 | PASS | **fail** (2 Tox21 molecules) |
| 2026.09.2 (what an unpinned CI install gets) | 7 passed | not run | not run | **fail** |

These match the committed `benchmark_report.json`, generated 2026-09-03 (`generated_at`, from commit `918c785`), five days before the move that broke the check, so it was produced while the check still ran (the committed copy was later rewritten by the 09-08 move, which is why its `split_manifest` shows the new path), and the model manifest's own notes (0.837 / 0.760). Predictor suite, final: `284 passed` (unit, contract, golden; `TOXPRED_REQUIRE_GOLDEN=1`; no skips). `ruff check backend devops`: all checks passed.

Not run here, and unchanged from before: `scientific-regression` itself on a GitHub runner (the artifacts are not reachable from there, H2); the five PostgreSQL gate tests; ClinTox (its tokenizer is missing, `clintox-smilesgnn-v1` fails to load, as the baseline already recorded).

The benchmark outputs of these runs were written outside the repository. `results/benchmark_report.json` in the tree is still the 2026-09-03 one.

## 8. Public deployment readiness

**Do not start the public stack as it is.** Findings, all from read-only checks:

* `.env` sets `TOXAGENT_FLAG_CLAIM_REVIEWER_V1=0` and `TOXAGENT_FLAG_RELEASE_GATE_V1=0`. `user-ai.yaml` defaults both to 1, but Compose takes `.env` over the default. `docker compose ... config` (nothing started) resolves the public stack to `"0"` for both, with `TOXAGENT_RUN_DEADLINE_S=1800` and `TOXAGENT_TURN_DEADLINE_S=1500`. With both off, an answer passes the hard validator only, with no semantic review.
* Tailscale Funnel is **on** (this laptop's Funnel hostname, proxying `/` to `127.0.0.1:18080`; the hostname is left out because this repository is public). Any `./bin/toxagent up --public` publishes the API immediately.
* `.env` does not set `OPENCODE_BINARY_HOST_PATH`, but `bin/toxagent` falls back to `~/.opencode/bin/opencode`, which exists and reports 1.17.11, so the preflight would pass. (Running `docker compose config` directly, without the script, fails on that variable; that is the script's job, not a defect.)
* The frontend service publishes `${FRONTEND_PORT:-8088}:8080` with **no `host_ip`**, so it binds all interfaces (the gateway binds `127.0.0.1`).
* `claim_reviewer_v1` has `remove_by = 2026-12-23`. Its lifecycle needs a decision before the date, not after (see H6).
* `release_gate_v1`'s flag description still says a `partially_supported` claim gets a repair turn, which `1ea0dbf` changed.

## 9. Remaining blockers that need a human

Ordered by how much they block.

**H1. `runtime-contracts` live matrix.** Adding `TOXAGENT_LIVE_RUNTIME` is not enough: the step defaults `TOXAGENT_LIVE_BASE_URL` to `http://127.0.0.1:8000`, and a GitHub-hosted runner has no ToxAgent control or OpenCode there. It needs a reachable runtime, which on this setup means a public endpoint (what you asked me not to create), a self-hosted runner, or a stack started inside the job. Options: (a) provision one of those and the secrets; (b) make the credentialed step `workflow_dispatch`-only and keep the deterministic tests on the schedule, so a red schedule means a contract broke; (c) leave it red. Recommendation: (b) now, (a) when the live matrix is wanted. The live step has never run (it has failed at the credential check in every scheduled run the audit counted, 12 since 2026-09-28), so (b) loses no signal, but it changes what the nightly means, which is yours to decide.

**H2. Model artifacts for CI.** `MODEL_ARTIFACTS_URI` does not exist. Even once it does, `pyproject.toml` has neither `google-cloud-storage` nor `boto3`, and the downloader exits 0 on a missing URI, a malformed URI, an unsupported scheme and any remote-sync exception, `ImportError` included; the golden step then fails loudly because `TOXPRED_REQUIRE_GOLDEN=1` (so no false green). Needs: a storage backend and credentials, uploading the model weights (an outward publication), and the client library in the job. Until then `scientific-regression` is red for a stated reason. The artifacts are backed up locally (section 3).

**H3. The `partially_supported` policy of `1ea0dbf`.** It deliberately relaxed a safety gate for latency. Phase 0 aligned one test to the committed behaviour and made no judgement. Issues #53 and #72 (reviewer false-accept / false-block rates against human gold) are the evidence that would settle it. Meanwhile the flag description and `release_gate.py`'s docstring are stale.

**H4. Public site.** Decide whether it should be up. If yes, before `up --public`: reviewer and gate to 1 (remove the `.env` overrides so the defaults apply), a look at the `0.0.0.0:8088` bind, and the flag lifecycle (H6). If no, `tailscale funnel` should stop pointing at a dead port. Not done by me.

**H5. Off-machine backup.** Copy `~/toxagent-backups/phase0-20261215/` somewhere that is not this disk. When the stack is next up, take a logical dump with `./bin/toxagent backup --public` and schedule it; the only existing one is 9 KB from 2026-11-12.

**H6. Rollout flags.** 12 are past `remove_by` and 6 more expire on 2026-12-23. Untouched by constraint. `test_rollout_flags.py` passes anyway because it checks the 90-day window, not today's date.

**H7. Issues and branches.** No issue closed. The candidates in the audit (#59, #60, #61, #66, #69, #70, #58, PR #57) still need their acceptance criteria checked. No branch deleted; `origin/Agent_Benchmark` is cited by a report.

**H8. Environment.** `backend/control/.venv` is Python 3.13 and incomplete; CI is 3.10. Decide the supported local interpreter.

**H9. Frozen split.** Confirm that restoring `eval-split-v1.json` to its frozen bytes (rather than re-hashing it) is what you want, and whether `results/benchmark_report.json` should be regenerated now that the reproduction check runs again.

**H10. Which RDKit.** Three are in play: 2025.09.6 (baseline capture and the pinned CI runtime), 2026.03.6 (the image's `requirements.lock`), and whatever an unpinned install gets. Golden predictions agree under all three (section 7). Benchmark metrics were measured under two of them (2025.09.6 and 2026.03.6) and agree; they were not run under 2026.09.2. What is known to differ is the stored canonical form of two Tox21 SMILES. Options: keep the split frozen under 2025.09.6 and the lane pinned (this PR), move the image lock to 2025.09.6, or re-freeze the split under the image's RDKit, which changes its identity and invalidates the hash the committed report cites. Not done here.

**H11. An intermittent scheduler test.** `tests/integration/test_external_workers.py::test_a_saturated_report_worker_does_not_hold_up_a_question` failed once on CI for this PR (`1 failed, 494 passed`: `assert await report_worker.adopt() == 1` got 0) and passed on the re-run of the same commit, on the previous head of the same PR, and 20 of 20 times locally on SQLite. This PR changes nothing in `backend/control/src` or `tests/integration`. A plausible mechanism, not demonstrated: the slot is returned in a `done_callback` (`application/runs/scheduler.py:246`) that runs after the run's status has already become `COMPLETED`, so under load `adopt()` can still see the worker as full. Left alone; it needs a deterministic reproduction before anyone changes the scheduler or the test.

## 10. Not done, on purpose

No feature, no redesign, no flag removed or changed, no branch/worktree/volume/result deleted, no issue closed, no secret read into a commit, no workflow run triggered, no public service started, no model dependency changed in `pyproject.toml` or the Dockerfile. Documents the audit lists as out of date (section 4.2 of the audit) and the repository hygiene items are Phase 1 or later.

## 11. Reproducing, and what it cost

Commands used (from the repository root; the environments were throwaway, outside the repository):

```
python devops/release/handoff.py --check
python -m pytest devops/tests -q
( cd backend/control && python -m pytest tests/integration tests/e2e -q )     # Python 3.10, SQLite
( cd backend/predictor && TOXPRED_REQUIRE_GOLDEN=1 OMP_NUM_THREADS=4 python -m pytest -q )
PYTHONPATH=backend/predictor/src:backend/predictor python backend/predictor/evals/benchmark/run_benchmark.py --out <dir>
ruff check backend devops
```

The laptop has 4.9 GB of RAM and was already at ~3 GB, mostly the editor's extension host. Everything heavy ran one at a time under `nice -n 10 ionice -c3`, with `ulimit -v` and a timeout, `OMP_NUM_THREADS=4`, and the test environments on the scratchpad rather than in the repository. The Docker containers used for the volume copy were removed on exit.
