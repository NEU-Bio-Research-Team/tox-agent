# ToxAgent: project status, open work and documentation map

Snapshot of 2026-12-15, `main` at `0b3d3c0` (last commit 2026-11-13).

**How to read the confidence here.** "Verified" means a command was run or the
code was read on this date. Issue classification comes from commit messages,
issue comments and targeted code checks, not from re-testing each acceptance
criterion. Re-check an issue's criteria before closing it.

## 1. Broken or risky today

| # | Finding | Evidence | Next step |
|---|---|---|---|
| 1 | The public site loads but its API is down (502) | `https://tox-agent.web.app` 200; `/health/ready` on the Funnel host 502; no `toxagent-public` containers (volumes still exist) | If unintended: `./bin/toxagent up --public` |
| 2 | CI on `main` has been red since 2026-11-13; all 12 scheduled runs since 2026-09-28 failed | Section 2 | Fix before any other change |
| 3 | 12 of 24 rollout flags are past `remove_by`; 6 more expire 2026-12-23 | `platform/flags.py`. `test_rollout_flags.py` passes anyway: it checks the 90-day window, not today's date | Per flag: delete the old path, or extend with a reason |
| 4 | The public/user-AI stack turns the agent flags **on**, while code and docs say **off by default** | `devops/compose/user-ai.yaml` defaults them to `1` (since `fa71a5f`, 2026-11-07) | Decide which is the policy, then align docs |
| 5 | This machine's `.env` turns **off** the claim reviewer and the release gate | `TOXAGENT_FLAG_CLAIM_REVIEWER_V1=0`, `TOXAGENT_FLAG_RELEASE_GATE_V1=0`; deadlines 1800 s / 1500 s | Confirm this is intended: with both off, answers pass the hard validator only, with no semantic review |
| 6 | Benchmark raw results exist only on this laptop | `.data/benchmarks/` is gitignored; the reports in `docs/results/` cite it | Archive it off the machine |
| 7 | One backup of the public database, from 2026-11-12, 9 KB | `backups/` | `./bin/toxagent backup --public` once the stack is up, and schedule it |

## 2. Why CI is red

| Job | Cause | Fix |
|---|---|---|
| `supply-chain`, `pinned-artifacts` | False positive: in-app routes such as `/docs/reading-results` in `frontend/src/features/docs/content/*.md` are read as file links by `devops/release/handoff.py` (since `af96786`) | Skip links starting with `/` |
| `control-integration` | Stale test (reproduced 3/3): `1ea0dbf` deliberately stopped `partially_supported` from triggering a repair; `tests/e2e/test_fixed_workflow_arm.py` still expects one | Update the test |
| `scientific-regression` (weekly) | `research/constraints/py310.txt` pins `torch==2.11.0`, `backend/predictor/pyproject.toml` pins `torch==2.6.0`, so pip cannot install. Golden parity therefore has not run | Align the pins; then check the `MODEL_ARTIFACTS_URI` secret |
| `runtime-contracts` (weekly) | By design: fails when the live-runtime credential is absent | Add the secret, or stop running it on a schedule |

## 3. Open GitHub work: 38 issues, 1 PR

No checkbox is ticked in any open issue, so the tracker does not reflect the code.

### 3.1 Can probably be closed (7 issues, 1 PR)

| Item | Reason |
|---|---|
| #59, #60, #61 | Measurement layers, claim dependencies, researcher values: comments say done, merged via PR #79 |
| #66 | Six scientific procedures, `694fc23` |
| #69 | Goal contract, `application/investigation/goal_contract.py` |
| #70 | Gap-driven loop and stop reasons, `9ba266d`, `17a7f71` |
| #58 | The 2026-10-28 source document was never found and the proposal was removed on 2026-10-30. Owner's call |
| PR #57 | Its head `025db84` is already in `main` |

### 3.2 Engineering mostly done, waiting on human or external data (8)

| Issue | Missing |
|---|---|
| #36 | Re-run `ACT-D2` with the SAIR dataset |
| #50 | Four arms run; arm C is redefined by #78 |
| #51, #52 | 24 pilot cases with SME-verified gold |
| #53, #72 | Reviewer false-accept / false-block rates against human gold |
| #56 | Scientific freeze and report |
| #64 | H1 paired cases and the representation ablation (vocabulary exists) |

### 3.3 Partly built (10)

| Issue | Remaining |
|---|---|
| #43 | Full-text fetch as an agent tool; retrieval recall |
| #44 | Live activity tools, blocked by #54 |
| #47 | Gate exists; verify acceptance (and see row 5 of section 1) |
| #62 | Commit note: three fallback causes still share one label |
| #63 | Case view exists; acceptance not verified |
| #67 | Six skills exist; content contract and latency/benefit measurement not found |
| #68 | Four routes work; routing error rate unmeasured |
| #71 | Policy built; comparison against three controls not run |
| #73 | `partial_facts` disposition exists; six-section assessment and information-loss numbers not verified |
| #74 | Phase budgets done; quality-cost curve at 3+ budgets not done |

### 3.4 Not started, as far as found (13)

| Track | Issues |
|---|---|
| Predictor scientific base | #39 SAIR aggregation audit, #40 split views, #41 uncertainty and applicability, #42 endpoint compatibility |
| Activity model | #48 baseline tournament (B0-B3.5 exist), #49 gate policy benchmark, #54 admission and serving, #55 XAI benchmark |
| Agent research | #65 H2 study, #78 generic agent with code execution |
| Deliberately deferred | #75 workers, #76 durable resume, #77 caches and model routing |

### 3.5 Work that is not in any issue

- Frontend redesign leftovers (`docs/plans/frontend-design-unification-2026-11-13.md` §12.4): investigation board, report blocks, run trace, activity card and composer are restyled by token only; batch results as a table; automated accessibility check; review of the Vietnamese copy; dual-tone logo; save-to-session, ChatGPT sign-in, OCR and streaming never exercised live.
- Grading packets still to be sent to the chemistry lab: `lab-1` (`backend/control/evals/investigation/runs/pilot-2026-09-25/packets/`) and `lab-pe-1` (`.../predictor-error-2026-09-30-budget900/packets/`).
- ClinTox stays unavailable: the original tokenizer is missing (restore it or retrain).

## 4. Documentation map

### 4.1 Current

`README.md` (local setup only; says nothing about the public stack or user AI
connections), `docs/agent-layer/architecture.md`,
`docs/agent-layer/ai-connections.md`, `docs/how-to/public-local-backend.md`,
`docs/reference/` (the capability matrix and architecture inventory are
generated and test-enforced), `docs/adr/`.

### 4.2 Out of date

| Document | Problem |
|---|---|
| `docs/research/status.md` | Dated 2026-10-30. Lists per-claim verification, discriminating-action selection and unused procedures as open; `b623b6a`, `9ba266d`, `694fc23` (2026-11-07) changed all three |
| `docs/research/hypotheses.md` | Says H3 cannot be tested because action selection is not implemented |
| `docs/agent-layer/running.md` | Flag table is incomplete; names `get_chembl_activities` and `TOXAGENT_CHEMBL_PROVIDER`, neither of which exists any more |
| `docs/agent-layer/README.md` | "Not on by default" contradicts `user-ai.yaml` |
| `application/investigation/release_gate.py` docstring | Says `partially_supported` blocks; the code says it does not |
| `CHANGELOG.md`, `VERSION` | Stop at 1.0.0 (2026-09-07) |
| `docs/how-to/operations.md` | Does not cover the public stack |

### 4.3 Historical: keep, but do not read as a to-do list

`docs/results/`, `docs/internal/audit/SYSTEM_ISSUES_VI.md` (audit of 2026-09-08),
`docs/plans/ui-main-local-backend-tunnel-2026-11-12.md` (executed, with
Tailscale instead of Cloudflare).

### 4.4 Clutter

- Three `ToxAgent_Agent_*.md` files at the root: 6,051 of 21,990 tracked Markdown lines. Move to `docs/internal/archive/` (still excluded from handoff) and fix the link from `docs/agent-layer/kien-truc-va-co-so-nghien-cuu.md`.
- `graphify-out/`: 315 MB with many dated snapshot reports. Ignored by git and rebuildable; prune old dated folders.

## 5. Repository hygiene

- 27 local branches are fully merged into `main` and can be deleted.
- Unmerged: `origin/Agent_Benchmark` (1 commit, `39a4385`, cited by the ToxBench pilot report: keep or archive first), `origin/finetune` (2), `origin/frontend` (1), `origin/improvement_plan` (1), local `backup-before-rollback-*` (1).
- Extra worktrees: `~/tox-agent-deploy` (old commit `f008caa`, has a `.data` link) and `~/.cache/toxagent-bench/wt`.

## 6. Suggested order

1. Decide whether the public site should be up; back up its database.
2. Get CI green (section 2). Small, local changes.
3. Settle the flags: one policy for defaults, then delete or extend the 12 expired ones.
4. Close section 3.1; merge the rest of the tracker into three milestones: *product stable*, *research pilot*, *predictor science*.
5. Update the documents in 4.2 and archive the three root files.
6. Pick **one** research dependency to unblock: SME gold. Until it exists no agent number is about toxicology, so more mechanisms (#73, #75-#78) add surface without adding evidence.
