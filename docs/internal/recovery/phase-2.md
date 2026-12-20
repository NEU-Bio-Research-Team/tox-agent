# ToxAgent recovery, Phase 2: documentation matches the code

Stacked on Phase 1 ([phase-1.md](phase-1.md), PR #86). Plan: [plan.md](plan.md).
Branch `recovery/phase-2`, 2026-12-17. No product behaviour changed: the only
code edits are a module docstring and the text of one flag description (and the
generated matrix that copies it).

## What changed

| Item | Change |
|---|---|
| Root clutter | The three `ToxAgent_Agent_*.md` (6,051 lines) moved to `docs/internal/archive/` with `git mv`, names unchanged. The architecture note's two links, the doc checker's exemption (it matches a repo-relative path) and one textual reference were updated. |
| `docs/agent-layer/running.md`, `README.md` | Said "all flags default to off" and "not on by default". Now describe the three profiles as they are, computed from the files: `flags.py` (22 of 24 off; `runtime_profile_selector_v2` and `normalized_usage_v2` on), `user-ai.yaml` (20 flags, all on), `benchmark.yaml` (12 flags, all off). No profile is chosen as the policy. The full flag table is a link to the generated capability matrix. ChEMBL names removed (the live provider is PubChem). |
| `release_gate.py` docstring, `release_gate_v1` description | Said `partially_supported` blocks; since `1ea0dbf` it is recorded and does not. Matrix regenerated with the project's own `--write`; `--check` clean. |
| `docs/research/status.md`, `hypotheses.md` | Brought from 2026-10-30 to 2026-12-17 from the commits `b623b6a`, `9ba266d`, `694fc23`, the stop-reason enum (nine, not eight), the procedure allowlist (seven), and the 2026-11-07 pilot report, which the page never mentioned. Measurements keep their dates. |
| `README.md`, `docs/how-to/operations.md` | The user-AI and public stacks were not described. Added, with what `--public` actually publishes and the `backup`/`restore` limits. |

Not changed: `CHANGELOG.md` and `VERSION` (a release decision, for the owner).

## How the claims were checked, and what that found

These documents make statements about system behaviour, so I did not trust my
own reading. Two rounds of an independent fact-check (Codex, `gpt-6.2-sol`,
effort `high`, verified from the session record) ran over the diff. Every finding
was checked against the code, compose files, git history or the cited report
before it was used.

| Round | Claims checked correct | Findings | Verified and applied |
|---|---|---|---|
| 1 | 77 | about 23 | all but a few stylistic ones |
| 2, on the corrected text only | 111 | about 12 | all that concerned text I wrote or rewrote |

The mistakes it caught were mine, and worth naming:

* I summarised the 2026-11-07 pilot after reading **80 of its 166 lines**. The
  second half says both full-layer runs were re-run with larger limits and
  completed (one `reviewed`, one `released_with_unresolved_review` with a
  factor-1,000 unit error), so my "ended with no answer" was wrong.
* I wrote that the model never called a scientific procedure in a recorded live
  run. The 2026-11-07 traces hold completed calls (7 in the Terra set, 1 in the
  Luna set); it was the 29 arm E turns of 2026-10-29 that never did.
* I wrote that `--public` "publishes nothing by itself". It also publishes the
  frontend on port 8088 on all interfaces.
* I called the pilot "the first comparison on real compounds"; a 2026-09-30 run
  had already compared the predictor with the same web systems.

Residual known imprecision, left because it is inherited text outside the claims
this phase touched: `release_gate.py` says `cannot_judge` "does not block", but
under `strict-reviewed-v1` it makes the review incomplete and partial facts are
published instead of the full candidate.

## Findings about the code and the repository (none fixed here)

1. **The PubChem provider cannot be switched off by a supported setting.**
   `_env` turns an empty value into the default (`pubchem`); any other value but
   `pubchem` raises at startup; only a whitespace-only value works, by accident of
   `strip()`. The compose files do not forward `TOXAGENT_COMPOUND_PROVIDER` anyway.
   Matters for a benchmark that must be frozen.
2. **`devops/compose/external-workers.yaml` does not load, and never has**: it was
   added on 2026-09-14 (`a3ee63a`) extending a root `compose.yaml` that had moved
   six days earlier (`314261b`). `docker compose config` fails with
   `open /home/compose.yaml`. The ON path of the expired flag `external_worker_mode`
   cannot be started as committed.
3. **The public stack's frontend is a second way to the API.** Published on
   `${FRONTEND_PORT:-8088}` on all interfaces, it proxies `/v1/` and `/health/` to
   the control plane without the gateway's route limits. Sharper than Phase 0's H4.
4. **`restore` has no `--public` form** and `backup --public` is not matched by a
   documented restore. A restore drill exists (`devops/ops/restore_drill.sh`), but
   it restores between two throwaway containers and does not cover the public
   project.
5. `backend/control/evals/reviewer_agreement.py` still counts `partially_supported`
   as blocking, as the gate did before `1ea0dbf`, so its false-accept and
   false-block figures would not describe today's gate.
6. The 2026-11-07 pilot report is **not in Git**: `.gitignore` ignores `results/`.
   Anything that cites it (`status.md` now says so) cannot be followed from a clean
   checkout.
7. The `providers` field of the procedure tool still gives `chembl` as an example.
   It is part of the tool schema, so changing it moves pinned hashes; left alone.

## Checks

`check_docs.py` OK; `handoff.py --check` 0 undecided; `devops/tests` 100 passed;
capability matrix `--check` clean and its tests passed (74 across matrix, flags
and release-gate unit tests); `ruff` clean.
