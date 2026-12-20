# Follow-up work from the owner decisions

Each section is one PR stacked on [decisions.md](decisions.md). A decision there is
not an implemented change; this file says what each follow-up actually did, what it
ran, and what it left. Written as the work lands, 2026-12-17.

## H1: the live runtime matrix is its own manual job (PR "Phase 8")

**Before.** `runtime-contracts` ran the deterministic tests *and* the credentialed
OpenCode matrix on the weekly schedule. Without the credential the schedule failed
(honest), but a manual dispatch without it wrote `not_evaluated` and **exited 0**, so
a green manual run could be read as a live pass.

**After.**

* `runtime-contracts` is renamed "(deterministic tests only)", runs the three
  deterministic test files, holds no live credential, and writes a step summary saying
  the live matrix was not evaluated. It is expected to be green on the schedule.
* `live-runtime-matrix` is a new job, `workflow_dispatch` with the boolean input
  `live_matrix` (default false) and no schedule. It runs
  `devops/ops/live_matrix_gate.py preflight` first: a missing flag, base URL or token,
  or a runtime that does not answer HTTP, writes `status.json` as `not_evaluated` and
  **fails the job on every event**. After the evaluation `finalize` records `passed` or
  `failed` from the runner's exit code and never relabels a `not_evaluated` run. The
  token is read from the environment and not printed or written.
* Deterministic and live results are separate jobs with separate artifacts
  (`eval-live`), so a green weekly run cannot be read as a live pass.

**Tests.** `devops/tests/test_live_matrix_gate.py` (14): each missing credential, a
blank one, the flag not `1`, an unreachable runtime, a ready run, `finalize` for 0 and
non-0 and for a `not_evaluated` record, no token in output, and the workflow's shape
(the live job's condition has no `schedule` and requires the input, the weekly job has
no `TOXAGENT_LIVE` and no `evals.runner`, preflight precedes the runner, no
`continue-on-error` or `exit 0` in the live job). A mutation that put `schedule` back
in the live job's condition failed the test. The devops CI lane now installs `pyyaml`
so the workflow tests cannot skip.

**Not done / needs the owner.** No live run was made: no private runner or job-local
runtime and credentials exist, so dispatching the job today fails with `not_evaluated`,
which is the intended result. Whether the three secrets stay as repository secrets is
the owner's call.
