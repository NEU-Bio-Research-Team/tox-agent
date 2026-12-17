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

## H3: `strict-reviewed-v2`, where a partly supported claim blocks (PR "Phase 9")

**Before.** `partially_supported` did not block under any policy (`1ea0dbf`, for
latency). The set lived in one constant, `BLOCKING_VERDICTS`, shared by the legacy gate
and `strict-reviewed-v1`; widening it would have changed the study arms' protocol
silently. `evals/reviewer_agreement.py` meanwhile counted `partially_supported` as
blocking whatever was deployed, so it measured a rule no deployment used.

**After.**

* A new policy `strict-reviewed-v2` (`TOXAGENT_RELEASE_POLICY`). Its table of
  dispositions is v1's; the difference is the verdict rule: `not_supported` **and**
  `partially_supported` block, get the one bounded repair (correct, narrow or remove),
  and a claim still blocked after it is withheld as `partial_facts`/`blocked`; neither
  the original nor the repaired candidate is served. The blocking set is hashed into
  the policy's identity (`rules.blocking_verdicts`), so a recorded result names it.
* v1 is untouched: `BLOCKING_VERDICTS` is still `{not_supported}` and the v1 and
  hard-only policy hashes are pinned to the values recorded before v2 existed
  (`5b4bd98a…`, `42aa27ec…`). The study arms still require `strict-reviewed-v1`.
* The gate reads the blocking set from the declared policy
  (`blocking_verdicts_for`); a verdict outside the reviewer's vocabulary counts as *no
  verdict* (so it cannot pass as a verdict that did not block). It could not occur
  today, since the tool restricts the vocabulary.
* `declared_policy()` refuses v2, as it refuses v1, without the reviewer and the v2
  draft. The review-time reserve counts v2 as a reviewed run.
* `evals/reviewer_agreement.py` takes `--policy` (default `TOXAGENT_RELEASE_POLICY`,
  and an error if neither is set) and reports which policy and blocking set it
  measured. `agreement()` defaults to v2, the set it used to count.

**Tests.** `tests/unit/test_release_policy_v2.py` (14) and
`tests/e2e/test_strict_release_v2.py` (8, through the HTTP API on the scripted
runtime): `not_supported`, `partially_supported` narrowed by the repair (published),
`partially_supported` unresolved after the repair (withheld, nothing served), a repair
that submits nothing, `cannot_judge`, a reviewer that fails or submits nothing, a fully
supported answer (no repair), and the same `partially_supported` verdict **published
under v1**. Replacing v2's set with v1's fails 7 of them.

**Not done.** The measurement the decision asks for (loss of required information,
latency, false accepts and blocks) needs the SME gold of #53/#72, which does not
exist; v2 adds a repair turn and a second review (~60 s, the cost `1ea0dbf` removed)
for each partly supported claim. The latency trade has not been revisited. Under the legacy policy `release_decision` still
returns "release" with a label when the reviewer produced no usable verdict; under
v1 and v2 that same decision is overruled by the policy table (`not_completed` and
`incomplete` are `partial_facts`), which is why v2 does not publish an unreviewed
answer. Compose does not forward `TOXAGENT_RELEASE_POLICY` yet; that is the H4
follow-up.
