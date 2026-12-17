# ToxAgent recovery, Phase 1: the checks that exist must gate

Stacked on Phase 0 ([phase-0.md](phase-0.md), PR #85). Plan: [plan.md](plan.md).
Branch `recovery/phase-1`, 2026-12-17. No product behaviour changed.

Phase 0 found checks that were configured and did not run. This phase makes
sure the three that remained weak now fail when they should, and each guard was
checked against a synthetic version of the defect it guards.

## 1. The benchmark reproduction check can fail the run

Phase 0 restored the check; it still only printed PASS or FAIL. `run_benchmark.py`
returned 0 whatever the comparison said, a missing reference file skipped it, and
a missing endpoint shrank it.

`--require-reproduction` exits 1 when the check did not run, compared fewer than
the three required metrics, or left one outside the tolerance. The report is
written first, so the CI artifact still uploads. It refuses `--limit`. The
`scientific-regression` job passes it; the default behaviour is unchanged.

| Check | Result |
|---|---|
| `tests/unit/test_run_benchmark_gate.py` (five reasons it must fail, one that it holds) | pass |
| `--require-reproduction --limit 5` | refused with a message |
| End to end, baseline runtime (torch 2.11.0, rdkit 2025.09.6), full split | exit 0; hERG AUROC 0.8372, Tox21 macro AUROC 0.7594; reproduction PASS (deltas 2e-5, 3e-5, 7e-5); peak RSS about 1.4 GB |

Not run end to end: the failing path (it needs the reference file absent). It is
covered by the unit tests of `reproduction_failures()`, which `main()` calls and
turns into `return 1`.

For the owner (adds to H2): the reference file `pretrained_2head_herg_tox21_metrics.json`
is **not** in `predictor-manifest.yaml`'s file list, so the artifact bundle that
`MODEL_ARTIFACTS_URI` points to must include it, or the now-required comparison
will fail with "did not run". That is correct behaviour, but it should not
surprise anyone.

## 2. A route check for the in-app docs

Phase 0 had to exempt `frontend/src/features/docs/content/` from the handoff
scanner, which removed any check on those links. On inspection the frontend
already tested `/docs/<slug>` links; the gap was the other routes
(`/settings`, `/analyze`: 3 of 10 links).

`articles.test.ts` now asks the real router (`matchRoutes(router.routes, ...)`)
for every root-absolute link, and asserts that the router can answer no, so a
catch-all route could not make the test vacuous. Mutation check: a link to
`/settngs` fails it (`intro links to /settngs: expected null not to be null`).
`eslint` and `tsc --noEmit` are clean.

## 3. The intermittent scheduler test (Phase 0, H11): cause found

Phase 0 offered a hypothesis and left it. It is now demonstrated, and it is not
a scheduler bug.

* The handler commits `COMPLETED`; the test sees that and calls `adopt()`; but the
  run's task is still finishing its own cleanup, and a worker's slot
  (`max_in_flight`) is the task (`in_flight` counts tasks that are not `done()`),
  not the status. So `adopt()` correctly returns 0.
* Reproduced deterministically: with a 0.3 s window after the commit, the original
  test fails at `assert await report_worker.adopt() == 1` (`0 == 1`) every time.
  The window is the database round trip: tiny on SQLite (20 of 20 passes on the
  laptop), wide enough on CI with PostgreSQL to hit once.
* Fix, test only: wait for the worker to go idle before the second `adopt()`, and
  a new test holds the window open and asserts the behaviour (COMPLETED on record,
  slot occupied, then free). The fixed test passes under the same injected window;
  the original does not. The scheduler is unchanged.

| Check | Result |
|---|---|
| `tests/integration/test_external_workers.py` | 8 passed |
| fixed test under the injected window | pass |
| original test under the injected window | fails at the same assertion |
| `ruff check backend devops` | clean |

## Review of this phase

An independent review of the Phase 1 diff by Codex, resolved model **gpt-6.2-sol**
at reasoning effort **high** (verified from the session record; the earlier plan
critique ran at `low`). Five findings, each checked before use:

| # | Finding | Verified | Outcome |
|---|---|---|---|
| 1 | The gate passes a Tox21 macro computed over 11 of 12 assays (delta 0.0007 < 0.005) | yes, `n_tasks_scored` is recorded but was not compared | fixed: counts recorded, mismatch fails |
| 2 | Reference metrics read from the checkout's `.data/models`, weights from `MODELS_ROOT` | yes, `bootstrap.py:71` vs `run_benchmark.py` | fixed: both from `MODELS_ROOT` |
| 3 | The docs link test missed `/docs/missing?from=intro` and the `<...>` link form | yes, mutation reproduced it | fixed |
| 4 | The new worker test returns before the second run's task is done, racing database disposal | plausible, closed the window | fixed in both worker tests |
| 5 | The job installs no storage SDK, so a `gs://` or `s3://` URI is swallowed by the downloader | yes, already recorded as part of H2 | not fixed here: which storage backend is the owner's decision |

After the fixes: gate tests 7 passed; worker tests 8 passed in three consecutive
runs; docs test 9 passed; end to end with `MODELS_ROOT` outside the repository,
exit 0, reproduction PASS, 12 of 12 assays.
