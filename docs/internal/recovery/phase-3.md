# ToxAgent recovery, Phase 3: rollout-flag lifecycle, inventory and decision record

Stacked on Phase 2 ([phase-2.md](phase-2.md), PR #87). Plan: [plan.md](plan.md).
Branch `recovery/phase-3`, 2026-12-17. Changes no flag, no date, no default, and
deletes nothing. The record itself is [flags.md](flags.md).

## What was done

| Item | Result |
|---|---|
| Inventory of all 24 flags | Defaults in code and in the two compose overlays, consumers in `src`, removal conditions quoted, and the state of each OFF path, for the twelve overdue ones. |
| A report that cannot go stale | `backend/control/scripts/flag_report.py` prints days to `remove_by` and the three profile defaults; read-only, exits 0. 5 unit tests. |
| OFF-path test where one was missing | `decision_loop_v1`: the tool is not offered with the flag off (mutation-checked). |

## What it found

1. **Why they are overdue.** The 90-day rule caps how long a flag may be *scheduled*
   for and nothing enforces the date: only the effective-product endpoint reports
   `expired`, and no test or gate reads it. Of the twelve, seven were scheduled for
   exactly the cap (their date cannot move without rewriting `added_on`), two have one
   day of slack (already past), and three can legally move, to 2027-01-26 or
   2027-02-05. Most `removal_condition`s wait for a pilot, an eval pack or a graded
   study, or for a deployment fact; I found no recorded result meeting any of them.
2. **Two flags gate no product behaviour**: `evidence_pipeline_v2` and `router_v2` are
   read by no code under `backend/control/src`, and have not been since `3536046`
   (2026-09-13), where they were declared. They are reported by the effective-product
   endpoint and folded into its hash, they sit in both compose overlays, and all 36
   recorded manifests hold them as false; a manifest that differed in them would be
   refused on resume. Found by searching all of `src`, including `tool_profiles.json`,
   and ruling out dynamic reads (the only one, `tools/bootstrap.py`, takes its names
   from `tool_profiles.json`, which names neither).
3. **`external-workers.yaml` has never loaded**: added 2026-09-14 extending a compose
   file that had moved six days earlier. The ON path of `external_worker_mode` cannot be
   started as committed.
4. The `WS0x` plan the conditions cite is not in the tree but is in git history.

## Not done, on purpose

Deleting the two inert flags; any date change; the exceptions mechanism of option B;
an OFF test for `normalized_usage_v2` (it needs a runtime fake) and for the environment
wiring of `runtime_profile_selector_v2`. The choice among options A, B and C in
`flags.md` is the owner's.

## Checks

`test_flag_report.py` and `test_rollout_flags.py`: 58 passed; the new OFF test passes
and fails when its assertion is inverted; `ruff` clean; `check_docs.py` and
`handoff.py --check` pass.

## Review

An independent fact-check of `flags.md` and this report (Codex, `gpt-6.2-sol`, effort
`high`, verified from the session record): 92 claims confirmed and 14 findings, each
checked against the code or git before use. It corrected mistakes of mine that changed
conclusions: I had written that nothing looks at the calendar (the endpoint does), that
a date cannot be extended (three can), that the `WS` plan cannot be read (it is in git
history), that the flags are "inert" without saying they still feed the manifest hash,
that issue #75 relates to `external_worker_mode` (it concerns bounded evidence workers),
and that the overlay broke on 2026-09-08 (it never loaded). It also recomputed six
consumer counts (I had counted comments).
