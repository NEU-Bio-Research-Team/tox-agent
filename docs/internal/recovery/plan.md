# ToxAgent recovery: plan for Phases 1 to 6

Status: **derived, with the scope accepted for this review.** The owner defined only Phase 0
([phase-0.md](phase-0.md)) and asked for the remaining phases to be carried out
one after another. Nothing defines them, so these are derived from the audit
([PROJECT_STATUS_2026-12-15.md](../PROJECT_STATUS_2026-12-15.md), section 6 and
sections 3 to 5) and from what Phase 0 found. Codex accepted this scope on
2026-12-17 when asked to decide the outstanding questions; this does not claim
that the phases were approved in advance or that their PRs have been merged.
The decisions and their implementation status are in [decisions.md](decisions.md).

## Standing constraints (from Phase 0, unless the owner lifts them)

* Feature freeze: no new capability, no architecture redesign.
* Never delete branches, worktrees, volumes, benchmark results, backups, or rollout flags.
* Do not close an issue or PR without verifying its acceptance criteria against code and tests.
* No credentials, `.env` values or hostnames in commits, PRs or comments. The GitHub repository is public.
* Do not start the public API (Tailscale Funnel is on and would expose it).
* Do not weaken a scientific check to get a green build. Atomic commits; one PR per phase, stacked on the previous one.
* The laptop has 4.9 GB of RAM: heavy work one at a time, niced, in throwaway environments outside the repository.

## Phase 1: the checks that exist must gate

Phase 0 found four checks that were configured and did not run. This phase
closes the class: a check that is skipped, or that reports without failing, is
the same failure as no check.

1. `run_benchmark.py --require-reproduction`: exit non-zero when the reference
   metrics are missing, the comparison fails, or an expected endpoint is absent;
   the `scientific-regression` job uses it. (Today the script returns 0 whatever
   the comparison says.)
2. A real route check for the in-app docs, replacing the blanket skip Phase 0
   had to add: every root-absolute link in `frontend/src/features/docs/content/`
   must name a route that exists.
3. The intermittent scheduler test (Phase 0, H11): find the cause with a
   deterministic reproduction before changing anything.

Exit: each guard fails against a synthetic version of the defect it guards.

## Phase 2: documentation matches the code (no behaviour change)

1. Move the three root `ToxAgent_Agent_*.md` into `docs/internal/archive/` (git mv; they stay excluded from handoff) and repair the link that points to them.
2. Correct the documents the audit lists as out of date (its section 4.2), from the code and not from memory. Where code and docs differ because of an unmade **policy** choice (flags default off in code, on in `user-ai.yaml`, off again in `benchmark.yaml`), document the three profiles as they are and choose none.
3. Regenerate generated documents where a flag description changes.

Exit: `check_docs.py`, `handoff.py --check` and the devops tests pass; no change under `backend/*/src` other than docstrings and flag description strings.

## Phase 3: rollout-flag lifecycle, inventory and decision record

`flags.py` enforces `remove_by <= added_on + 90 days`, so a flag cannot be
"extended with a reason" without rewriting `added_on` (falsifying history) or
adding an exceptions mechanism (a policy). Therefore this phase **changes no
dates and deletes no flag**.

1. `docs/internal/recovery/flags.md`: per flag, the code default, the `user-ai.yaml` and `benchmark.yaml` defaults, the tests that exercise ON and OFF, and what removing it would take.
2. A read-only report of overdue and soon-to-expire flags (exit 0), so the number cannot go stale in a document.
3. Where a flag has no OFF-path test, add one that pins the current behaviour (tests only). Phase 2 found that the ON path of `external_worker_mode` cannot be started from the checked-in `external-workers.yaml` (it has never loaded); record that against the flag.

Exit: every expired flag has a recorded, evidence-backed disposition proposal; the choice between remove, promote and exception is the owner's.

## Phase 4: tracker hygiene (GitHub; outward-facing, reversible)

1. For each candidate in the audit (3.1): read the acceptance criteria, verify each against code and tests, write the result to a document, then comment with evidence and close **only** items where every criterion holds. Anything unverifiable stays open with a comment naming what is missing. #58 is the owner's call.
2. PR #57: verify its head is an ancestor of `main`, then say so.
3. Milestones: not applied; reorganising 37 open issues is the owner's call (see `tracker.md`).

Exit: every closed item has an evidence comment.

## Phase 5: operations and supply-chain

1. Triage the Dependabot alerts GitHub reports on push (read-only first). No blind bump of packages the model artifacts depend on (torch, transformers, rdkit, numpy).
2. Restore drill. `devops/ops/restore_drill.sh` already proves dump-and-restore onto a different empty PostgreSQL; run it, and separately restore the Phase 0 cold copy into fresh isolated storage with no published ports (PostgreSQL 16), check schemas and representative reads, then remove it. Output stays out of public artifacts.
3. A read-only public-readiness check that prints the **resolved** reviewer, gate, deadline and bind settings, using approved fields only. It is not wired into `up --public` (that is the owner's decision, H4).

Exit: restore drill recorded; triage table in the report.

## Phase 6: scientific status (documentation only)

One document that separates (a) historical results with their original runtime and provenance, (b) results Phase 0 reproduced today, with runtime, and (c) results waiting on external data: SME gold (#51, #52, #53, #72), the ClinTox tokenizer, the grading packets `lab-1` and `lab-pe-1`, #36, #50 and #78, #56, #64. No new experiments.

Exit: the status page names the measured results reproduced with a command and
runtime, identifies the historical reports as historical, and names work waiting
on data. This is a report-level inventory, not a claim that every individual
scientific statement in the repository has been checked or labelled. The original
derived exit required every claim in `docs/results/` to have a reproducible
command or a pending label; that broader criterion has not been demonstrated.

## Decisions and actions outside the phases

The policy choices for H1–H10, the flag lifecycle, issues, dependencies and
milestones are recorded in [decisions.md](decisions.md). A decision is not an
implemented change: the PRs remain unmerged, and the external infrastructure,
backups, GitHub issue changes and product fixes described there remain to be done.
`CHANGELOG.md` and `VERSION` still require a release decision; the lab packets
and SME gold still require the people who hold or grade them.

## Review of this plan

Independent critique by Codex, resolved model **gpt-6.2-sol** at reasoning effort **low** (the provider and model in `~/.codex/config.toml`; not the `gpt-5.6-terra` high the machine notes describe). Each finding was checked against the code first:

* Accepted, verified: the 90-day rule makes "extend `remove_by`" impossible without rewriting `added_on` (Phase 3 changed); `run_benchmark.py` returns 0 whatever the reproduction comparison says (Phase 1 item 1); the blanket root-absolute skip removed the route guarantee (Phase 1 item 2); the restore drill must be isolated and not published (Phase 5); the phase-0 report cited a wrong date and overclaimed on RDKit (corrected in PR #85).
* Accepted as owner decisions, not done by a phase: whether `up --public` should refuse (H4), evidence comments and milestones on a public tracker (Phase 4 is limited to verified items), off-machine backup (H5).
* Not adopted: none rejected outright.
