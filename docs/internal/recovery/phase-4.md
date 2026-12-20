# ToxAgent recovery, Phase 4: tracker hygiene

Stacked on Phase 3 ([phase-3.md](phase-3.md), PR #88). Plan: [plan.md](plan.md).
Branch `recovery/phase-4`, 2026-12-17. The only phase that acts outside the
repository, on a public tracker, so it was the most conservative one. The
verification itself is [tracker.md](tracker.md).

## Actions taken on GitHub

| Item | Action |
|---|---|
| PR #57 | Closed, with a comment: its head is an ancestor of `main` and its base branch is fully merged. The branch `fix/activity-identity-guards` still exists. |
| Issue #61 | Closed as completed, with a comment mapping every checkbox to code and a test. |

Both comments say they were written by Claude Code at the repository owner's request
and not by the account holder in person. No other issue or PR was commented on or
edited; no checkbox was ticked; no milestone was created or assigned; no branch was
deleted.

## What the re-check found

Of the seven issues the audit called probably closable, **one** met every acceptance
criterion (#61). Four have a decisive unmet item (#59, #60, #66, #70), one is met
except for a rollout-flag caveat (#69), and one is the owner's call (#58). The audit's
classification came from commit messages and comments, as it said; the criteria as
written are stricter.

## Reviewers, and a limit

Codex was the intended second reader and ran out of quota partway through this phase
(a usage limit with a reset at 4 PM). I switched to the Gemini lane, announced as such,
which cannot read files, so I pasted the issue text and the test bodies verbatim.
Resolved model `gemini-3.6-flash`, API backend. Only #61 and #69 had a second reader;
the others did not, and `tracker.md` says where I stopped checking.

## Not done

Milestones (the owner's reorganisation of 37 issues), ticking boxes, #58, and a
second Codex pass over the four issues left open once its quota returns.
