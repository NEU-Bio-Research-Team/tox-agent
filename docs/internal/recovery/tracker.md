# Tracker verification: the audit's "can probably be closed" list

2026-12-17, `main` at `0b3d3c0`. The audit (section 3.1) listed seven issues and one
PR as likely closable and said to re-check each one's criteria before closing. This
is that re-check. A box counts as met only if code does what it says **and** a test
asserts it; a box that needs a measurement or a human judgement is not met.

The subsequent decisions on #60, #69 and milestone grouping are in
[decisions.md](decisions.md); the GitHub actions below are the original snapshot.

## Result

| Item | Outcome | Why |
|---|---|---|
| PR #57 | **Closed** | Verified by git alone: its head `025db84` is an ancestor of `main` (via #79 and #80, 2026-10-30), and its base branch is fully merged too. No branch was deleted. |
| #61 | **Closed** | Every box met by code and test; evidence in the closing comment. |
| #59 | Left open | Two boxes unmet (below). |
| #60 | Left open | One box unmet as written (below). |
| #66 | Left open | Contradiction with "every arm has the same procedure access". |
| #69 | Left open | Every box met, but "every run has a contract" holds only where a flag is on. |
| #70 | Left open | Not the loop the issue describes. |
| #58 | Not touched | The owner's call: its source document was never found. |

37 issues remain open (was 38). Nothing was commented on except the two closed items,
and no issue body was edited (the audit's "no checkbox is ticked in any open issue"
is still true).

## How it was checked

I mapped each checkbox to code and to a test and **read the test bodies**, not their
names (a first pass by name alone would have been wrong in places). I ran the cited
tests: `test_measurement_value.py`, `test_claim_dependencies.py`,
`test_researcher_values.py` and `test_case_revision_through_the_product.py`, **75
passed**. Codex, the usual second reader, was out of quota for this phase (a usage
limit until 4 PM); the fallback lane was Gemini (`gemini-3.6-flash`, API backend),
which cannot read the repository, so it read the issue text and the test bodies
pasted verbatim. It judged #61 and #69 "close only with a caveat"; its gaps were
mostly evidence I had not pasted, and I checked the two that were real (the time
field, and where the allowed actions come from). #59, #60, #66 and #70 had no second
reader: for each I stopped at the first decisive unmet box and did not check the rest.

## #61: closed, with one soft point

All seven boxes and the done condition: met (the closing comment has the table). One
sub-point has no test of its own: the time a value was stated is carried by
`CaseUpdate.at` and `Observation.created_at`, but nothing asserts it.

## #59: not closable

Met: raw value plus canonical value plus the conversion used; typed exact, range and
censored constraints with `permits_threshold` where "undetermined" is a valid answer;
unknown unit is unknown, not a wildcard; two disjoint values are undetermined without
a declared tolerance; a different target or variant is a measurement difference.

Not met:
1. "A normalised alias does not make two assays equivalent: a test for exactly this."
   There is no alias-normalisation code and no such test.
2. "False contradiction must be measurable (#53)." That depends on #53, which waits
   for human gold.

Not verified: the fixtures for "missing assay context" and "duplicate with the same
experimental origin" as the issue words them.

## #60: not closable as written

Met: the derived-claim record, the affected-claim resolver with `needs_reassessment`
as a status, a second justification keeping the claim, cycle and unresolved-reference
detection, the revision check on the patch path (`append(..., expected_revision=...)`),
the predictor observation untouched on a corrected exposure, no graph database.

Not met: "reject a patch that creates a cycle". Cycles are **detected and reported**
(`check_dependencies`); no code and no test refuses the patch. The author's comment
records this as a choice ("a cycle is a finding, not a hang"). Whether to accept that
deviation or implement the refusal is the owner's call.

## #66: not closable

The runner has seven operations, five of the issue's six plus `resolve_subject_context`
and `collect_assay_records`; "derived quantities" stay with `compute_exposure_margin`,
a separate tool (the commit says so). The decisive contradiction: the issue wants
"every arm (B, C, D) has the same procedure access", while the protocol-v2 arms D and
E differ **only** in `investigator_contract_v1`, `scientific_primitives_v1` and
`scientific_procedures_v1`, which D must have off
(`test_e_differs_from_d_only_in_the_architecture_of_2026_10_28`).

## #69: every box met, held open for one reason

Met: a typed contract; required claims from the question, with a test that the builder
has no parameter through which gold could arrive; the light routes open no
hypotheses; the allowed actions are the registry's descriptors for the turn's profile
(`harness/gateway/context.py:156`), not the whole registry; the contract is recorded
on the decision state and round-trips.

Why it is not closed: "every run has a readable goal contract" holds only where
`investigator_contract_v1` is on, and it is off in the code defaults (on in the user-AI
and public stacks). Closing it on the strength of the capability is a reasonable
choice; it is left to the owner.

## #70: not the loop the issue describes

Met: seven typed gap kinds; a short public reason per action; stop reasons for
provider failure and for sources that were reached but unresolved, separate from
insufficient evidence; "insufficient" saying what is missing and which claim it limits
(when the ledger has an open gap); the repeat bound keyed to open gaps for the five
search and read actions it tracks.

Not met: the seven-step loop "read the case view, choose the most important
unresolved requirement, choose an allowed action, execute, validate, commit a small
patch, repeat only while a required question is unresolved". What exists is
`plan_next_action`, a tool the model is asked to call; the server refuses
inadmissible and repeated actions and ranks the rest, but the model drives the loop,
`1ea0dbf` reduced how often it is asked to call it, and the flag is off in the code
defaults. The flag's own removal condition (a pilot against the #71 controls) shows
the owner does not consider this settled.

## Not done: milestones

The audit suggested three milestones (product stable, research pilot, predictor
science). Assigning 37 issues to them is a reorganisation of the tracker that belongs
to the owner; the audit's own groupings (its sections 3.2 to 3.4) are the starting
point. Not applied.
