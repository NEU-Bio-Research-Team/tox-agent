# Architecture of the agent layer

Written for engineers working on this repository.

## The path of one turn

```
message
  │  admission: intent, subject binding, budget          application/conversation/
  ▼
run ──► turn assembly                                    harness/gateway/context.py
  │       route ─ goal contract ─ case view ─ profile
  ▼
model turn (one dispatch)                                harness/gateway/runtime_gateway.py
  │       the tool loop runs in process                  harness/adapters/in_process.py
  │       reads artifacts, retrieves evidence,
  │       runs procedures, writes the case through
  │       typed operations
  ▼
submit_grounded_answer ──► hard validator                validation/answer/
  │                          every number cites a field
  │                          every required limitation declared
  ▼
reviewer turn (independent)                              application/investigation/claim_review.py
  │       one verdict per claim, against its sources
  ▼
release ──► answer, or the grounded part, or nothing     application/investigation/release_gate.py
  │
  ▼
run result: disposition, review status, stop reason
```

Everything the model did is recorded: each tool call with its phase and
duration, each rejected draft with its violations, each review verdict with its
reason, and the contract the turn actually read.

## The model loop

One turn is one Pydantic AI agent run inside the control plane
([ADR 0015](../adr/0015-in-process-agent-runtime.md)). The library owns the loop
and nothing else: each tool call goes through `ToolRunner`, the model sees the
result's model view only, and the turn's final text is not product state. The
step cap and the per-turn token ceiling are the loop's limits; the run deadline
is the gateway's. Model access is one operator-set key, and agent runs are capped
per user and per workspace per day (`application/runs/spend.py`). An accepted
terminal submission ends that phase immediately: the adapter drains the batch
without executing later calls or asking the model for a closing narration.
Validation errors still allow correction, and a candidate still needs review.

## Subject binding

A decision-support message is bound to **one** subject when it is accepted: the
analysis or the activity screening it names, or the session's only one. Two
subjects and no selection is a clarification, never the first one.

The binding travels frozen in the run envelope to the gateway, the case, the
decision state and the dossier. It is what makes "another screening of the same
ligand is another subject" enforceable rather than advisory: evidence retrieved
for one subject cannot be cited as direct evidence about another.

## The four serving routes

A question's *intent* says which pipeline runs. Its *route* says how much
investigation it deserves. The router is deterministic and spends no model
call.

| Route | Taken when | Runs as |
|---|---|---|
| `read_explain` | The subject and its artifact are bound, the question is shaped as a read (a value, a status, or which of the artifact's readings stand out), and nothing in it asks for a judgement or names an outside source | Profile `decision_support_read`: artifact reads and the answer. No search, no case writes, no skills, no calculations |
| `investigate` | Judgement or research, including comparisons of papers without a bound subject | Bound: `decision_support`. Unbound: `decision_support_literature`, up to five tools for retrieval, reading and submission |
| `update` | A researcher value is in force that the previous run of this subject did not see, or a changed premise left claims stale | The full loop; the contract names each new value and asks what it changes *and* what it leaves unchanged |
| `compare_batch` | Comparison wording **and** more than one candidate | The full loop plus `compare_candidates`; one row per candidate, from that candidate's own artifact |
| `undetermined` | A comparison of session candidates with only one candidate | Profile `decision_support_read`; the contract asks the clarifying question first |

An open question about possible confusion can have different evidence targets.
If the context is missing, the message router asks for the scope before reserving
a model run. Only an immediate selection resumes the question. Selecting all
three scopes adds separate obligations to the goal contract.

Rules the router will not break:

- **A keyword never decides a research question.** Any assessment marker
  ("contradict", "margin", "should we", "why") outranks every read marker, so
  "what is the margin" does not reach the cheap route. So does any *source*
  marker ("literature", "PubMed", "mechanism", "nghiên cứu"): the read profile
  has no search, so "what does the literature say about hERG" cannot be answered
  there, only declined.
- **Markers are whole words, after NFC normalisation** (the matcher the message
  router uses), so a list spells out the forms it means and a decomposed
  Vietnamese phrase matches like a composed one.
- **A changed premise outranks the wording.** A value read off a stale claim is
  wrong whatever the question looked like.

Routing decisions carry reason codes, and the benchmark reports routes and
their cost separately from task success.

Code: `application/investigation/investigation_router.py`.

## The goal contract

One projection, written once per turn, of what the run was asked to do: the
route, the bound subject, what must be answered, the actions available (the
tool names the registry resolved for this turn's profile — not a wish list),
the admitted budget, and the typed stop conditions.

It has no `gold` parameter and cannot be given one; a unit test asserts the
parameter set. Required claims come from the question, never from a hidden
benchmark answer.

A contract is not editable mid-run: a contract that changed would let a run
that answered a different question look like one that answered this one.

Code: `application/investigation/goal_contract.py`.

## The scientific case

Per session and subject, carried across turns. Four groups of data: context the
researcher supplied, hypotheses, an evidence ledger with scopes, and
uncertainties — plus actions, derived claims and a conclusion.

**It is append-only, through typed operations.** The model may send nine of
them (`set_question`, `add_hypothesis`, `revise_hypothesis`, `record_evidence`,
`record_uncertainty`, `resolve_uncertainty`, `record_action`,
`propose_next_test`, `set_conclusion`); the rest belong to the researcher or
the server. Every operation is logged, and the case snapshot must equal the
replay of its log.

Four things in it are worth knowing about:

**Measurement values** (`domain/measurement_value.py`). A declared value
becomes the set of values it permits, in canonical units, with the conversion
recorded. This separates three questions that were one string comparison
before: are these the same measurement (identity), is this the same number
written differently (representation), and do these two numbers agree
(numeric). A µM record and an nM record are no longer "different"; `> 30 µM`
against a "below 10 µM" rule is a determinate no, while `< 30 µM` is
undetermined. Two disjoint values are *not* a contradiction unless the caller
declares what counts as a real difference, because that is an assay judgement.

**Researcher values** (`domain/scientific_case/values.py`). The context log is
already an ordered set of versions per key, so correcting a value appends a
second item and the first stays citable: `case_value:free_cmax@v2` resolves the
same way in every later run. A value nobody verified is `user_asserted` — the
weakest standing, never the strongest — and carries the limitation that says
so. `sme_verified` cannot be awarded by a run.

**Claim dependencies** (`domain/scientific_case/dependencies.py`). A derived
claim records its inputs as *references*, its rule and its assumptions. A
justification that copied the number would still look valid after the number
changed, which is the bug this exists to prevent. When a premise moves,
`affected()` walks transitively, and a claim is marked `needs_reassessment` only
when *every* justification lost a premise — one standing route means the claim
is not in doubt. Nothing is deleted: the earlier answer was computed from those
inputs, and the next answer has to be able to say what changed.

**The case view** (`application/investigation/case_view.py`). What the turn
actually sees, in six groups: the subject and contract; the observations with
their identifiers; the conclusion in force and what changed; evidence,
counter-evidence and the metadata records did not state; open gaps, prior
searches and budget left; and the skills for this task. It carries
*references and counts*, and says how many it withheld — content stays behind a
tool.

## Tools and procedures

Tools are registered per capability profile, and a profile is a small closed
set — a unit test enforces a ceiling, because a large roster costs money and
misroutes. There is no shell, no filesystem and no raw web access in any
conversational profile.

`run_scientific_procedure` is one tool for five determinate operations over
records the run already read:

| Procedure | Answers |
|---|---|
| `normalise_measurements` | Each record's value in canonical units, with the conversion and the decisive fields it did not state |
| `deduplicate_by_origin` | One record per experiment — two rows of one measurement are not two independent sources |
| `compare_measurements` | Whether two records' scopes are comparable, then whether their values agree under a declared tolerance |
| `check_dependencies` | Which derived claims a changed premise left stale, plus unresolved references and cycles |
| `compare_candidates` | The session's candidates on one declared criterion, grouped by scale, never a combined score |

One read can list a whole artifact section. `get_analysis_slice` with
`section="tox21"` and `task="all"` returns the score and the threshold decision of
every assay in one call, each value under its own field path, because "which
signals stand out" used to cost one call per assay (13 to 15 in the live runs).
It is a listing, not a rollup: the twelve assays stay independent measurements
and no count or ranking is computed.

The procedure name is an enum, so an unknown one is a schema refusal before any
code runs. A procedure reaches no provider, so a repeat is free and a frozen
benchmark can replay it. A procedure proposes; the investigator commits.

Code: `application/investigation/procedures.py`,
`tools/definitions/procedures.py`.

## The evidence ladder

`assess_prediction_standing` checks the run's own hERG prediction against
independent evidence in one call: ChEMBL for measurements of the molecule and of
its close neighbours, openFDA for what a label or a complete response letter
records about it, and the model's own reading of literature, which the server
checks. `domain/standing.py` turns what came back into a verdict that only a
comparable measurement of **this** molecule can set; a neighbour's value, a
clinical QT statement and retrieved theory stay proposals and context, in words
the result lists as allowed and forbidden. The result is one observation a claim
can cite, and the reviewer is shown the rule and the findings behind it.

One path serves a compound with fifty years of literature and one a regulator
announced last week; the mode (`direct`, `indirect`, `none`) is what the climb
found. Full account: [evidence-standing.md](evidence-standing.md),
[ADR 0017](../adr/0017-evidence-ladder.md).

## Gaps and stopping

Seven kinds of unresolved requirement, typed because they are not
interchangeable: `identity_or_scope`, `no_relevant_evidence`, `span_not_read`,
`measurement_unresolved`, `disagreement_unexplained`, `only_researcher_has_it`,
`provider_or_corpus`. A run that reports "insufficient" without saying which of
the seven it hit has told the researcher nothing they can use.

A run ends on one of nine stop reasons (`sufficient`, `insufficient_evidence`,
`budget_exhausted`, `blocked`, `cancelled`, `answered_from_artifacts`,
`needs_user_input`, `provider_failure`, `sources_unresolved`). Three
distinctions in them matter:

- `provider_failure` is **not** `insufficient_evidence`. One says the product
  could not look; the other says the science is unsettled.
- `answered_from_artifacts` is not `insufficient_evidence` either: the answer
  read what the run already held and there was nothing to search for.
- `needs_user_input` names the input only the researcher has.

An access failure is **recorded**, not inferred from an empty result: an empty
result and a refused request look alike afterwards and mean opposite things.

Code: `domain/investigation_gap.py`, `domain/decision_state.py`.

## Verification and release

Three gates, in order, and each one can only subtract:

1. **The hard validator** (`validation/answer/`). Every number in the prose
   must be a claim; every numeric claim must cite an observation field that
   holds that value; every limitation the cited sources require must be
   declared. A quoted passage must name the locator it came from. A number
   written as part of the title of a record the draft cites (an assay named
   "... KCHN2 3.1: Wildtype") is a name, not a value, and passes; the same digits
   beside any other word still have to come from a claim. This is mechanical and
   cannot be argued with.
2. **The semantic reviewer** (`claim_review.py`). An independent turn, one
   verdict per claim, judged against a bundle the *server* assembles: the
   passages the claim quotes, the measured value the record states, the scope
   this run's relations declared, and — for a computed value — its formula and
   every input with its provenance. For a researcher-supplied input the bundle
   says so, because a cited record does not have to make the researcher's
   statement.
3. **The release gate** (`release_gate.py`). Under `strict-reviewed-v1` an
   accepted answer is a *candidate*; one bounded repair turn is allowed; what
   the reviewer still blocks is withheld. A run can publish the grounded part
   and withhold the rest (`partial_facts`), which is more useful than
   publishing nothing and honest in a way publishing everything is not.
   `strict-reviewed-v2` is the same gate with one more blocking verdict:
   `partially_supported` (a claim its sources state only for a narrower scope)
   gets the same one repair, and is withheld if still unresolved. It is the policy
   for public decision support; v1 stays as it was because the study arms run under
   it, and each policy's blocking set is part of its hashed identity.

   **The repair is a patch, not a second answer.** It runs under its own narrow
   profile, `decision_support_repair` (re-read a cited source, then
   `submit_answer_repair`; no search, no case writes), not the investigator's 23
   tools, whose schemas were three quarters of its prompt. It is shown the claims
   the reviewer refused, with the remedy and the sources the reviewer saw, and the
   other claims only as a label, a kind and a text. It answers with edits by
   `local_ref` (`revise` or `remove`, plus the answer text when the prose has to
   follow), and the server applies them to the draft **as the model sent it**
   (`application/investigation/claim_patch.py`). Three rules, all enforced by the
   server: only a refused claim, or one computed from it, may be edited; every
   refused claim must be addressed; and a removed claim takes what is computed
   from it, a recommendation that rested only on it, and a posture left without a
   basis, each reported rather than silent. Everything the model did not name is
   byte for byte what it submitted, so a repair can no longer drop an
   `input_local_refs` link or reword a limitation (both seen in the live audit).
   The patched draft goes through the same submission path as any draft, so the
   hard validator, the evidence relations and the posture checks still run.

   The second review is scoped the same way. Claims the repair changed, and the
   claims computed from them, go back to the reviewer; the others keep the verdict
   they already had, recorded with `carried_from`. A repair that only removes
   claims leaves nothing for a reviewer to judge again, and the second round is
   then recorded without a model turn. A profile with no `submit_answer_repair`
   (the read routes) still hands back the whole answer and gets a whole review.

Which policy runs is the deployment's choice (`TOXAGENT_RELEASE_POLICY`), and the
code default is `legacy`, not one of the strict ones. Only
`devops/compose/public-local.yaml` sets `strict-reviewed-v2`; the base stack and
`agent.yaml` set nothing, so they publish under `legacy`. Under `legacy` the
release is written directly and no run result or publication decision is
recorded (`domain/run_result.py` refuses to build one). The three gates above
describe the declared policies, `hard-only-v1` being the no-review ablation.

If a model spends both attempts and still fails validation, the server writes a
**deterministic fallback** containing no model text at all — only facts read
from the run's own bound subject, each with its field path. It answers about
*that* subject, never whichever analysis the session touched last.
An unbound literature fallback instead reports retrieval and access counts and
the next useful input. A title, unread page or empty selection is not a finding.
If `partial_facts` contains zero confirmed facts, neither the chat banner nor the
release inspector marks a scientific finding as published.

## Budget

Admission fixes the effective limits and reason in the run snapshot. The
unbound literature route has focused, standard and deep ceilings. A preset or
operator cap may lower them. The v1 action/read ceiling exempts submissions;
the v2 preset counts all calls, reserves submission slots and caps invalid calls.
Each call is
recorded under its phase: `investigator`, `hard_correction`, `review_initial`,
`semantic_repair`, `review_final`.

Code: `application/investigation/effort.py`, `application/runs/budget.py`,
`tools/runner.py`. The incident analysis and the derivation of the ceilings are in the internal plan `agent-layer/adaptive-research-2026-12-30` (not shipped).

## State ownership

| State | Owner | The model's access |
|---|---|---|
| Session, run, budget | Server | None |
| Subject binding | Server, at admission | Read, through the contract and the subject line |
| Analyses, screenings, policy decisions | Workflow | Read, through tools, by id |
| Evidence records and full text | Server, on retrieval | Read, through tools |
| Scientific case | Server, through typed operations | Nine operations, through one tool |
| Observations | Whichever component produced them | Cite by id and field path |
| Answers, drafts, reviews, releases | Server | Submit a draft; never release |

The single rule behind the table: the model proposes, the server records. Every
value in a released answer resolves to a stored field, which is what makes an
answer auditable after the fact.

## The live run log

The chat shows each run's work as it happens — the trace panel under the
user's message (`RunTrace.tsx`), open while the run works and folded into a
one-line summary when it ends. It is built from session events only:

| Line | Event | Emitted by |
|---|---|---|
| Turn: phase, model, tool count, prompt size | `agent.trace` `kind=turn` | gateway `_dispatch`, once the runtime binding exists |
| Skills offered, static or dynamic | `agent.trace` `kind=skills` | gateway, when the skill arm is not `off` |
| Reasoning, streamed | `agent.reasoning` (one entity per reasoning part) | gateway, from the runtime's `REASONING_DELTA` |
| Tool call with a bounded argument preview, timing, result | `tool.started` (`arguments_preview`) / `tool.completed` / `tool.failed` | `ToolRunner` |
| A rejected answer; validation | `answer.rejected`; `run.validating` | unchanged |

Reasoning is mirrored, assistant text is not. Message deltas stay out of
product state so an ungrounded number never survives in the transcript (see
`_consume_events`); reasoning is a separate event type the UI labels as
unverified thinking, which no validator or projection reads. It is throttled
to one event per part per second plus the final text, capped at its last 6,000
characters, and flushed when the turn ends. Every trace write is best effort:
a failure is logged and never fails the run it describes.

A skill read on demand (`read_scientific_skill`) appears as its tool call,
with the skill id from its arguments.

## What a reader is shown, and what no model writes

Added with the agent-layer plan (M0-M3; its status is in `docs/plans/agent-layer/implementation-status.md`, which is not part of the shipped documents).
The rule is the same throughout: the model proposes, the server decides what is shown, and
anything the server can say from a stored value it says without a model.

* **One event projection** (`streaming/public_events.py`). The SSE feed and `events:list` go
  through the same function: a tool call previews only its selector arguments, and only for tools
  that read (`domain/public_progress.py`); a rejection says which rule and where, never the
  draft's words; model thinking is a marker. The same rule covers events stored before it existed.
* **Where a number stands** (`claims.marks`). The resolver records the UTF-16 span of every
  substituted value, so a chip is the claim the server placed there, not whatever claim shares the
  text. An answer from before the column shows without guessing.
* **One trusted conclusion** (`domain/scientific_case/trust.py`, served as `trusted_conclusion`):
  the published conclusion, the last published one, or "none". A withheld proposal is shown only in
  a closed, labelled block of the investigation board.
* **Server-worded facts** (`validation/public_facts.py`): fallback, the message for a withheld
  answer, a stored-field lookup and the score bar all use the server's label for a field and the
  value it read. No claim sentence is copied.
* **A plain field question is answered at admission** (`application/conversation/lookup.py`),
  from the snapshot, with no model and no run counted. The parser accepts only a message every word
  of which is part of a plain request; anything else is the investigator's.
* **Figures are specs** (`answer_figures`, `domain/figure_spec.py`): a kind and names, drawn by the
  server only from observations the answer cites. A reader can add a score bar, a table of the
  check's sources or a paper's figure, or hide one of the check's figures; a change is a new
  revision. The same requests can be made by saying so (`figure_commands.py`).
* **Trying without a source** (`domain/standing_scenario.py`): the independent-evidence check
  recomputed on a copy with the same rule (`standing.conclude`); nothing is written.
* **Knowledge packs** (`knowledge/`): reviewed, versioned, rights per action. `search_knowledge`
  makes a passage an accepted, contextual evidence record; a principle is never direct evidence and
  never changes the verdict. `submit_theory_brief` is the contract for a compound with no
  measurement. See [knowledge packs](knowledge-packs.md).
