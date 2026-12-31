# `toxagent/` structure review: work ledger (2026-12-30)

Source: a Perplexity Computer session (task `45349cdd`, 2026-12-30) that reviewed
`backend/control/src/toxagent/` with four non-Claude models (GPT-6.3 Astra, Gemini
Neon, Grok 4.7, DeepSeek V4.1 Flash) and wrote a synthesis. Its reports are in
`.artifacts/toxagent-review-20261230/` (git-ignored). Its conclusion: keep the 14
packages and the layering; the problem is how a run's state is handed from one module
to the next, and four defects that follow from it, which the existing 1,047 selected
tests did not catch.

Working rules for this work:

- A reviewer's finding is a claim. Each behavioural defect is reproduced by a test that
  fails on the unchanged code before anything is fixed, and the test is kept as the guard.
- A phase is closed only when its tests are green in all five backend lanes
  (unit, contract, integration, e2e, p0) and ruff is clean on the files it touched.
  The next phase does not start before that.
- Nothing is committed by this work. The working tree already carried unrelated
  uncommitted changes; `refs/snapshots/toxagent-refactor-baseline` is the tree as it was
  before the first edit (tracked files only), so each phase can be read as a diff against
  the previous snapshot.

| Phase | Scope | Status |
|---|---|---|
| 1 | Regression tests for the reproduced defects, and a fix for each; dead branch and stale flag comments | **closed 2026-12-30** |
| 2 | `RunContext` and `PreparedTurn`; split `SubmitMessage.execute` and `SubmitAnswer.execute`; the admission store contract; router names | **closed 2026-12-30** |
| 3 | Move business rules out of `tools/definitions/` (`evidence.py` first, then `standing.py`, `analysis.py`) | **closed 2026-12-30** |
| 4 | Split `api/responses.py` by resource without changing OpenAPI | **closed 2026-12-30** |

## Phase 1: defects, reproduction, fix, guard

Every guard below failed on the unchanged tree (10 of 13 new tests; the other three are
negative controls that must pass on both sides) and passes now.

| # | Defect (as the review stated it) | Reproduced | Fix | Guard |
|---|---|---|---|---|
| 1 | `SubmitMessage._replay` looks for the original run in the 50 newest runs, so a retry after 50 newer runs gets `Conflict` (HTTP 409) | Yes: `Conflict` after 55 newer runs | `RunStore.find_admitted_for_message` looks the run up by session and trigger message, excluding recoveries | `tests/integration/test_idempotent_replay_is_not_paged.py` |
| 2 | The prompt's recent messages are the last 12 of the *first* 100 | Yes: a 125-message session showed turns 89-100 instead of 113-124 | `MessageStore.list_before` reads the messages immediately before the trigger; the window is one constant, `RECENT_MESSAGE_WINDOW` | `tests/integration/test_prompt_history_is_the_latest_turns.py` |
| 3 | A recovery run is built from the context the original was *admitted* with, so it loses what the original settled | Yes, both forms: a second report build was created, and a resolved new-molecule subject came back as "pending, no analysis" | `scheduler._recovery_context` reads the build and the resolved subject from the database in the transaction that creates the recovery, copies the configuration record to the recovery run, and uses `dataclasses.replace` instead of a hand-copied field list | `tests/integration/test_recovery_keeps_what_the_first_attempt_settled.py` |
| 4 | `_prepare_context` stashes contract, route and repair pins on the gateway; the clean-up only starts after it | Yes: three expired runs left three entries in each table | `execute` now wraps the turn in `try/finally: _forget_turn`; the turn body moved to `_run_turn` | `tests/integration/test_gateway_forgets_a_turn_that_never_started.py` |
| 5 | Three admission-time answers emit `run.completed` by hand: the run row is at version 3, the event says 1 | Yes, on all three paths (clarification, stored-field lookup, figure command) | One helper, `SubmitMessage._complete_with_reply`, ends them through `transitions.advance`; event order is `message.created` then `run.completed`, and no `run.started` | `tests/e2e/test_in_place_completion_event_contract.py` |

Same class of defect found while fixing #3 and fixed with it: `list_builds_for_session(limit=50)`
was used to find one build in `harness/gateway/reports.py` and twice in `scheduler.py`. They now
use `get_build` / `ReportStore.get_build_for_run`; a test seeds 55 later builds to hold that.

Cleanups: the branch `runtime_gateway.py` kept for intents other than `DECISION_SUPPORT` was
unreachable (the method refuses them at its first lines) and is gone; five comments in
`tools/bootstrap.py` and one docstring in `tools/definitions/skill_drafts.py` said tools were
gated by flags that were retired on 2026-12-21 (`flag_gated_tools` is empty) and now say so.

### Judgement calls

- **Replay returns the original run, not its recovery.** The review called returning the
  recovery run a defect; the method's own docstring promised the original. Idempotency here
  means the retry sees what the first call saw, and the recovery is reachable through
  `recovery_of_run_id`. This is a product choice, not a bug fix with one right answer; the
  test `test_a_replay_reports_the_original_run_even_when_a_recovery_run_exists` is where to
  change it if the opposite is wanted.
- **A recovery now gets a configuration record.** Before, only the original had one, so the
  release gate found no subject binding for a recovery's answer. The record is copied from the
  original *without* the admitted budget, which keeps the recovery's budget accounting as it was.

### Not done in this phase, on purpose

- Other bounded reads in `submit_message.py` (the run list the concurrency check reads, and the
  200 earlier messages the lookup-name check reads) were not part of the reproduced defects;
  they are bounded by design, not used to find one record. Left alone.
- `persistence/interfaces.py` still types `reports`, `run_configuration_snapshots` and others as
  `Any`; Phase 2 covers the admission contract only.

### Evidence

| Lane | Result |
|---|---|
| unit | 3213 passed, 1 skipped |
| contract | 125 passed |
| integration | 290 passed (5 PostgreSQL tests deselected) |
| e2e | 260 passed |
| p0 | 58 passed |
| ruff | clean on every file the phase touched |

Total 3946, which is the 3933 the previous session reported plus the 13 new tests.


## Phase 2: state hand-over and the two long use cases

Each step below was closed on its own (tests green, ruff clean) before the next began; the
table lists them in the order they were done. Unlike Phase 1 these are restructurings: the
guard for each is the existing suite plus the new tests named here, and the claim is that
behaviour did not change, not that a defect went away.

| Step | Change | New or changed guard |
|---|---|---|
| 2A | `RunContext` moved from `scheduler.py` to `application/runs/context.py`; `scheduler.RunContext` still resolves. `envelope.py` imports it at module level, so the lazy import and the `TYPE_CHECKING` block are gone | `tests/unit/test_run_context_module.py`: same class on both paths; v1 (no subject) and v2 (subject) envelopes round-trip. The "codec does not import the scheduler" test passes on the old code too (the old import was inside a function); it prevents the cycle returning, it did not detect one |
| 2B | `application/runs/spend.py` no longer imports `WORKSPACE` from `persistence.sql.repositories.spend`; the name lives in `domain/spend.py` and the repository re-exports it | `tests/unit/test_application_does_not_know_sql.py`: no module under `application/` imports `persistence.sql` (78 parametrized checks and one for the shared name). The layer-order test allowed `application -> persistence`, so this is a narrower rule than it had |
| 2C | `SessionStore` declares `get_for_admission`, and the SQL store turns PostgreSQL's lock timeout (SQLSTATE `55P03`) into `AdmissionBusy`; `SubmitMessage` no longer imports `DBAPIError` | `tests/unit/test_admission_lock_is_a_domain_error.py` (fake connection). The real-database check is `test_postgres_multi_instance.py`, which is skipped here because no PostgreSQL is available; CI runs it |
| 2D | `_prepare_context` returns a `PreparedTurn` (prompt, profile, deadline, contract, route, repair pins) and the phases that read it are handed it. The three per-run dicts on the gateway (`_contracts`, `_routes`, `_repair_pins`) and the clean-up added in Phase 1 are gone: there is nothing to forget | `test_gateway_forgets_a_turn_that_never_started.py` rewritten to state the property (no gateway attribute holds anything keyed by a run id); it still fails on the original code |
| 2E | `SubmitMessage.execute` (about 335 lines) is an outline over named steps: `_admit_session`, `_route` (returns a `_Routed` value), `_store_upload`, `_record_user_message`, `_create_run`, `_answer_in_place`, `_run_context`. The order of the writes, and so of the events, is unchanged | `tests/integration/test_admission_hands_the_run_over_after_commit.py`: the scheduler is given the run only after it is committed (observed from a second connection), and an in-place answer never reaches it. Both pass on the code before the split |
| 2F | `SubmitAnswer.execute` (about 190 lines) is split into `_open_attempt`, `_read_draft`, `_gate_on_literature`, `_resolve_draft`, `_validate_draft`, `_accept`, with `_Attempt`, `_Draft` and `_Checked` carrying what each step learns. `_reject` is unchanged (it still ends the transaction itself) | the existing suite (24 files name it) |
| 2G | `application/conversation/router.py` is now `intent_router.py` (which kind of work a message is) and `application/investigation/router.py` is `investigation_router.py` (how an investigation runs and with which tools). Two routers answering two questions were not merged | the existing router corpora; `docs/agent-layer/architecture.md` updated. Older audit and decision records that name the old paths were left as they were written |

### Not done in this phase, on purpose

- The review also proposed splitting the six gateway mixins into composed objects. It said not to do
  that in one go, and 2D removed the shared mutable state that made them hard to separate; the
  mixins themselves stay.
- `SubmitAnswer._reject` and the helpers below it were not touched.

### Evidence

| Lane | Result |
|---|---|
| unit | 3299 passed, 1 skipped |
| contract | 125 passed |
| integration | 292 passed (5 PostgreSQL tests deselected) |
| e2e | 260 passed |
| p0 | 58 passed |
| ruff | clean on every file the phase touched; `ruff check backend devops` still reports 50 errors, all in `backend/predictor/evals/xai/` and `backend/predictor/tests/unit/test_xai_explainer_search.py`, the same 50 as on the unmodified snapshot |

Total 4034. `devops/tests` has one failure that predates this work and is identical on the unmodified
snapshot: `test_no_shipped_document_links_to_a_withheld_one` (four links from tracked documents to
files that are untracked or withheld, among them `docs/agent-layer/architecture.md` to
`docs/plans/agent-layer/adaptive-research-2026-12-30.md`). CI runs that test.


## Phase 3: workflows out of the tool definitions

The rule for each move: the tool keeps what only the tool plane can own (the input schema, the
trust envelope around provider text, the `ToolOutput`), and the workflow becomes an application
service the tool calls. A service never imports `tools/`, so where the workflow needed something
from the tool plane the service returns plain data (`SearchedRecord`, `StandingOutcome`,
`AttributionResult`) or is handed a function (`project`) instead.

Before touching any of the three, the whole result of each tool was recorded for a set of cases
(`tests/integration/test_search_evidence_output_is_stable.py`, `test_attribution_output_is_stable.py`,
`test_standing_output_is_stable.py`; the recordings are in `tests/fixtures/`). Ids and timings are
normalised and everything else is compared exactly, so "the move changed nothing" is a comparison,
not a reading of the diff. Regenerate with `UPDATE_GOLDEN=1` to change an output on purpose.

| Step | From | To | What stays in the tool |
|---|---|---|---|
| 3A | `search_evidence`, a 326-line closure in `tools/definitions/evidence.py` (911 lines in all, now 442) | `application/investigation/evidence_search.py`: `EvidenceSearch` with `_admit`, `_refuse_a_web_query_that_names_the_subject`, `_retrieve`, `_store`, `_describe`; the subject, budget and name helpers moved with it | schema, `trust.wrap_evidence_view`, `ToolOutput`; `get_evidence_record` and `read_evidence_text` (unchanged) |
| 3B | the `attribution` handler in `tools/definitions/analysis.py` | `application/prediction/attribution.py`: `GetAttribution` (check against the analysis, return the stored observation for the same key, or ask the predictor and store) | schema and the explainer's measured reliability added to each view (`_validated`); the snapshot, slice, bundle and explanation-slice handlers, which only project stored data (left as they are) |
| 3C | the lookup, verification and orchestration code in `tools/definitions/standing.py` (785 lines, now 183) | `application/investigation/standing_assessment.py`: `AssessStanding`, with the ChEMBL and openFDA lookups, passage storage, transcribed-value verification, reuse of earlier lookups and `claim_recipes` | schema, `_projection` (it wraps regulator text in the trust envelope, so the service is handed it as `project`), `ToolDefinition` |
| 3D | `_assay_subject`, in `primitives.py`, imported by two tools | `application/investigation/assay_subject.py` | nothing |
| 3E | `tools/web_guard.py` (what a web query may not carry) | `research/web_guard.py`, because the search service needs it and `application` may not import `tools` | nothing |

Importers of moved private names were updated rather than given a re-export: two test lines
that patch `_server_held_names`, `tests/unit/test_passage_text_id.py`, and
`scripts/build_reference_compounds.py` (`_record`).

### How the recordings were checked

- Search and attribution: recorded on the tree as it stood before Phase 3, and they also pass on
  the unmodified Phase 0 tree, so they describe the original behaviour.
- Standing: the first recording was not deterministic (the test picked `evidence_ids[0]`, and
  evidence ids are random, so which record that was changed from run to run; it failed once in the
  full lane for that reason and was a defect of the test, not of the move). The test now picks the
  record by its content, and the recording was made on the unmodified Phase 0 tree, twice, with
  byte-identical results; the refactored code passes it three runs in a row.
- What the recordings do not hold: the literature profile (`searches_left`, `next_step`), a bound
  screening subject, the web-provider refusal, and an observation's `claim_recipes` verdicts other
  than the ones in the recorded cases. The end-to-end tests that exercise those passed unchanged.

### Not done in this phase, on purpose

- `tools/definitions/` still opens `unit_of_work` in 36 places across 17 modules (50 across 18
  before). The ones that remain are in tools the review did not name (`procedures.py`,
  `compound.py`, `answer.py`, `theory.py`, `scientific_case.py`, `pubchem_assays.py`,
  `primitives.py`, ...) and in the read-only handlers of `evidence.py` and `analysis.py` (the
  analysis loader and the slice, bundle and explanation-slice handlers). They are candidates for
  the same treatment, not part of this plan.
- The provider call in `EvidenceSearch._retrieve` is still outside any write transaction, and each
  read for a decision is still its own short unit of work, as the review required. Nothing was merged
  into one larger transaction.

### Evidence

| Lane | Result |
|---|---|
| unit | 3310 passed, 1 skipped |
| contract | 125 passed |
| integration | 295 passed (5 PostgreSQL tests deselected) |
| e2e | 260 passed |
| p0 | 58 passed |
| ruff | clean on every file the phase touched; `ruff check backend devops` still reports the same 50 predictor errors as the unmodified snapshot |

Total 4048. `devops/tests` has the same one pre-existing failure as before.


## Phase 4: `api/responses.py` becomes a package

`api/responses.py` was 1,718 lines holding 150 response classes and no function. It is now
`api/responses/`, one module per resource group, and `from toxagent.api.responses import X`
still works for every model, so no route, test or tool had to change.

| Module | Holds |
|---|---|
| `common.py` | the two base models (`_Response`, `_Open`) and the small enums |
| `sessions.py`, `analysis.py`, `messages.py`, `answers.py`, `events.py` | the groups of the same names (`answers` also holds evidence, figures, releases and postures) |
| `runs.py` | the run, its decision state, evidence relations and the queue (two sections of the old file) |
| `reports.py` | reports, report listing and builds (two sections) |
| `workspace.py`, `cases.py`, `service.py`, `skill_drafts.py` | the workspace's models; scientific cases (ADR 0012); health, readiness and capabilities; skill drafts |

The split is mechanical: each class text is copied unchanged, in its original relative order,
by a script that placed every one of the 158 top-level names, computed the imports each module
needs from the references between classes, and refused to continue if that graph had a cycle.
It has none: every group depends only on `common`, and `analysis` and `runs` also on `sessions`.

What was held fixed, and how it was checked:

- **OpenAPI document**: generated from the app before and after, byte-identical (sha256
  `db997639e82914918dd4aa0bd79a393c66fe6ee93cc59de6d39fe8ae421f685b`, 65 paths and 177
  schemas); the committed `frontend/src/shared/api/openapi.json` was not touched and
  `export_openapi.py --check` passes. Pydantic names schemas by class name, so moving a class
  between modules does not rename it.
- **Import path**: the old module's public namespace (150 classes and 8 aliases) is reachable
  from the package under the same names. The only names the old module had and the package does
  not are `Any`, `BaseModel`, `ConfigDict`, `Field` and `Literal`, which it imported for its own use.
- **Route order**: untouched, because no route moved.

New guard, `tests/unit/test_responses_package.py`: every model of every group is re-exported,
each group imports first in a clean interpreter (no cycle), and the committed OpenAPI file
equals what the models publish (the same check CI runs as `export_openapi.py --check`).

Live references to the old path were updated in `Makefile`, `backend/control/README.md`,
`frontend/src/shared/api/types.ts` (a comment) and two test-support comments.

### Evidence

| Lane | Result |
|---|---|
| unit | 3360 passed, 1 skipped |
| contract | 125 passed |
| integration | 295 passed (5 PostgreSQL tests deselected) |
| e2e | 260 passed |
| p0 | 58 passed |
| ruff | clean on every file the phase touched; `ruff check backend devops` reports the same 50 predictor errors as before |

Total 4098. `devops/tests` has the same one pre-existing failure.

## After the four phases

3,933 backend tests passed before this work and 4,098 pass now: the 165 additional tests are the
regression guards, the output recordings, the structural checks and the package checks named above.
Nothing was committed. The changes are in the working tree together with the changes that were
already there; `git diff refs/snapshots/toxagent-refactor-baseline` against a tracked file shows
what this work did to it (new files do not appear in a snapshot, so they are listed by the phase
sections above). The snapshots `refs/snapshots/toxagent-refactor-{baseline,phase-1,phase-2,phase-3,phase-4}`
can be deleted with `git update-ref -d`.

Open items that belong to the owner, not to a refactor:

- `test_no_shipped_document_links_to_a_withheld_one` fails on the unmodified snapshot too: four
  links from tracked documents to documents that are untracked or withheld. CI runs it.
- `ruff check backend devops` fails with 50 errors in `backend/predictor/evals/xai/` and one predictor
  test, the paused predictor work. CI's ruff step is blocking.
- The recovery run now carries a configuration record and a replay returns the original run
  (see Phase 1, "Judgement calls"); both are product decisions that can be reversed in one place each.

## Follow-up: the session that started this work (2026-12-30)

The owner's screenshot showed a Vietnamese session whose first answer was withheld and whose
follow-up, "thế phân tích xyanua phát", was answered "Provide a SMILES string to analyse." in
English. Both were looked up in the live database (read only) before anything was changed.

| What | Finding | Action |
| --- | --- | --- |
| Withheld first answer | Not a code defect. The model asked for the full text of one article three times; Europe PMC's `fullTextXML` answered HTTP 500 each time (the control log shows it at 08:01, and it still does for unrelated articles). With no passage read, five claims had no support and the release gate withheld the answer, as designed. | None. A failed full-text read is reported to the reader as "some sources could not be reached". |
| English sentence in a Vietnamese session | Defect. The router, the out-of-scope refusal and the "this deployment cannot" notice held English string literals. The session already carries `preferred_language` (here `vi`). | New `application/conversation/clarification_text.py` holds every such sentence in `en` and `vi`; an unknown language falls back to English. The router and `SubmitMessage` read it. |
| "Provide a SMILES" with no reason | The product has no step from a substance name to a structure (`resolve_compound_record` is report-build only and looks up by SMILES; `test_a_compound_name_is_not_silently_resolved` records the decision). The sentence now says so and names the other way forward, a question about the evidence. | Copy only. |
| A question without a "?" | Defect, found while checking the example sentences: "xyanua độc như thế nào" was told to provide a SMILES, the same sentence with "?" was researched. The router already lists its question words and used them only when a molecule was attached. | The no-subject fall-through now also takes any text that `looks_like_a_question`. `ROUTER_VERSION` is `router-5`. |

Guards, each seen failing before the fix: `tests/unit/test_clarification_language.py` (the catalogue
has every text in both languages; every clarification the router can make follows the language;
the live sentence), `tests/e2e/test_in_place_answers_follow_the_session_language.py` (the stored
message part for a clarification, a refusal and a capability notice, in `vi` and `en`; the `en`
tests are controls), `tests/unit/test_router.py` (five questions without "?" are researched;
three commands still ask for a structure). One existing expectation changed on purpose:
`test_router_corpus.py` used "Tell me about toxicity." as its example of text that must ask for a
SMILES; "tell me" is one of the router's own question terms, so that input is researched now and
the example became "Please analyse that substance for me.".

Result: unit 3383 + 1 skipped, contract 125, integration 295, e2e 266, p0 58 (4,127 plus the one
skip); ruff clean on every touched file; `export_openapi.py --check` passes.

The one thing left to the owner here, resolving a substance name to a structure so that "phân tích
xyanua" can run, was then decided and built the same day: [ADR 0018](../../adr/0018-compound-name-resolution.md).
A name is looked up on PubChem only when the person presses a button, every record under it is
listed with its structure, and the person chooses one into the ordinary SMILES field; no model can
call it. It is not benchmarked: it adds no prediction, only a way to fill the field a person would
otherwise fill by hand, and what it returns is PubChem's own record.
