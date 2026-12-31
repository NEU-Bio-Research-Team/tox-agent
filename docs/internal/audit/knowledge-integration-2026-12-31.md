# Knowledge integration K1-K5: work ledger (2026-12-31)

Source: a Perplexity Computer session (`bb9cffcf-31f3-4ec7-810e-465f9e53e520`, 2026-12-31)
that audited how the knowledge packs K1-K5 reach the agent and wrote a plan of twelve pull
requests, A to L. The plan is `docs/plans/agent-layer/knowledge-integration-k1-k5.md`; the
reproductions of its seven defects are in
`docs/internal/audit/agent-layer-2026-12-31/knowledge-retrieval.md`.

Working rules for this work (the same as the structure refactor of 2026-12-30):

- A finding is a claim. Each defect is reproduced by a test that fails on the unchanged code
  before anything is fixed. Until the fix lands the test is `xfail(strict=True)` with the pull
  request that owns the fix in its reason, so a fix that forgets to remove the mark fails the run.
  A negative control beside each one passes on both sides.
- A phase is closed only when the tests it touches are green on SQLite *and* on PostgreSQL
  (a throwaway `postgres:16`, see the memory note on CI), the knowledge/standing/p0/contract
  baseline is green, and ruff is clean. The full five-lane run on both databases is done once
  after phases A-D and again before the merge, not after every phase: it takes the laptop
  several minutes at a time and the touched-test run already covers what a phase can break.
  The next phase does not start before the phase before it is closed.
- The plan separates what code can fix from what a curator or the data owner must decide.
  Phases A-D are code and need no approval. Phases E-L need curators (task cards, rules,
  glossary), a data owner (rights, egress channels) and, for K1R, a frozen ChEMBL release. This
  work builds the mechanism for those phases against fixtures and leaves every pack at
  `proposed`. **No pack is flipped to `approved` here**; that is the owner's call.

| Phase | Scope | Status |
|---|---|---|
| A | Reproduce the defects as tests, fix nothing; write the shared conventions | **closed 2026-12-31** |
| B | One evidence record per citable unit; a locator the answer wire accepts; read back the right passage | **closed 2026-12-31** |
| C | Read tools without an outside provider; `source_access`; unapproved packs are preview-only | **closed 2026-12-31** |
| D | Standing is invariant under the order of rows | **closed 2026-12-31** |
| E | K3: a task is a key; definitions before examples; reference task cards for NR-AR and NR-AR-LBD | **mechanism closed 2026-12-31; content awaits a curator** |
| F | K2: title scoring, two places per document, glossary, depth stated; measured on the development set | **mechanism closed 2026-12-31; effect is measured on a development set only** |
| H | K5 guidance: a source records its edition; "unknown" is a state; asking as of a day | **mechanism closed 2026-12-31; no edition has been recorded for the shipped pages** |
| I | K4: a figure named in a question is looked up inside its paper; fixtures are not served | **closed 2026-12-31 for lookup and serving; the export/UI revision rule is not changed** |
| G | K1R as structured rows (`measurements.jsonl`, a local reader behind `assess_prediction_standing`) | **not started: needs the data owner and a frozen ChEMBL release** |
| J, K | Intake (DOI/URL submissions, approval states, events) and user files / table rows | **not started: needs the permission model and the approvers decided** |
| L | Acceptance per release | see "Acceptance against the plan's merge conditions" below |

## Phase A: defects reproduced

Nothing under `src/` changes in this phase. Every test below is in the tree and is green or a
strict `xfail`.

| # | Defect | Test | Status today | Fix owner |
|---|---|---|---|---|
| 1 | Two units of one paper (K2 abstract and K4 figure caption, PMID 26811972) share one `evidence_id`; the second registration returns the first record, and reading it back returns the wrong passage | `tests/integration/test_knowledge_unit_roundtrip.py` (14 tests: 7 xfail, 7 controls) | xfail | PR B |
| 2 | Across all 458 passages: 380 evidence ids, 64 K1R and 14 K4 `provider_record_id` mismatches, 16 records that mix subjects | same file, sweep tests | xfail | PR B |
| 3 | Only 28 of 458 packaged locators are accepted by `EvidenceSpanV2`; one K5 locator is 120 characters against an 80-character column | `tests/unit/test_knowledge_packs.py` (two tests) | xfail | PR B |
| 4 | A K2 abstract is stored as `full_text_retrieved` and `text_not_read` says it was read | `tests/integration/test_knowledge_serving_contract.py` | xfail | PR C |
| 5 | `domain/standing.py::_dedupe` keeps the first row per `(origin, molecule)`: `[A, B]` is `corroborated` and `[B, A]` is `defer` | `tests/unit/test_standing.py` (two xfail, two controls) | xfail | PR D |
| 6 | Without a research provider the registry has no `get_evidence_record` or `read_evidence_text`, so what `search_knowledge` found cannot be read | serving contract | xfail | PR C |
| 7 | A hit of an unapproved pack becomes accepted evidence with no `preview_only` mark; `assess_use` is not on the execution path | serving contract | xfail | PR C |
| 8 | `packs.py::_passage` uses `or`, so an explicit `allowed_claims: []` is widened to the kind's defaults | `tests/unit/test_knowledge_packs.py` | xfail | PR B |
| 9 | The synthetic K1 pack (`origin: fixture`) is loaded with the real packs in `KnowledgeBase.packaged()` | serving contract | xfail | PR G |

Counts 1-2 and 3 are measured by the sweep tests themselves (`379 == 457` storable passages
getting their own record; `[('K5', 120)]`; 430 of 458 locators refused), not copied from the
plan.

## Phase B: one record per unit

| What changed | Where |
|---|---|
| `knowledge/identity.py`: `unit_digest` over pack, version, passage id, source, position and text; `unit_locator` = `kp:v1:<32 hex>`; `unit_dedupe_key` = `kp2:<32 hex>` | new |
| A unit key outranks the work's DOI/PMID as the dedupe key (`SourceIdentifier.dedupe_key`, `UNIT_KEY_PREFIX`) | `domain/evidence.py` |
| The record carries the unit key in `identifier.other`, the cited `locator` and the pack's `position` in its `knowledge` block; the stored passage is found under the unit locator with the position as its `section` | `application/investigation/knowledge_service.py` |
| `search_knowledge` returns the locator a claim must cite, and the position | `tools/definitions/knowledge.py` |
| The answer wire accepts `kp:v1:<32 hex>` | `validation/answer/draft_wire.py` |
| An explicit `allowed_claims: []` is kept, only an absent key means the kind's defaults | `knowledge/packs.py` |

Guards: `test_knowledge_unit_roundtrip.py` (14 plain tests, 7 of them the former xfails),
`test_knowledge_packs.py` (units served under a locator that fits and is accepted; no two share
one; a changed text or version is a new unit; the empty list), `test_knowledge_serving_contract.py`
(a claim citing a stored unit by its locator reaches the reviewer with that unit's text).

Two deliberate limits. The K5 pack's 120-character positions are no longer a problem because the
position lives in `section` (a `Text` column) and the locator is 38 characters; the packs are not
edited. The theory brief's principle ref keeps the unit locator, not the readable position,
because that ref is a pointer into the stored evidence; the frontend already shows an unknown
locator as "đoạn trích" and never as a raw path.

Verified: 51 SQLite tests in the three files; the same files plus `test_knowledge_evidence_relations.py` on
PostgreSQL 16 (24 passed, 4 xfailed); 51 knowledge/standing e2e tests on PostgreSQL; baseline group +
`tests/contract` on SQLite 450 passed, 6 xfailed.

## Phase C: reading, depth and use

Decision record: `docs/adr/0020-knowledge-units-and-their-use.md`.

| What changed | Where |
|---|---|
| `get_evidence_record` and `read_evidence_text` are registered with no research provider (the latter serves stored text only); a provider that cannot serve text still gets no text tool | `tools/bootstrap.py`, `tools/definitions/evidence.py` |
| `unit_kind` / `source_access` derived from source kind and position; stored on the record and in the stored text's provenance; `text_not_read` uses it; the read view and the reviewer's bundle say `abstract_only` / `caption_only`, not "full text" | `knowledge/identity.py`, `application/investigation/{knowledge_service,evidence_text,claim_review}.py` |
| `scientific_use` (`preview_only` while unapproved) and `can_set_verdict: false` on every unit; `about_subject` kept in the record | `knowledge_service.py` |
| New limitation `knowledge_pack_not_approved`: required of an answer citing an unapproved unit and carried by a brief built on one | `domain/answer.py`, `validation/{limitations,answer/validator}.py`, `application/conversation/submit_answer.py`, `tools/definitions/theory.py`, API enum, FE label and type, OpenAPI regenerated |
| `assess_record_use` (the `assess_use` rule read from a stored record) and a gate: a `numeric` or `classification` claim citing a knowledge unit is refused (`knowledge_use_not_allowed`) | `knowledge/uses.py`, `submit_answer.py` |

Findings 4, 6 and 7 are plain guards now (`test_knowledge_serving_contract.py`, 16 tests, one expected
failure left for PR G). One existing e2e test pins the old rule that a provider which cannot serve text gets
no text tool, and it still holds. Another had its answer's limitations extended by the new code. The only
behaviour the owner should know about: every answer that cites a packaged unit now declares up to three
caveats, which the repair loop and the prompt teach; the packs are unapproved, so this is correct.

Residual, not closed by this phase: the plan also asks that *every* `evidence_spans` locator match one that
was displayed in this run, including the template and repair paths. A knowledge unit has exactly one
passage, so it cannot be mis-cited by locator; for literature records the existing check
(`literature.check_draft`, `evidence_span_not_shown`) already requires it in the literature profile. No
change was made to profiles that do not run that check.

Verified: unit lane 3524 passed; contract + p0 184 passed; integration + e2e on PostgreSQL 16 first
run 604 passed and 2 failed (the two tests named above, then corrected); the two plus the knowledge
tests re-run green. The full five-lane figures are recorded after phase D.

## Phase D: the verdict does not depend on row order

`domain/standing.py::_dedupe` kept the first row per `(origin, molecule)`. Two rows of one document
on opposite sides of the cut-off therefore gave `corroborated` or `defer` depending on which came
first. Now:

- rows of one `(origin, molecule)` that agree on the side collapse to one **representative chosen by
  the rows, not their order** (a row that settles the side beats one that does not, then the lowest
  ref);
- rows that **disagree** are not a repetition: every one is kept, the verdict rule sees both sides
  and answers `undetermined` with `direct_measurements_disagree`, and the document still counts as
  one origin;
- a what-if that sets the document aside removes all of its rows (unchanged rule, now tested on a
  conflicting document in either order).

Guards: `tests/unit/test_standing.py` (the two PR A expected failures became eight tests, including
every permutation of three rows, a neighbour molecule measured twice in one document, and a bound that
does not settle the side) and `tests/unit/test_standing_scenario.py`.

Two limits stated, not hidden. Same-document rows that agree on the side but differ in value still
collapse to one finding, as before: the record has no assay or condition fields from which "a different
measurement" could be established, and the plan's wording (keep rows of a different assay, condition or
value) belongs to PR G with the structured K1R rows. And whether the expert accepts "a document that
contradicts itself is undetermined, not an average" is the owner's science call; it is the conservative
reading and the one the plan's table asks for (`undetermined`, both rows kept).

### Verification (2026-12-31, branch `feat/knowledge-integration-k1-k5`, last run after the review fixes)

| Lane | Result |
|---|---|
| unit + contract + p0 (SQLite) | 3798 passed, 1 skipped |
| integration + e2e (PostgreSQL 16, throwaway container) | 618 passed, 1 skipped (it reads a SQLite file), 0 expected failures left |
| `ruff check backend devops`, `check_docs.py`, `export_openapi.py --check`, `flag_report.py --check`, `devops/tests` | clean; 189 passed |
| `evals.runner --runtime scripted --packs suite:pr --trials 3` | 6 of 6 executed passed, critical 3 of 3 |
| frontend `tsc -b --noEmit`, eslint `src/shared`, policy and style lint, vitest `src/shared` | clean, 16 passed (run after phase D, the last phase that touched the frontend types) |

Earlier checkpoints: after phase C the first PostgreSQL run had 2 failures (an e2e test that pinned the old
text-tool rule, and one whose answer lacked the new limitation), both corrected; after phase I the first run had
2 (the figure tests that use a fixture figure on purpose), corrected by serving fixtures in those tests.

## Independent review

Reviewer: Codex (`codex-advise`, resolved model `gpt-6.1-terra`, reasoning effort `xhigh`, read-only sandbox),
asked to read the branch diff itself and to look first for defects that would hurt a live deployment. It
returned seven findings; each was reproduced or traced before anything was changed.

| # | Finding | Disposition |
|---|---|---|
| 1 | A `scientific` claim such as "this compound blocks hERG" citing a general-principle passage passes the deterministic gate (only `numeric` and `classification` claims are checked) | **Accepted as a limit, not changed.** Code cannot read the meaning of prose; the gate refuses what it can decide (a product value resting on a passage) and the reviewer judges the rest against `use_limits`. Mapping a prose claim to a `ClaimType` needs a field the model declares per claim, a change to the draft wire the plan keeps for later |
| 2 | An approval change did not reach a unit already registered in the session (the key did not include approval) | **Fixed.** Approval is part of the unit's digest; a unit registered as a preview and the same unit after approval are two records, with different locators (test) |
| 3 | A unit registered before this change had no `source_access`, so an old session could cite an old K2 abstract without declaring that the paper was unread | **Fixed.** A knowledge-pack unit whose depth was never recorded counts as not read (test). In a session older than this change a fresh search makes a second, new-style record beside the old one; old citations keep naming the old id |
| 4 | "Mô hình 2" (model 2) was read as "hình 2" (figure 2) and a bare label shared by two papers took the question over | **Fixed.** `mo hinh` is excluded; a label alone takes over only when it finds exactly one figure, otherwise the question is searched as usual with the ambiguity reported beside the results; naming the paper makes the lookup final (tests) |
| 5 | The two-per-document cap looked only at the first twenty ranked, so twenty from one document hid a match from another | **Fixed.** The cap fills the page from the whole ranking (test). The development-set numbers are unchanged |
| 6 | A task among several topics put zero-score definitions above matching passages | **Fixed.** Definitions come first only when every topic names a task (test) |
| 7 | `as_of` is not reachable from `search_knowledge` | **Accepted, as stated in phase H.** The date must come from the server (the question's own timeframe), not from a field the model fills in; until a source for it exists the filter is tested and unwired |

It also checked and found fine: the fallback answer path carries the new limitation text, no other
provider's `identifier.other` collides with `kp2:`, the reader-registration rule holds, and standing is
order-independent (rung summary counts still count retained rows, not origins, by design). One thing is a
deployment rule, not code: `TOXAGENT_KNOWLEDGE_MODE=test` serves fixtures and has no production guard beyond
a warning in the log, so no deployment file may set it; none does.

## Conventions the later phases implement

These names are fixed now so that PR B-L do not each invent their own.

- **work**: one document (a paper, a guideline, a ChEMBL document). **version**: one retrievable
  form of it (preprint vs published, a ChEMBL release). **unit**: one citable piece of a version
  (abstract, a section paragraph, a figure caption, one table row). **observation group**: the
  rows of one experiment inside one work. A unit is what a claim cites.
- **`unit_id`** is the passage id. **`evidence_id`** is one per unit, never one per DOI/PMID:
  the dedupe key becomes `kp2:<unit_digest>` and no longer starts from the work's identifiers.
- **locator** of a packaged unit is `kp:v1:<32 hex>`, at most 80 characters, and is accepted by
  `EvidenceSpanV2`. A human-readable position stays in the unit's own metadata.
- **`source_access`** says what was available to the reader: `full_text`, `abstract_only`,
  `caption_only`, `table_row`, `metadata_only`. `text_not_read` is derived from it. The API
  `full_text_retrieved` / `access_failed` literals are not extended; `source_access` lives in
  provenance.
- **`scientific_use`** of a stored unit is `preview_only` while its pack is not approved, with
  `can_set_verdict: false`; only an approved pack can raise it. Fixtures are a separate mode
  (Test) and never reach an Official run.
- **modes**: Test (fixtures), Pilot (curated, `proposed`, labelled preview), Official (approved
  pack, frozen release). The mode is a property of the deployment, not of a request.

## Verification record

Phase A baseline, run one process at a time on the laptop (SQLite lanes):
`tests/unit/test_knowledge*.py tests/unit/test_theory_brief.py tests/integration/test_knowledge*.py
tests/e2e/test_knowledge*.py tests/unit/test_standing*.py tests/e2e/test_standing_through_the_product.py
tests/unit/test_research_effort.py tests/e2e/test_adaptive_research.py
tests/e2e/test_subjectless_research.py tests/p0` -> 312 passed, 16 xfailed (the 16 are the
reproductions above). `--runxfail` shows each failing on its intended assertion.
