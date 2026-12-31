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
- A phase is closed only when its tests are green in every backend lane (unit, contract,
  integration, e2e, p0, and integration + e2e on PostgreSQL) and ruff is clean on the files it
  touched. The next phase does not start before that.
- The plan separates what code can fix from what a curator or the data owner must decide.
  Phases A-D are code and need no approval. Phases E-L need curators (task cards, rules,
  glossary), a data owner (rights, egress channels) and, for K1R, a frozen ChEMBL release. This
  work builds the mechanism for those phases against fixtures and leaves every pack at
  `proposed`. **No pack is flipped to `approved` here**; that is the owner's call.

| Phase | Scope | Status |
|---|---|---|
| A | Reproduce the defects as tests, fix nothing; write the shared conventions | **in progress** |
| B | One evidence record per citable unit; a locator the answer wire accepts; read back the right passage | open |
| C | Read tools without an outside provider; `source_access`; unapproved packs are preview-only | open |
| D | Standing is invariant under the order of rows | open |
| E-L | Task cards, K2 ranking, K1R rows, K5 guidance, K4 tied to its paper, intake, files, acceptance | open; need approvals |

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
