# Agent layer: implementation status of M0-M3

Written for engineers and the science team who will review, deploy or extend this work.
Status as of 2026-12-30, on branch `feat/answer-figures` (nothing committed; the working tree
also holds earlier uncommitted work of the owner, listed at the end).

The plan is [design-and-use-cases.md](design-and-use-cases.md); this file says what was built
against it, where, how each part is verified, and — as plainly — what was **not** done and why.

## At a glance

| Milestone | Built | Exit condition in the plan | State |
|---|---|---|---|
| **M0** correct facts | one public event projection; one trusted-conclusion selector; per-occurrence claim spans; fallback by endpoint and assay; stored-field lookup with no model; explanation-to-prediction binding; four-state source vocabulary; summary independent of figures | no wrong target, no proposal read as a conclusion, in the regression suite | met on the regression suite (see "Verification") |
| **M1** check and rebut | what-if on a copy with restore; score bar; six-state summary; "not checked" statement | correct state for agree, oppose, disagree, indirect-only, service down | met |
| **M2** discuss with knowledge | knowledge packs K0-K4, two retrievals, `search_knowledge`, `submit_theory_brief`, hypothesis diagram, controlled web lane, 17-P0 index | a review paper explains a principle but never counts as the compound's measurement; all 17 P0 in pilot scope | met for the code and the contract; **the packs are a pilot seed, not the planned corpus** |
| **M3** multimodal | figure store with per-action rights, open-the-original, figure editing by conversation, table of sources, DOI status check, passage comparison | more checkable by the reader without losing fidelity, privacy or figure rights | met for the code; the figure set is small by design |

## What changed, by milestone

### M0

| Audit item | Change | Code |
|---|---|---|
| P0 draft shown in the live log (57/57 rejected drafts) | allow-list of tools and argument names that may be previewed; the same rule applied to stored events; rejection payloads keep rule code and path only; model thinking is a redacted marker | `domain/public_progress.py`, `streaming/public_events.py`, `tools/runner.py`, SSE and `events:list` |
| P0 chip pointing at another field (28/482) | the resolver records the UTF-16 span of every substituted value; persisted in `claims.marks` (migration 0034); the page links by span and never by searching the prose; a value two claims share is not linked by search | `validation/answer/claim_resolver.py`, `domain/answer.py`, `lib/answerMarkdown.ts` |
| P0 proposal shown as "Có thể nói" (21/21) | one selector over stored dossiers, cases and live cases; served as `trusted_conclusion`; the board shows a withheld proposal only inside a closed, labelled block | `domain/scientific_case/trust.py`, `api/routes/cases.py`, `DossierBlock`, `InvestigationBoard` |
| P0 refused sentence copied into "confirmed facts" | facts are the server's label for a field plus the value read; old results re-rendered the same way | `validation/public_facts.py`, `harness/gateway/release.py`, `completion.py` |
| Fallback: Tox21-only empty, no threshold, no figure in prose, first check quoted | fallback built per endpoint and assay from stored fields, digits that tell score from threshold apart, newest check that reached a verdict | `validation/fallback.py` |
| Lookup | a plain field question is answered at admission from the snapshot, no model, no run counted; a compound named in the question must be a name the user already used in the session, and the answer quotes it back (otherwise the question goes to the investigator, so "the hERG score of caffeine" is never answered with the session's other compound) | `application/conversation/lookup.py` |
| XAI binding (U07/U08/U11) | an explanation is checked against subject, analysis, target, model, weights and atom order; a mismatch is withheld and never called a predictor error | `domain/explanation_binding.py`, `get_explanation_slice`, report inputs |
| Missing state (U37/U42) | four states, told apart: found / asked and empty / could not be asked / not asked | `validation/public_facts.py::lookup_state_segments` |
| Figures lost with the summary | the statement is composed before, and survives, a drawing failure | `api/routes/artifacts.py` |

### M1

* `POST /sessions/{s}/observations/{id}/what-if` — read-only: the stored check is copied, the
  named sources set aside (and every row of the same document), and the *same* rule
  (`standing.conclude`, extracted from `assess`) applied. Restoring is asking again with nothing
  set aside. UI: "Nếu bỏ một nguồn thì sao?" under the summary.
* Score bar (`report/score_visuals.py`) from the two stored numbers, with table and alt text;
  asked for by `answer_figures` specs (migration 0035).
* Summary states: a neighbour-only check says "leads, none verifies this molecule"; an answer
  that rests on a prediction and no check says "not checked".

### M2

* `knowledge/`: packs (`manifest.json`, sources, passages, assets) with a content hash, rights per
  action, and approval; **K0** computed from the running catalogue and the explainer's recorded
  measurements; **K1-K4** under `knowledge/packs/`, built reproducibly by
  `scripts/build_knowledge_seed.py` from Europe PMC, arXiv and PubChem.
* Two retrievals by purpose (`about_subject`: exact identity only; `principle`: no need to name
  the compound); BM25 only, bilingual through a small glossary.
* `search_knowledge` and `submit_theory_brief` (decision_support roster 24 → 26). A passage becomes
  an accepted, *contextual* evidence record, so every existing citation rule applies; a principle
  declared as direct evidence is refused; leaning on one requires the new limitation
  `background_not_measurement`.
* The theory brief stores, per hypothesis, principle / bridge / support / challenge / alternative /
  decision limit / next question; the server checks each against what the run read, generates the
  gaps, refuses a brief when a direct measurement exists, and draws the diagram.
* Controlled web lane (`research/providers/web_search.py`): off unless
  `TOXAGENT_WEB_SEARCH_API_KEY` is set; named domains only. A query is refused (`research/web_guard.py`)
  when it carries a structure the run holds (typed or canonical form), a name the server holds (matched
  as words, so `X-17`, `X 17` and `X17` are one name and `Tox21` is not `X-21`), or anything shaped like
  a structure (InChI, InChIKey, SMILES) even when no compound is bound to the run.
* `tests/p0/test_p0_conformance.py` indexes the 17 P0 requirements, each with a valid and a
  misleading case, and fails if a named proof disappears.

### M3

* K4 figure rights per action (`knowledge/assets.py`): `embed` only when the rights allow *and* the
  product holds the file; otherwise caption, licence and link; export is stricter than project view.
  The file name in a manifest is not trusted: it must be relative, free of `..`, and resolve (links
  followed) to a regular file inside its pack, in both the display decision and the file route.
* `answer_figures` specs hold names, never values or URLs; the reader or the conversation can add a
  score bar, a table of the check's sources, a figure of a paper, or a request to hide one of the
  check's figures; a change is a new revision; "hiện lại" restores.
* Conversation commands ("đổi sang dạng bảng", "bỏ phần chất gần giống", "hiện lại") are applied by
  the server at admission, with no model, and only when every word is part of a plain request.
* `POST .../evidence/{id}/status-check` (Crossref): a retraction rejects the record for new answers
  and lists the claims that cited it; a correction is reported only; "no notice" is never "fine".
  Off unless `TOXAGENT_SOURCE_STATUS_ENABLED`.
* `GET .../evidence/{id}/compare`: two passages side by side with the numbers each states; it does
  not say which is right.

## Decisions taken without the owner (please confirm or reverse)

1. **Reasoning text leaves the public feed.** `agent.reasoning` events are kept for audit but served
   as a marker only. The live log no longer shows the model's thinking.
2. **A plain field question never reaches the model** (and works when no model key is set). The
   parser is deliberately narrow: a word it does not know sends the question to the investigator, and
   so does a compound name the user has not used earlier in the session (the server holds no label for
   a compound and cannot tell "aspirin" from the analysed "X-17").
   Five existing e2e tests asked "What is the hERG result?" to exercise the read route; they now ask
   a read-shaped question that is not a plain field.
3. **New limitation code** `background_not_measurement` (API enum, UI label, OpenAPI regenerated).
4. **Decision_support roster 24 → 26** (`search_knowledge`, `submit_theory_brief`). Ceiling raised in
   `tests/unit/test_tool_registry.py`; the capability matrix and architecture inventory regenerated.
   Tool schemas are most of the investigator's prompt: measure the cost before enabling widely.
5. **Four proposed skills are not shipped as skills.** They are written in full under
   `agent_profiles/scientific_skills_proposed/` and are *not* offered, because the repo's rule is
   promotion only after a paired ablation with cases the tags name. What they would teach is
   enforced in code regardless (table in that README).
6. **Packs are files, not tables.** Reviewable in git, versioned by hash, no migration. Every shipped
   pack is `proposed`; an answer citing one says so.
7. **The web lane and the DOI check are closed by default.** Opening a new outward channel is a
   person's decision.

## Not done, and why

* **One live model run only.** Every flow was exercised on the scripted runtime and the stubs. A
  single real run (qwen/qwen4-35b-a3b via OpenRouter, in-process with a stub predictor, about one
  cent) asked the Y-04 question: the model searched the knowledge packs twice, read three records,
  submitted a theory brief the server accepted, was refused once on the first answer draft and
  corrected it, and the answer was published (not a fallback) with the `background_not_measurement`
  limitation and the hypothesis diagram. That is one run: it shows the roster is usable, not how often
  a model gets it right, and the reviewer's verdicts on background claims are unmeasured.
* **The corpora were expanded on 2026-12-30 and are collected, not approved.** K1R (new): hERG IC50
  records of 31 compounds from ChEMBL, one passage per paper (135 records, 96 sources); K1 stays the
  four synthetic fixtures. K2: 28 sources (target ~25). K3: four PubChem records and 12 misreading
  examples *drafted by the builder* from them, each with a verbatim quotation checked at build time
  and a scope note saying no curator reviewed it (target 10). K4: 17 real figure/table records,
  3 public-domain drawings held as files, 5 synthetic refusal cases (target 10 assets + 5 refusals).
  The plan's targets are met in number; what is **not** met is the plan's owner and approval step:
  nothing is approved, the sources were chosen to fill the P0 gaps rather than by a domain
  curator, and no real *third-party* figure inside an open paper was found, so that refusal case
  remains synthetic. The two heavy Europe PMC full texts (CiPA 2016, Sager 2014) returned HTTP 500,
  so their figures are not recorded.
* **Dense retrieval is not enabled** (it would send the query out; the plan keeps it only if it finds
  passages BM25 does not, on a held-out set that does not exist yet).
* **The web lane and the Crossref check were tested with mocked transports**, never against the live
  services (no key; the Crossref channel is closed).
* **A retraction is persisted as a record status change**, not as a dated event; the "when" lives in
  the rejection reason.
* **Short follow-ups with a pronoun** ("Điểm của nó?") go to the investigator when the session holds
  more than one endpoint, on purpose.
* **The evaluation of added value (arms A-D) and the reader study were not done.**
* **PostgreSQL was run once, on 2026-12-30, in a throwaway container** (`postgres:16-alpine`, removed
  afterwards): `alembic upgrade head` from an empty database reached `0035_answer_figures`; the two
  `postgres`-marked files passed; `tests/integration` + `tests/e2e` gave 511 passed, 1 skipped (a test
  that opens the SQLite file by design). Two edits made while that run was in progress (the lookup's
  name rule, the web guard) are covered by a second PostgreSQL run of the files that exercise them
  (32 passed), not by the 511.
* **P1 cases** covered: U16 (earlier), U21 (one document = one source), U22, U23, U41 (access depth
  shown), U44/U45 (hypothesis map, figure of a paper), U48 only as "no". Not covered: U10, U17, U18,
  U20, U24, U27-U30, U32-U36, U38-U40, U46-U47, U49-U56 and the rest of P1/P2.

## Coverage of the 72 situations (audit 2026-12-30)

Read against `design-and-use-cases.md`, from the code, the tests and the front end; not a test run. *built* = a shipped path with a named test or an explicit guard; *partly* = the data or the tool is there but this case has no proof of its own, or only half of it exists; *not built* = nothing found.

| Tier | Count | built | partly | not built |
|---|---|---|---|---|
| P0 | 17 | 17 | 0 | 0 |
| P1 | 40 | 9 | 19 | 12 |
| P2 | 15 | 0 | 8 | 7 |
| **All** | **72** | **26** | **27** | **19** |

**P0 (17):** U01 U02 U07 U08 U11 U13 U14 U15 U19 U25 U26 U31 U37 U42 U43 U67 U68 are all indexed in `tests/p0/test_p0_conformance.py` with a valid and a misleading proof each (18 valid, 22 misleading), and the index fails if a named proof disappears. The proofs run on the scripted runtime and stubs; one real-model run exists (Y-04), which shows the roster is usable, not how often a model gets it right.

**P1**

| Case | State | Evidence or gap |
|---|---|---|
| U03 | partly | Thresholds and the policy snapshot are stored and read by lookup; "who set it, default or override" is not answered by code. |
| U04 | partly | The uncalibrated-probability limitation travels with every score answer; no dedicated explanation of what a score means. |
| U05 | partly | The predictor's applicability field is stored and readable by the investigator; no case test. |
| U06 | partly | Model/explanation binding is checked (`test_model_binding_matrix`); no user-facing "did it use the model I chose" answer. |
| U09 | partly | K0 holds the explainer's recorded validation; no end-to-end case. |
| U10 | not built | No comparison of explanations across writings of one structure. |
| U16 | built | Bounds stay bounds (activity summary, scientific procedures; K1R carries bound records). |
| U17 | partly | The standing rule keeps other-readout records out of the verdict; no approved mapping rules. |
| U18 | not built | No intake of another group's reference label. |
| U20 | not built | No salt, isomer or stereo handling beyond the exact structure key. |
| U21 | built | A paper that restates another is not a second source (`standing_scenario`). |
| U22 | built | Crossref status check (closed by default; tested with mocked transports only). |
| U23 | built | Passage comparison (API and UI). |
| U27 | partly | Indirect evidence is worded as leads; no assessment of why an analogue is relevant. |
| U28 | partly | The evidence table and the comparison put records side by side; no logic for conflicting analogues. |
| U29 | built | Theory brief: principle, bridge, support, challenge, alternative, decision limit, next question, each checked by the server. |
| U30 | partly | `search_knowledge` states what was searched and why it was empty; no case test of "stop and say so" beyond the brief's refusals. |
| U32 | partly | `critique-case` skill is shipped; no test that it avoids false balance. |
| U33 | partly | `next_question` exists in the theory brief only. |
| U34 | not built | The user's own reading is not stored apart from facts. |
| U35 | partly | `update-case-across-turns` and claim-scoped repair exist; no flow for a corrected input. |
| U38 | partly | Web lanes built (Tavily, SearXNG; SearXNG measured); a found page is a candidate and is never read before citing (no page reader). |
| U39 | not built | No citation tracing (OpenAlex not built). |
| U40 | not built | Search has `date_from` only; no as-of cutoff. |
| U41 | built | Access depth is stored and the answer owes "full text not read". |
| U44 | built | Hypothesis map, drawn by the server from the stored theory brief. |
| U45 | built | Figure of a paper with its rights: K4, API, UI; opens the original when no copy may be shown. |
| U46 | not built | The OCR service reads structure images into SMILES only, not charts. |
| U49 | partly | One-call Tox21 read exists; no matrix view. |
| U50 | partly | K3 definitions and misreading examples (drafted, not reviewed). |
| U51 | partly | K3 misreading examples (drafted, not reviewed). |
| U52 | partly | openFDA is in the evidence ladder; no case separates a label warning from a measurement. |
| U54 | partly | K0 lists what runs and lookup says when a field is not held; no dialogue test. |
| U55 | not built | No comparison of two predictions. |
| U56 | not built | No comparison of two model versions on one sample. |
| U61 | not built | No intake route or UI; K5 seeds are a build-time list. |
| U62 | not built | No table-row intake. |
| U64 | not built | No saving of an interpretation for the team. |
| U69 | built | Event stream resumes (`Last-Event-ID`, `after_sequence`, `events:list`; `test_event_stream`). |
| U70 | partly | Answers follow the session language; no rewrite proven to keep IDs and values. |

**P2**

| Case | State | Evidence or gap |
|---|---|---|
| U12 | not built | No comparison of two explainers. |
| U24 | not built | No walk from a review to its original studies. |
| U36 | partly | A session can hold several analyses and asks which is meant; no restore-the-right-dossier case. |
| U47 | partly | Attribution can be painted only with a known atom order (`explanation_binding`); the report block renders it. |
| U48 | partly | A cut-off slider exists in the known-drug figure; nothing for the model's own score. |
| U53 | partly | `get_prioritisation_decision` and the screening skill; no case test. |
| U57 | not built | No triage list across cases. |
| U58 | not built | No portfolio counts. |
| U59 | not built | No filter by explainer stability. |
| U60 | not built | No hand-off bundle for the ML team. |
| U63 | partly | One DOI or PMID is one record in a session; no cross-user fingerprint. |
| U65 | partly | The status check lists the claims that cite a retracted source; exported versions are not frozen. |
| U66 | not built | No sharing of corpora across teams. |
| U71 | partly | Whole-session PDF export; no audience-chosen one-pager with an audit appendix. |
| U72 | partly | Frozen-case evaluation harnesses exist; no reader-behaviour comparison. |

### The rest of the plan

| Plan item | State |
|---|---|
| Read-only questions go through code, not the model | built: stored-field lookup, figure commands, what-if (no model, no run counted) |
| Tool search (do not load every schema into every question) | not built: the decision_support roster is 26 tools, all loaded |
| MCP integrations (Tavily, OpenAlex, Brave) | not built as MCP: Tavily and SearXNG are REST lanes, Crossref is REST, OpenAlex and Brave do not exist |
| Per-assay policy pack for Tox21 verdicts | not built, by the plan's own instruction (no automatic verdict beyond hERG) |
| Theory contract for compounds without data | built: `submit_theory_brief`, hypothesis map |
| Skills | 6 shipped; 4 written and kept out of the catalogue until a paired ablation (`prediction-discrepancy`, `reason-from-theory`, `read-across-limits`, `research-dialogue`); 2 not written (`source-lineage`, `visual-explanation`); no rule that picks a skill by the remaining gap |
| Model-chosen figures (`plan_visual`, `ResponsePlan`) | not built: the server composes figures by rule and the reader or chat commands ask for others |
| Figures from data, from a paper, hypothesis diagrams, editing by conversation | built |
| 1-3 suggested next actions after each answer | not built (no front-end component, no server field) |
| Hypothesis map you can touch to open a principle | not built: the map is drawn once by the server |
| Matrix of assays, triage list, before/after timeline | not built |
| One public projection for chat, events, dossier, print | built (P0 U67/U68) |
| Arms A-D, reader study, the plan's metrics | not done; only search recall (`evals/search`) and the P0 proofs exist |
| Decisions the plan leaves to the team (data scopes, who approves packs, first MCP) | open: channels are closed by default, pack owners read "to be assigned" |
| Demo script, 5 steps | steps 1, 2, 4, 5 run; step 3 stops at "add D2" because a user cannot add a source (U61) |

### Back end, front end, and around them

* **Back end:** migrations 0034 and 0035 (checked on PostgreSQL once); new routes for what-if, answer figures, knowledge
  packs and assets, source status and passage comparison; tools `search_knowledge` and `submit_theory_brief`; six packs;
  a SearXNG lane and a lane chain; the ranked Europe PMC query; the K5 crawler.
* **Front end:** trusted-conclusion block, claim links by span, what-if panel, score bar, evidence table, hide/restore of
  figures, figure of a paper, status-check button, passage comparison, background note, the public run trace, and (earlier)
  whole-session PDF. Verified by unit tests and Playwright stories with mocked data; not exercised against the live
  back end with the new routes.
* **Around:** nothing of this is committed (234 paths on `feat/answer-figures`, `origin/main` is still `325bf3a`) and none
  of it is deployed; the live site runs without migrations 0034/0035. No cross-model review (Codex) has been run on
  M0-M3 or on the search work.

## Search pipeline (2026-12-30)

Built and measured in [search-pipeline.md](../../agent-layer/search-pipeline.md): a ranked query for
method/principle questions (Europe PMC recall@5 on 20 known papers 0 -> 14; 5 of 10 on the half not used to
tune it), a SearXNG web lane with a fallback chain to Tavily, one-source-counted-once for web hits that are a
paper's own page, and a 30-query known-item evaluation (`backend/control/evals/search`). SearXNG answered
well while its engines did (agency pages 6/6 at rank 1, papers 13/20 at top five) and was then blocked by
DuckDuckGo and Google within ~100 requests, so it is a first lane for light use, not the only one. Tavily was
not measured (no key); the `site:` scoping question is open. K5 followed the same day: agency pages collected once into a local pack (15 pages, 229 passages; FDA, EMA, EPA, Tox21), with robots.txt and crawl delays honoured, each agency's permission sentence checked verbatim, and a crawl log. OECD, NTP and EFSA would not serve this client and are recorded as not collected. Found and closed while doing it: the compound-name query plan (names the server holds) could follow a web-routed request onto the web lane, past the refusal that reads only the model's own words. Decisions for the owner: whether to run SearXNG
at all on the public deployment, and whether the ranked query should replace, as it now does for ordering,
or only add to the model's own results.

## Operating notes

* Migrations: `0034_claim_marks`, `0035_answer_figures` (head). Answers written before 0034 have no
  spans and are shown without guessing.
* API: `make openapi` was run; the checked-in schema and types are current.
* New settings: `TOXAGENT_SEARXNG_URL` (the free web lane; see [search-pipeline.md](../../agent-layer/search-pipeline.md)), `TOXAGENT_WEB_SEARCH_API_KEY`, `TOXAGENT_WEB_SEARCH_URL`, `TOXAGENT_WEB_ALLOWED_DOMAINS`,
  `TOXAGENT_SOURCE_STATUS_ENABLED`, `TOXAGENT_SOURCE_STATUS_URL`.
* Rebuild the packs: `python backend/control/scripts/build_knowledge_seed.py [--offline-cache DIR]`.

## Verification

Last runs (2026-12-30): the full backend suite on SQLite gave 3,735 passed and 6 skipped before the
hardening below; after it, unit + contract + p0 gave 3,266 passed and 1 skipped on SQLite, and
integration + e2e ran on PostgreSQL (see above). The hardening itself is `research/web_guard.py`, the
named-compound rule of the lookup, and the file-path containment in `knowledge/assets.py`, each with
its own tests. Frontend (not touched by the hardening): 343 unit tests, typecheck and lint clean,
58 Playwright stories passed. After the corpus expansion (same day): unit + contract + p0 + the
knowledge e2e files gave 3,308 passed and 1 skipped, and `tests/integration` + `tests/e2e` gave 511 passed
and 5 skipped (the PostgreSQL-marked files) on SQLite. The laptop swaps heavily while the public stack and the editor run: a
single full-suite run on SQLite crawled at about 1 test a second there, so the suites were run in
slices. Run on the test venv, sequentially:

```bash
cd backend/control
.venv-test/bin/python -m pytest tests -q            # unit, contract, integration, e2e, p0
.venv-test/bin/python -m pytest tests/p0 -q         # the 17 P0 requirements
cd ../../frontend && npm run typecheck && npx vitest run && npm run lint
```

## Other uncommitted work in the tree

Untouched by this work and still uncommitted: the claim-scoped repair, scorecard and ladder
benchmark changes, and `backend/predictor/evals/xai/*` (the owner's), plus the earlier agent-answer
figures work on this branch. Review them separately when committing.
