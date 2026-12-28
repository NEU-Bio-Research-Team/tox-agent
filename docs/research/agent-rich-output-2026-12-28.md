# The agent's output layer: what it can say today, and a design for showing evidence when the models are wrong

Written for the project owner, to decide what to build next in the agent layer.
**Research and proposal, 2026-12-28. Phase P1 was built the same day (section 11),
uncommitted.** Sections 1-10 are the research as written before building; section 11
says what was built, where it differs, and what a live run found. Every statement about
the repository was read from the working tree on 2026-12-28 (uncommitted edits
included); every statement about other products carries its verification status in
section 9.

## 1. Summary

1. **The agent can only emit text.** Its one way to finish is `submit_grounded_answer`,
   whose draft has `answer_markdown`, claims, limitations, next steps, evidence
   relations and a posture, and no field for a figure, table or chart. The chat renderer
   then deletes images on purpose (`img: () => null`) and allows no tag beyond `p`,
   `h3`, `h4`, lists, `table`, `a`, `code`, `pre`, `blockquote`.
2. **The pieces for pictures already exist, in the wrong place.** RDKit drawing in the
   predictor, an SVG allow-list sanitizer, a hashed object store, attachment rows with
   caption and alt text, an authenticated figure route, and a React component that
   fetches it. All of it serves *reports*. The chat agent cannot create or reference a
   figure: `get_or_create_explanation` and `get_explanation_package` are in the
   `report_build` profile only, and `decision_support` reads importances as numbers.
3. **"The explainer is wrong" is the measured baseline, not an edge case.** On the
   42-molecule panel (2026-09-09, `grad_x_input_v2`) the highlighted atoms beat random
   atom deletion on 15 of 34 molecules for hERG and 14 of 35 for Tox21 NR-AR, and on
   NR-AR the median effect of the top atoms (0.038) was *below* the random control
   (0.045). A better-looking attribution picture would add confidence, not information.
4. **So the right visuals are the ones that carry information the models do not.** The
   evidence ladder (`assess_prediction_standing`) already returns structured, citable
   data of that kind: measured values of this molecule, measured values of neighbours
   with their structures and similarity, which sources were searched and came back
   empty or unavailable. Nothing draws it.
5. **Do not copy "the model writes the chart".** Claude and ChatGPT let the model write
   code that renders the visual; that is acceptable where a number is not a claim. Here
   every number must come from a tool and a molecule must be drawn from its SMILES, so
   the model should *propose* a visual from a small closed vocabulary and the *server*
   should draw it, exactly as it already resolves `{{local_ref}}` to a value.
6. **Build order:** (P1) the server attaches deterministic visuals after the answer is
   committed, with no model involvement, no tokens, and offline tests; (P2) the model
   chooses among them through a typed `visuals` field; (P3) interactive rendering from
   the same spec. Free-form model SVG/HTML for data, image-generation models for
   molecules, and MCP Apps iframes are not recommended now.
7. **A bet, stated as one.** Prior work says explanations raise acceptance of the AI's
   advice whether or not it is right. Independent-evidence visuals are expected to help
   only because they give a reader something to disagree *with*; that has to be shown
   with readers, not assumed (section 8).

## 2. How the output path works today

```
model ── submit_grounded_answer(draft v2) ──▶ resolve (server reads each claim's value)
      ──▶ hard validator (numbers, citations, wording, limitations) ──▶ candidate
      ──▶ code checks + independent reviewer ──▶ release gate (one repair) ──▶ publish
      ──▶ Message parts: TEXT + ANSWER_REF [+ RESULT_REF, DOSSIER_REF]
      ──▶ browser: AnswerRenderer = ReactMarkdown + claim chips + sources + limitations
```

| Layer | What exists | Where |
|---|---|---|
| Draft schema | `answer_markdown` (≤20,000 chars), ≤64 claims, limitations, next steps, relations, posture, optional stop | `validation/answer/draft_wire.py` |
| Value placement | `{{local_ref}}` in the markdown is replaced by the server-rendered value of that claim | `harness/context.py` (`ANSWER_FORMAT`), `validation/answer/claim_resolver.py` |
| Message parts | `TEXT`, `ANSWER_REF`, `REPORT_REF`, `DOSSIER_REF`, `RESULT_REF`, `IMAGE_REF` (user uploads only), `TOOL_CALL`, `ERROR` | `domain/message.py` |
| Renderer | allow-list of 18 tags, `img` removed (PROD-08), claim links become chips | `frontend/.../answer/AnswerRenderer.tsx` |
| Figures (reports only) | RDKit SVG in the predictor, `sanitize_svg`, content-hash key, `Attachment`, `ReportFigure` row with caption, alt text, endpoint, observation id; route `/sessions/{s}/reports/{r}/figures/{f}` | `predictor/.../depiction.py`, `report/figures.py`, `api/routes/reports.py`, `frontend/.../report/parts/ReportFigure.tsx` |

Two design rules in the figure code are worth keeping because they answer the hardest
question this feature raises. A figure is **bound to what it depicts** (endpoint, assay,
observation) so the validator can refuse one that drifted onto the wrong section, and
the report agent **never receives bytes or a URL, only a `figure_id`** ("do not expose
both low-level figure rendering and attachment storage to the agent").

## 3. Why the layer reads as patchy: findings

Each row was checked in the tree; none was run live.

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| F1 | The answer is one markdown blob plus side lists; there is no typed block model. Any new output kind (figure, table, callout) needs a schema change, a validator rule and a renderer change at once. | `draft_wire.py`, `AnswerRenderer.tsx` | Output richness is blocked by structure, not by any one feature. |
| F2 | Figure drawing exists in three places: RDKit SVG in the predictor, client-side `smiles-drawer` (`MoleculeDepiction`), and the attribution bar list in `AtomHighlightDepiction`. The component's own comment says smiles-drawer cannot align to atom indices, which is why it falls back to bars. | `AtomHighlightDepiction.tsx`, `depiction.py` | A chat figure would be a fourth path unless one renderer is chosen. RDKit already draws by atom index and is on the server. |
| F3 | **Corrected 2026-12-28 (this row first overstated it).** `AtomHighlightDepiction.tsx` says its bars are single-hue, "no red/green" (D-XAI-7); the server drawing above them uses a signed red/green ramp (XAI-02), with `+`/`-` notes and an in-image legend. These are two components doing different jobs (bars show size, the drawing shows direction), and the red/green pair was a documented choice, not an oversight. What was wrong: a comment claiming the pair stays distinguishable *in greyscale*. Measured: it does not by lightness (L* about 48 against 55), and it does under simulated red-green deficiency (delta-E 65 or more). | `AtomHighlightDepiction.tsx`, `depiction.py:36-44`, `tests/unit/test_palette_colour_vision.py` | No palette change. The comment is corrected, the frontend note says the bars are magnitude only, and a test holds the measured claim. |
| F4 | The repair turn gets the investigator's whole prompt, which names 10 tools the repair profile cannot call, and says "You have one correction attempt" while the deployment allows 3 answer candidates (+2 submissions when repairing). | built offline on 2026-12-28; `ANSWER_FORMAT`, `submit_answer.py:139`, `.env` | **Fixed 2026-12-28** (section 11). Not an output-layer fault, but it is the same pattern: prompt text accreted from incidents ("nine live runs, 2026-12-24") rather than composed per turn. |
| F5 | The chat agent reads attribution only as numbers (`get_explanation_slice`: atom/bond/token importances; `get_attribution`: per-token, `cost_class="expensive"`). The picture a researcher sees in a *report* is never available to a *chat* answer. | `tools/definitions/analysis.py:388-418`, `tool_profiles.json` | The same compound can have a figure in the report and none in the conversation that explains it. |
| F6 | **What the ladder finds is lost on the way to the reader.** Study 4, `D_on`: the ladder ran on all 60 molecules, said `defer` on 14 of the 30 wrong predictions and on none of the 30 right ones, yet 21 of the 60 answers did not reach the researcher as a narrative (14 fell to the deterministic fallback, 7 were released as confirmed facts only). Checked on the records, **none of the 14 fallbacks carries the ladder's verdict**; the 7 facts-only releases do, but state no call. Of the 14 errors the ladder found, 6 became a right answer and 6 got no answer (4 fallback, 2 facts-only). | `docs/results/ladder-benchmark-2026-12-24.md`, "Where `D_on` loses what the ladder found" (owner's uncommitted edits) | The verdict is computed by code and then depends on the model's prose to be shown. A figure attached by the server does not depend on the prose, so it survives exactly the paths where the narrative fails. |

## 4. The thesis: choose a visual by the information it adds

An explanation picture is persuasive independent of its correctness. Two results from
the human-AI decision literature (read from abstracts and summaries, not from the
full papers; see section 9):

- Bansal et al., CHI 2021: on three NLP tasks, AI assistance produced complementary
  gains but **explanations did not add to them**, simpler cues such as the AI's
  confidence did about as well, and explanations **increased acceptance of the AI's
  advice even when it was wrong**.
- Buçinca et al., CSCW 2021 (199 participants): **cognitive forcing functions**
  (asking the person to decide first, or to rule out an alternative) reduced
  overreliance more than simple explanation designs, did not remove it, helped people
  with high need for cognition most, and were rated least favourably.

Read together with F3's measurement, the consequence for this product is concrete:

> A polished heat-map of an attribution that is not measurably better than deleting
> random atoms should not be the headline visual of an answer about whether the
> prediction is right.

The visual vocabulary below is therefore sorted by *independence from the two models*.

| Visual | Draws | Independent of predictor? | Independent of explainer? | Data source today |
|---|---|---|---|---|
| **V1 Standing strip** | predicted probability and the decision cut-off beside measured values of *this* molecule, on one axis, with `<`/`>` relations and units; disagreeing measurements shown as separate marks, never merged | yes | yes | ladder `measured_here` readings (`domain/standing.py`) |
| **V2 Neighbour panel** | the query structure beside the nearest measured analogues, each with similarity and measured value, shared substructure highlighted | yes | yes | ladder `measured_nearby` readings carry `molecule`, `similarity`, `side` |
| **V3 Ladder status** | the four rungs as a diagram: found / searched and empty / source unavailable, and the resulting verdict (`corroborated`, `defer`, `undetermined`) | yes | yes | `Standing.rungs`, `why_undetermined`, `missing` |
| **V4 Score against cut-off** | one endpoint's probability, its cut-off, applicability status; Tox21 as twelve separate small panels in a fixed order, **no summary mark and no severity ordering** (ADR 0002) | no, it *is* the predictor | yes | analysis slice |
| **V5 Attribution figure** | the atom/token importance map | no | no, it *is* the explainer | existing report figure |
| **V6 Claim support map** | which claims were code-checked, reviewed, blocked, repaired | n/a (describes the answer) | n/a | decision state, already in the audit view |

Rules that follow, none of them new constraints, all restatements of the invariants:

- V1-V3 may be shown without qualification beyond their own `may_say` / `must_not_say`.
  V4 is labelled a model score. **V5 carries the measured faithfulness statement inside
  the figure** (`explainer_validation.model_view` already writes it), not in the
  surrounding page, and is collapsed by default whenever the measurement says
  `not_better_than_random_control`.
- Order matters (the forcing-function point): V1-V3 come *before* V4-V5 in the answer.
- A visual never combines endpoints or assays into one mark. No red/green as
  toxic/safe; a sequential or diverging pair that survives colour-vision deficiency,
  plus alt text that states the same facts (`alt_text_for` already does this).
- A picture of "nothing found" must look different from "could not ask" (ladder rule 3).

## 5. What other products do, and what transfers

| Product / spec | What it does | What transfers | What does not |
|---|---|---|---|
| Claude inline visuals (official post, 2026-03-12) | charts and diagrams appear inline, temporary, changing as the conversation moves; on by default; Claude decides when to build one | placement: inline, in-flow, not a side panel; the model may *choose* to show one | the post says nothing about where a chart's numbers come from or how they are checked |
| ChatGPT interactive answers (reported 2026-10-07) | charts, diagrams, forms, small calculators inline | interactivity as a later phase | **unverified**: only aggregator pages found; no OpenAI source read |
| Code-execution tools (Anthropic code execution + Files API; OpenAI code interpreter) | the model writes Python in a sandbox; generated files come back as file ids (Anthropic: ids in the tool result, download via Files API; OpenAI: `container_file_citation` annotations) | the *shape*: bytes stay out of the model's context, the model gets an id, the host fetches the file. This is already how `figure_id` works here | letting the model write plotting code. The numbers in the plot are then the model's, which the product forbids; OpenAI developers also report annotations missing for some models |
| MCP Apps (spec status "Stable (2026-01-26)") | a tool declares `_meta.ui.resourceUri` pointing at a `ui://` HTML resource (`text/html;profile=mcp-app`), rendered in a sandboxed iframe; default CSP `default-src 'none'`; text-only fallback required | worth knowing if the tools are ever exposed to external MCP hosts | it moves *arbitrary HTML* into the page. Same-origin sandbox proxy plus declared CSP domains is a lot of surface for a first step, and our figures are static data |
| AG-UI (event protocol with state snapshot/delta) | transport for agent events to a frontend | the product already has its own event stream (`agent.trace`, run events) and the inspector | **secondary sources only**; no reason to adopt |

The pattern behind all of them is that the **model writes a program and a sandbox runs
it**. That works when a wrong number is a cosmetic bug. Here a wrong number or a
hand-drawn molecule is a scientific error, and the validator exists to prevent exactly
that. The transferable idea is the opposite one: keep the model out of the pixels.

## 6. Proposed design: the model proposes, the server draws

### 6.1 A visual is a spec made of references

```jsonc
// new optional field of the draft, say grounded-answer-v3 (v2 stays valid)
"visuals": [
  {
    "local_ref": "standing_strip",
    "kind": "standing_strip",          // closed enum: V1..V4, V6; V5 only by reference
    "inputs": ["herg_p", "ladder_here"] // local_refs of claims, or ladder refs; never values
  }
]
```

- `kind` is a closed list. A kind declares which input types it accepts; the validator
  refuses a spec whose inputs do not fit (for example V1 with no cut-off) the way it
  refuses a claim without an `observation_id`.
- **No value, label, colour, axis range, SMILES or caption is written by the model.**
  The server resolves the inputs to observations and readings it already holds, draws
  with RDKit and plain SVG code, and writes the caption and alt text from the same data
  (the pattern of `caption_for` and `alt_text_for`).
- In markdown the model places a figure with `{{fig:standing_strip}}`, mirroring
  `{{herg_p}}`. A figure not placed is appended after the paragraph that cites its
  inputs; a placeholder with no visual is refused like an unclaimed placeholder.

### 6.2 Server side

1. **Draw.** One renderer, in the predictor (RDKit), behind `/v1`: structure with
   highlighted atoms or substructure, neighbour grid with legends. Plot-type visuals
   (V1, V3, V4) are plain SVG composed in the control plane from numbers it already
   holds, so no model of the predictor is involved and the unit tests need no RDKit.
2. **Sanitize and store.** (P1 draws at read time instead and stores nothing; see
   section 11.) Reuse `sanitize_svg`, content-hash keys, `Attachment`, and
   a `ReportFigure`-shaped row (add `answer_id`, `kind`, `input_refs`). The 512 KiB cap
   stays.
3. **Bind.** The stored figure records the observation ids and reading refs it was
   drawn from, as report figures already do for endpoint and assay.
4. **Serve.** `/sessions/{s}/answers/{a}/figures/{f}`, scoped to the answer that carries
   the figure, the hash re-checked on read, as the report route does.
5. **Message.** Either a `FIGURE_REF` part or the figure list on the answer payload;
   the latter keeps messages small and mirrors how claims travel.

### 6.3 Where it meets the existing gates

- **Hard validator:** spec shape, input resolution, placeholder integrity.
- **Reviewer:** the review bundle gains each visual's data table (the same numbers, as
  text). Nothing new for the reviewer to judge visually; it never sees a picture.
- **Release gate:** a visual is withheld when any claim it draws from is blocked, and
  re-derived when that claim is repaired. This is the dependency the claim-scoped repair
  in `agents_enhance.md` needs anyway, so the two should share one dependency graph.
- **Fallback answer:** the deterministic fallback may still attach V1-V3, since they do
  not need the model's prose.
- **Prompt budget:** the model never receives image bytes or a figure's data; it receives
  `kind` names and the refs it already has. Tool schemas are already ~81% of the
  investigator prompt, so a vision-capable round trip would be the wrong cost.

### 6.4 Renderer

Keep `img` blocked in markdown. Figures render through a dedicated `AnswerFigure`
component (the fetch-with-bearer-then-object-URL logic of `ReportFigure`, extracted
and shared), placed at the `{{fig:...}}` position, with caption below and alt text on
failure. P3 can draw the same spec client-side (hover shows the value and its
`observation_id`) because the spec, not pixels, is the contract.

### 6.5 Not recommended

- **Model-written SVG/HTML/Python for data visuals.** Numbers unconstrained; the
  allow-list sanitizer protects the page but cannot check a value. Benchmarks of
  generated-chart faithfulness exist (DEEPCHART, VegaChat; only snippets read) and
  none of them is a reason to trust this for toxicity numbers.
- **Image-generation models for molecules.** Structure drawn freehand cannot be tied to
  a SMILES. RDKit from SMILES is exact and already deployed.
- **Iframe apps (MCP Apps style).** Revisit only if external hosts need these tools.
- **A conceptual-diagram escape hatch** ("draw me how a cut-off works"). If wanted, add
  it last, as a closed grammar (boxes and arrows from a template, no numeric marks),
  labelled "illustration, not data".

## 7. Build order

| Phase | Content | Model involvement | Cost to test | Stop / go |
|---|---|---|---|---|
| P0 | Decide F3 (colour contract) and the V5 default (collapsed or not). Extract the shared figure component. | none | none | Owner decision |
| P1 | Server attaches V1, V2, V3 to any answer from a run that called the ladder, and V4 for a numeric endpoint claim. Placement fixed by rule, not by the model. Replay the saved Study 4 drafts. | none | tests only | Every mark traces to an observation or reading (property test); sanitizer round trip; renders in the fallback answer |
| P2 | `visuals` in the draft, `{{fig:...}}`, validator rules, reviewer data table, release dependency. | chooses kinds and inputs | small, only after owner approval of spend | Misplacement and unneeded-figure rates on a fixed question set; no rise in refusals or latency |
| P3 | Client-side interactive rendering from the spec; V5 behind its faithfulness banner; optional template diagrams. | none | none | Accessibility check (keyboard, alt text, colour-vision simulation) |

P1 is deliberately model-free, for two reasons. It tests whether showing independent
evidence changes how an answer is read **without** letting the model touch a figure,
and it adds no tokens. And it addresses F6 directly: the ladder's verdict is a server
fact, so P1 can show it on the 21 of 60 Study 4 answers that reached the researcher
without a narrative, including the 14 fallbacks that carry no verdict today. That part
needs no reader study to defend: it is the same information, delivered by a path that
does not break.

## 8. How to know it helps, and what this does not fix

- **Offline, now:** unsupported-mark rate must be 0 by construction; assert it with a
  property test over every stored figure (each mark has an `observation_id` or reading
  ref and its value equals the resolved one).
- **With readers, later (the lab's blind grading, per the baseline plan):** same
  question set, with and without P1 visuals and with V5 collapsed or open; measure
  acceptance of a wrong prediction, time to answer, and whether a reader can state
  *why* the verdict is undetermined. This is the only test of the bet in section 1,
  point 7. If acceptance of wrong predictions does not move, P1 is UX polish and
  should be described that way.
- **Does not fix:** a wrong predictor still ships; V1/V2 only help for molecules with
  measurements, and the ladder rung `mechanism` is not computed. A neighbour panel
  also invites over-reading similarity: show the similarity value and the
  `similarity_floor`, and keep `proposal` vocabulary (`active`/`inactive`/`unsettled`,
  never `defer`) on it. An applicability-domain picture against the training set needs
  data the predictor does not return today (the earlier plan lists it as missing).

## 9. Sources and verification status

| Claim | Source | Status |
|---|---|---|
| Repository facts in sections 2-3 | files named in each row, read 2026-12-28 | read in full or in the cited range; F4 built offline |
| Explainer measurement | `domain/explainer_validation.py` (copy of `predictor/evals/xai/results/*.json`, 2026-09-09) | read; the copy is guarded by a test. A later explainer loop found integrated gradients better than `grad_x_input` (n=1000), but the default was **not** switched, so this measurement describes what is served |
| Bansal et al. 2021 | arXiv 2006.14779, CHI 2021 | abstract-level summary via search, **paper not opened** |
| Buçinca et al. 2021 | arXiv 2102.09692, CSCW 2021 | abstract-level summary via search, **paper not opened** |
| Claude inline visuals | `claude.com/blog/claude-builds-visuals` | page read in full by a fetch agent; says nothing on data sourcing or API availability |
| MCP Apps | `modelcontextprotocol/ext-apps` spec `2026-01-26/apps.mdx` | first 39,888 of 59,155 characters read verbatim; the remainder only as a summary (the CSP and fallback sentences quoted above are verbatim) |
| Anthropic code execution and Files API | platform docs, search snippets | **snippets only** |
| OpenAI code interpreter annotations | developer guide plus forum reports | **snippets only**; the "annotations missing" reports are user reports |
| ChatGPT "Intelligent UI" | aggregator pages | **unverified**; no OpenAI source found |
| AG-UI | aggregator and library docs | **secondary only** |
| DEEPCHART, VegaChat | arXiv listings | **snippets only**, cited only to show the topic is studied |
| Riniker and Landrum 2013, similarity maps | J. Cheminformatics 5:43 | summary via search; named as prior art for atom-contribution maps, not relied on for any claim above |

Per the standing rule on this project, a reviewer's claims about venue, date or
counter-citation should be checked against the primary source before they are applied.

## 10. Decisions needed from the owner

1. **Colour contract (F3): closed.** Measured and kept (section 11); nothing to decide.
2. **V5 default:** collapsed behind its faithfulness banner while the measurement says
   not better than random (recommended), or shown as today.
3. **Scope of P1:** chat answers only, or also give reports the V1-V3 sections.
4. **One renderer:** retire client-side `smiles-drawer` for answer figures in favour of
   server-side RDKit (recommended), or keep both.
5. **Whether a reader study is in scope** for this release; without one, describe P1 as
   presentation, not as an error-reduction result.

## 11. What was built (2026-12-28) and what a live run found

**Built (P1, no model involved in choosing or drawing a figure).** For an answer whose
run called `assess_prediction_standing`, `GET /v1/sessions/{s}/answers/{a}/visuals`
returns up to three figures, drawn by the server from the stored observation the answer
cites (else the run's latest), in the session's language (vi or en):

| Figure | Draws |
|---|---|
| `ladder_status` | verdict, the four rungs with found / searched-and-empty / could-not-be-asked / not-run shown as different glyphs, mode, independent documents |
| `standing_strip` | the model's label and the declared cut-off on a log axis, measured values of this molecule (solid) and of other molecules (hollow), bounds as triangles; a crowd of values is summarised, not labelled |
| `neighbour_panel` | this molecule beside up to five measured neighbours, structures drawn by the predictor service (`/v1/depictions`), each with its ChEMBL id, similarity, values and side of the cut-off |

Code: `report/answer_visuals.py` (pure composer, no I/O), the route in
`api/routes/artifacts.py` (the release gate that `get_answer` applies was extracted to
one helper both routes use), `AnswerVisuals.tsx` shown by `AnswerBlock` after the
narrative. ChEMBL already sent each neighbour's structure and the provider dropped it;
it is now kept on the reading, for drawing only, and removed from what a model sees.

**Where it differs from sections 6-7.**
- **A projection, not stored bytes.** The figure is a pure function of an immutable
  observation, so it is drawn when read: no table, no migration, no `Attachment`, the
  same bytes every time (`content_sha256` and `renderer_version` are in the response). The
  cost is that there is no stored figure to export with an audit bundle; add it if one is
  wanted.
- **No `visuals` field in the draft yet** (that is P2), and no `{{fig:...}}` placeholder.
  The model chooses nothing; placement is fixed after the narrative.
- **Neighbour panel has no shared-substructure highlight**; it needs a matching step in
  the predictor service.
- **Not built:** V4 (score against cut-off), V5 (attribution figure and its collapsed
  default), V6. The colour contract of F3 is untouched because P1 draws no attribution.
  `ReportFigure` was not extracted: the figures arrive as JSON, so no authenticated image
  fetch is needed.
- **Choices made for the open decisions** (the recommendation in each case): chat answers
  only, reports unchanged; server-side RDKit for structures in answer figures; no reader
  study in this change.

**Live check.** An isolated stack (separate compose project and volumes, loopback only,
memory-capped, the public stack untouched and stopped) ran the real predictor, ChEMBL,
openFDA, PubChem and the configured model on three questions, about 0.031 USD in total. It
found what no stub did:

1. **A product bug.** `assess_prediction_standing` failed with `internal_error` on all
   three calls for sotalol: the openFDA passage's text id (`openfda:fda-label-<uuid>-
   boxed_warning-0`, 70 characters) did not fit `evidence_full_texts.full_text_id`
   (`VARCHAR(64)`). SQLite does not enforce lengths, so no test could see it. Fixed by
   shortening the id with a digest when it would not fit, and a test reads the limit from
   the schema. **Any deployment on Postgres has had this tool failing for drugs whose label
   has a long section name.** The wider gap, a suite that cannot see column lengths, is
   still open.
2. **Four layout defects** invisible on mock data: fourteen values within a decade printed
   their labels over each other; a Vietnamese band label ran past its band; the legend and
   a neighbour's caption ran off the figure. Fixed, with tests on the shapes of the live
   data and a check that no text extends past the figure.
3. **What the data says.** Sotalol: ChEMBL held four records for the molecule but none a
   comparable measurement, and no neighbour with comparable values, so the check is
   `undetermined`. Terfenadine: fifteen measured values, five from two neighbours, verdict
   `corroborated`, all three figures drawn.

**Verification.** Backend: 3,231 tests passed, one failed (`test_request_correlation`),
which also fails with the new test file excluded and passes alone, so it is an
order-dependent failure that predates this change; it was not bisected on a clean
checkout. Frontend: type check, lint, and all 276 tests pass. OpenAPI and
generated types are regenerated. The figures were also opened in the real chat UI.

**Follow-up fixes the same day** (the items the live run and the review left open):

| Item | What was done |
|---|---|
| Blind spot behind the Postgres bug | `tests/support/column_lengths.py` makes SQLite refuse a string longer than its `String(n)` column, as PostgreSQL does, for the whole suite. With it on, the full suite (3,262 passed, 6 skipped, none failed) shows no other overflow in what the tests exercise. |
| Order-dependent test failures | Cause found: `migrations/env.py` called `fileConfig(...)` with its default `disable_existing_loggers=True`, so the migration tests, which run in the shared test process, switched off `httpx` and the product's loggers for every test after them. Fixed (`disable_existing_loggers=False`), with a test that was red before. Both orders that failed now pass. |
| Repair prompt | The repair turn now gets its own prompt (`build_repair_prompt`): the invariants, the answer contract, the researcher's question, the analysis and evidence it can re-read, and none of the ten tools it cannot call. The correction count in the prompt is computed from the deployment's setting instead of the constant "one" (the default prompt is byte for byte unchanged). |
| Fallback answers | A fallback built after a run asked the independent-evidence check now carries that check's verdict, mode and (when undetermined) reason as claims, with their limitation, plus one paragraph. Only this run's own check is used. |
| Colour contract | Not changed: see F3 above. |

**Not done.** Nothing is deployed or committed. An answer withheld by the release gate has
no figures (the route refuses what `get_answer` refuses). Answers produced before this
change have no neighbour panel, because the structures were not kept. P2 and P3 are
unbuilt.


## 12. A survey of the deployed product (2026-12-28, evening)

Sections 1-11 were written from code and one isolated stack. This section is what a person
sees on the deployed site. Method: a throwaway Firebase account made with the same call the
site's "Tạo tài khoản" button makes (deleted afterwards), headless Chromium on
`https://tox-agent.web.app`, three real questions in a Vietnamese session (terfenadine, sotalol,
caffeine), screenshots at 1440 px, 1180 px, 390 px and in the dark theme, and the run's event
stream. The figures from section 11 were live and correct; most of what is wrong sits around them.

### 12.1 What was found

| # | Finding | Evidence | State |
|---|---|---|---|
| F1 | Model headings were dropped. `AnswerRenderer` allowed only `h3`/`h4`, and `unwrapDisallowed` turned the model's `#` and `##` into plain lines. A 4,358-character answer with five headings read as one block. | published `answer_markdown` has `# ` and four `## ` lines; the page showed none | fixed: headings render, demoted to h3-h6 |
| F2 | `prose-sm` on the answer container has no effect (no typography plugin): lists had no marks, tables no borders, paragraphs no spacing. | screenshots | fixed: element map in `AnswerRenderer` |
| F3 | Machine vocabulary and English inside Vietnamese prose: `measured_here`, `not_run`, `no_direct_measurement`, `may_say`, `must_not_say`, "Verdict: corroborated", and whole English sentences. | the sentences a claim may cite (`readings.*`) existed only in English and the reviewer accepts only a quote of them, so the model pasted them | fixed at the source: `domain/standing_words.py` holds labels and readings in `en` and `vi`; `Standing.to_dict(language)`; the tool tells the model to write labels, not keys. Claim chips keep the raw value in the claim (`validation/answer/classification.py` refuses a display alias) and now show words from a read-time `display_value` on the claim (`GET .../answers/{id}`), computed from the field the claim cites and never stored; the raw value is the chip's tooltip and is in Run Details |
| F4 | A CJK token inside a Vietnamese sentence ("không được hiệu校准 thành rủi ro thực"). | published answer | open: needs a script-mix check in the answer validator; it adds repair turns, so it is a decision |
| F5 | The answer came first and the check three screens below it. | 1180 px screenshot | fixed: `AnswerSummaryCard` above the narrative, from the stored observation; "Xem N hình" opens and scrolls to the figures |
| F6 | Figures are 640 units wide with 11-13 unit text; on a 390 px phone they are shown 254 px wide, so text is under 5 px. | measured `img` width 254 of natural 640 | stop-gap: figures keep a readable width and scroll sideways. Proper fix in 12.3 |
| F7 | In the dark theme the figures are white cards on a dark page. Legible, not themed. | screenshot | open; follows from F6's fix |
| F8 | The result panel printed the threshold as `0.4133453071117401`. | screenshot | fixed: three decimals, full value in the tooltip |
| F9 | Latency 143 s (caffeine), 200 s (terfenadine), 224 s (sotalol), with 16-20 model calls and 15-17 tool calls per run. | event stream | open; breakdown below |
| F10 | The live trace shows tool names, raw JSON arguments and the model's English reasoning in a Vietnamese UI. | screenshots at 10 s and 50 s | open |
| F11 | (Decision taken by the owner: drop the narrative's table.) The same facts appear four times: the narrative's own ladder table, the ladder figure, the "decision dossier", and the limitations block. About 2,850 words on the page. The dossier and "next steps" are entirely English because the model writes them as plan fields. | screenshots | partly fixed: the tool result now tells the model the page shows the check above and below the answer and not to restate the rung-by-rung states in a table or list (guidance in the tool result, not the system prompt, so the capability matrix and earlier benchmark arms are unchanged). The English dossier is still open |
| F12 | A browser on the machine that hosts the stack (same tailnet) is blocked by Chrome's Local Network Access ("Permission was denied for this request to access the `local` address space"): the Funnel name resolves to a `100.x` address there. Visitors outside the tailnet resolve a public address and are not affected. | console message | not a bug; matters when the owner tests from the laptop |

Latency detail. Tool time was 53 s of 200 (terfenadine), 99 s of 224 (sotalol), 30 s of 144
(caffeine). `assess_prediction_standing` took 9.7 s, 88.3 s and 24.0 s: it waits on ChEMBL and
openFDA. `search_toxicology_evidence` took 33 s once. The rest is model time at a context of
roughly 20k tokens. The terfenadine first draft was rejected (`evidence_span_not_read`, 22 claims)
and repaired, which is one more model round.

### 12.2 What the protocols in use elsewhere say

- **MCP Apps** (official MCP extension, 2026-01-26): a tool returns a `ui://` HTML resource that
  the host renders in a sandboxed iframe and talks to over `postMessage`. It suits a third
  party's tool that brings its own interface. We have no third-party tools and our figures are
  small, deterministic and already sanitized, so an iframe per figure would add a sandbox and a
  CSP to maintain for no gain.
- **A2UI** (Google): the agent sends a declarative description and the client draws it with its
  own components from a catalog it trusts. Messages are data, not code. This is the shape of
  what we already believe: the model proposes, the server decides, the client draws.
- **AG-UI**: typed events over SSE (text, tool calls, `STATE_SNAPSHOT`/`STATE_DELTA`, interrupts).
  Pydantic AI, our runtime, ships an adapter. Relevant to F10 (a plain-language progress state)
  rather than to figures.
- **ChatGPT Apps SDK** display modes (inline, fullscreen, picture-in-picture): its guidance is to
  use cards and richer views only where visual interaction improves the task, and to keep the
  inline view short. Our F5 and F11 are the same lesson.

### 12.3 What to build next, in order

1. **Typed figure specs, drawn by the client (P2').** Return, beside the SVG, the data a figure is
   drawn from (points with their unit, source id and side; the band; the cut-off) and let the
   client draw it with its own components. That fixes F6 and F7 together (text sizes follow the
   page, the theme follows the page), lets a point open its ChEMBL record, and puts the
   Vietnamese/English text in one place. Keep the server SVG for reports and as the fallback.
   The model still draws nothing.
2. **One statement per fact.** Decide which of the narrative table, the ladder figure, the
   dossier and the limitations block carries each fact (F11). The summary card now carries the
   verdict; the narrative table is the first thing to drop.
3. **A lookup cache by InChIKey** for the ChEMBL/openFDA calls (F9). A drug a user asks about
   once is asked about again; the answer to "what does ChEMBL hold for this structure" changes
   slowly. Measure first: 9-88 s is the range seen.
4. **Plain-language progress** (F10): phases in words with the tool trace behind a disclosure.
5. **A script-mix check** (F4), if the owner accepts the extra repair turns.

### 12.4 Decisions for the owner

Taken on 2026-12-28:

- Chips show words, not raw values: done as a read-time `display_value` (above).
- The narrative's rung-by-rung table goes: done as guidance in the tool result.
- The assistant's message is plain text on the page: no card, border or avatar, as wide as the
  column (it was a bordered card behind a 32 px avatar capped at 88% of a 760 px column, about
  590 px for text; it is now 760). Banners, the limits block, the dossier and the figures panel
  have a soft fill and no outline; tables have a rule under the header and hairlines between rows.
  This follows ChatGPT's reading view, where an answer is text on the page and only the user's
  message is a bubble.

Still open: whether the script-mix check (F4) should trigger a repair turn or only be logged.

### 12.5 Sources

- MCP Apps: https://blog.modelcontextprotocol.io/posts/2026-01-26-mcp-apps/ and
  https://modelcontextprotocol.io/seps/1865-mcp-apps-interactive-user-interfaces-for-mcp
- A2UI: https://developers.googleblog.com/en/a2ui-1-0-generative-ui and https://github.com/google/A2UI
- AG-UI: https://github.com/ag-ui-protocol/ag-ui and https://ai.pydantic.dev/ag-ui
- Apps SDK UI guidelines: https://developers.openai.com/apps-sdk/concepts/ui-guidelines

Verification status of 12.2: read from search-result summaries, not from the specifications
themselves. A2UI's version is stated differently by Google's announcement (1.0) and the project
README (0.9.1); check the repository before building against it.

## 13. Skills in the harness: are they still needed (2026-12-28)

The decision-support profile gives the model an index of six skills (names and descriptions,
2,803 characters, about 700 tokens) on every model call, about 17 calls per run. A skill's body
is read only if the model calls `read_scientific_skill`.

Measured on the 486 runs held in 25 benchmark databases (`.data/benchmarks/ladder-2026-12-2*`) and
the 21 runs in the production database:

| skill | reads, 486 benchmark runs | what it does that the code does not |
|---|---|---|
| critique-case | 64 | how to attack a case before answering; 86% of all reads |
| assess-conflicting-evidence | 7 | scope questions for two sources that disagree (compound, endpoint, system, exposure, measure) |
| estimate-exposure-margin | 3 | what to ask the researcher before a margin can be stated; `compute_exposure_margin` itself was called 0 times |
| interpret-model-attribution | 0 | a guard: an attribution is not a mechanism, read `faithfulness_vs_random_control` first |
| read-activity-screening | 0 | how to read a screening subject (REVIEW, stage status); the screening tools were called 0 times because no benchmark run had a screening subject |
| update-case-across-turns | 0 | what a later turn may and may not change in the case |

Overall: a skill was opened in 14.0% of runs (68 of 486); in the production database 3 of 21 runs.
`read_skill_reference` was never called.

What this says:

1. **The mechanism is optional and mostly unused, so anything that must be followed cannot live
   only in a skill.** The model never opened `interpret-model-attribution` in 486 runs, including
   the ones that asked why the model scored a molecule as it did. The explainer's measured status
   (not better than random atom deletion) is carried instead by the tool results
   (`explainer_standing` in `assess_prediction_standing`, `explainer_validation` in the explanation
   tools' view), which is where the model reads it.
2. **Keep** `critique-case` (the only one in regular use), `assess-conflicting-evidence` (still
   the only guidance for two literature sources that disagree; the ladder covers only a
   prediction against measurements of the same molecule) and `estimate-exposure-margin` (cheap
   to keep, rarely used).
3. **Decide** about the three never opened. `read-activity-screening` matters only when the
   subject is a screening: list it in the index only for that subject kind, as the cost of an
   index line on a toxicity run is pure overhead. `update-case-across-turns` applies to a second
   turn with researcher context and could be listed only then, or folded into the description of
   `update_scientific_case`. `interpret-model-attribution` is a safety guard that nobody reads:
   its two rules belong in the attribution tool result, after which the skill can go.
4. The index is a small cost (about 3% of a call's input). The reason to act is not the tokens; it
   is that an instruction placed behind an optional read is not an instruction.

Not changed in this pass. Removing or conditioning a skill changes the pinned catalog hash and the
arms of earlier benchmarks, so it needs the owner's decision and a re-run of the comparison.

## 14. The agent draws more than three figures: what was built from section 12.3 (2026-12-29)

The owner's example (a ChatGPT answer to the same sotalol question) did three things ours did not,
and the gap in our own run was retrieval first and drawing second. All three are built; none changes
what the system concludes.

**1. Typed figure data, drawn by the client (with a cut-off the reader can move).**
`AnswerVisual.data` carries the typed data behind the values figure (`strip_data` in
`report/answer_visuals.py`, `type: log_strip`). The client draws it (`LogStripChart`) at the page's
width, in the theme's colours (so it is right in the dark theme and legible on a phone, the two defects
of the picture), with a point that opens its record, and a slider that moves the cut-off and recounts
which side each value falls on. It places and counts; the verdict stays the server's at the declared
cut-off, and the slider says so. The SVG is kept: reports embed it, and a client that cannot read the
data falls back to it. The hash and id of a figure cover its data.

**2. Where a molecule sits among known drugs.** A lane of nine drugs (dofetilide 15.5 nM … chlorpromazine
3.6 µM) from `report/reference/herg_ic50_v1.json`, built by `scripts/build_reference_compounds.py` from
ChEMBL (ChEMBL_37) through the same provider and the same comparability rule the ladder applies to the
analysed molecule, one value per document, the range shown because assays disagree by orders of
magnitude. The identity of each drug is checked against the name ChEMBL returns for its InChIKey (it
caught a wrong stereo SMILES for quinidine). The file is committed: data about the world, reviewed in a
diff, never fetched while a reader waits. Sotalol is not in it, and cannot be: its four ChEMBL rows are
an AC50, a Potency and two entries with no number. The same data gives the lane "this molecule, other
readouts": for sotalol, Potency 7.94 µM and AC50 > 30 µM are drawn as not comparable, and the two rows
with no number are listed rather than invented.

**3. Finding the numbers in the literature.** The model's own query ("sotalol hERG potassium channel
blockade IC50 patch clamp") read ten Europe PMC papers and none could be cited: none named the compound in
its title or abstract, so the relevance policy rejected each as `compound_mismatch`. The papers that report
the values do name the drug. The search tool now also runs a query the server builds
(`research/query_plan.py`): the compound in `TITLE_ABS`, the endpoint's vocabulary, and IC50 or patch
clamp. Tested on sotalol with the product's own assessor: 0 of 10 citable for the model's query, 10 of 10
for the plan, including the 2019 comparison of dofetilide, cisapride and sotalol and the 2021 d-/l-sotalol
study that the ChatGPT answer cited. The names come from the server (the compound resolver, ChEMBL, or the
evidence ladder's own resolution of the structure), never from the model; the model's query still runs
first; Europe PMC only (frozen corpora and replays must answer what they were recorded to answer); a plan
that fails does not fail the search; the promotion budget still bounds what becomes citable.

What was not done, and why: the model still does not draw. It may not type a number into a figure, and
a figure of unverified numbers is the thing this product exists not to produce. The values reach a figure
only as stored findings or as values it transcribed from a passage it read and the server checked. A
separate, clearly labelled "drawn by the agent, not verified" tier remains possible if the owner wants it.
