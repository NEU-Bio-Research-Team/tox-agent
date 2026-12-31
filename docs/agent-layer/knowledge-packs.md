# Knowledge packs

Written for the science team (who curate and approve them) and for engineers who extend retrieval.

A pack is a reviewed, versioned set of sources and passages the agent may retrieve to *explain* a
result: what an assay can and cannot distinguish, a method's limits, what a model was validated on.
It is not where a compound's measurements come from and it never holds an agent's earlier answer.

## Layout

```text
backend/control/src/toxagent/knowledge/packs/<ID>/
  manifest.json    pack id, version, owner, approval, content_sha256, origin
  sources.jsonl    one source per line, with its rights per action
  passages.jsonl   one passage per line: text, locator, kind, topics, allowed/forbidden uses
  assets.jsonl     figures and tables with rights (K4)
  assets/          files the product may show
```

`content_sha256` covers the three data files and every file under `assets/`. A pack edited after its
manifest was written does not load.

## What a passage is, and may be used for

| kind | about a subject? | may support |
|---|---|---|
| `direct_measurement` | yes, by exact identity | a statement about that subject's measured value (the verdict still comes only from the endpoint's rule) |
| `same_subject_context` | yes | context about the subject |
| `analogue` | no | a discussion of alternatives, read-across context |
| `general_principle` | no | what an assay or method can show, alternatives, definitions |
| `model_documentation` | no | what a model or explainer is, was validated on |
| `unresolved` | - | nothing |

Every kind but `direct_measurement` is forbidden from supporting "measured on the subject",
"override the prediction" and "set the verdict", whatever a pack says. A pack may narrow what a
passage supports, never widen it.

## Rights

Each source carries `read`, `store_copy`, `quote`, `show_figure`, `reexport`
(`allowed | link_only | non_commercial | denied | unchecked`). A source whose licence the product does
not hold keeps at most a 400-character quotation and a link. A figure is embedded only when the
rights allow it **and** the product holds the file; export is stricter than viewing inside the project.

## Packs shipped

| ID | Content | Origin | Approval |
|---|---|---|---|
| K0 | served models and explainers, from the live catalogue and the explainer's recorded measurements | computed | derived from reviewed code |
| K1 | four synthetic hERG profiles, for tests | **fixture** | proposed |
| K1R | real hERG IC50 records of 31 compounds from ChEMBL (CC BY-SA 3.0): 135 per-paper records and 31 per-compound tallies, 96 sources | collected from ChEMBL | proposed |
| K2 | 28 principle sources (Europe PMC, arXiv) on hERG safety, assay variability, applicability domain, evaluation, assay interference, read-across, calibration and attribution | collected | proposed |
| K3 | the PubChem records of two Tox21 AR agonist and two antagonist assays, and 12 misreading examples **drafted by the builder**, each quoting its record verbatim | collected, drafted | proposed |
| K4 | 17 real figure/table records (4 open papers, one of them CC BY-NC), 3 public-domain drawings held as files, 5 synthetic refusal cases | collected | proposed |
| K5 | 15 agency pages and guidance documents collected once from the hosts on the web lane's allowlist (FDA, EMA, EPA, Tox21): the E14/S7B questions and answers, ICH E14 and S7B, EPA's androgen-pathway white paper and ToxCast owner's manual; 229 passages | collected by `scripts/build_k5_pages.py` | proposed |

**K5 is not the plan's "queue of new sources".** The plan's K5 is an intake queue (a team member proposes a
DOI, a link or a PDF; a reviewer approves it weekly). What exists here is the first thing such a queue would
feed: pages of the agencies the web lane may reach, collected once and served locally, so a question about a
guideline neither leaves the machine nor depends on a search engine that may block us. The queue itself
(propose a source, preview it, wait for approval) is not built; `scripts/k5_seeds.jsonl` is its list today.

K1 and K1R are kept apart on purpose: a pack never mixes invented and real records. "Proposed" is what
a collected-but-unreviewed pack is; for the technical proof of the system it is enough, and an answer
that cites a passage of a pack that is not `approved` says so on the source line.

What the collected packs do **not** show: that a record is the best one for a compound (K1R lists what
ChEMBL holds, papers differ by orders of magnitude and the tally says so without choosing); that a
drafted K3 example is the science team's reading (each is a first draft from the record's own words);
or that the sources are the right ones for the work (they were chosen to fill the gaps of the 17 P0
cases, not by a domain curator).

## How K5 was collected

`backend/control/scripts/build_k5_pages.py` reads `k5_seeds.jsonl` (one page per line, with why it is there)
and behaves as a guest: it names itself (`toxagent-knowledge-seed`), never poses as a browser, reads each
host's `robots.txt`, waits at least its `Crawl-delay` (FDA 30 s, EFSA 10 s; 10 s for EMA, which answered 429
to a faster pace), fetches only the listed pages and only on allowlisted hosts (also after redirects), and
never retries a refusal. Rights are not assumed: each agency's terms page is fetched on the day and the
sentence relied on must appear on it word for word (the build stops otherwise). A document that carries its
own copyright notice (looked for in the PDF's raw text, since running feet are removed from the passages) is
cut to one short quotation and a link whatever the site's terms say, unless a person reads the notice and
sets `notice_ok` in the seed. Every page, collected or not, has a row in `K5/crawl_log.jsonl`.

Not collected on 2026-12-30, and why (the log has the status): **OECD** (Test Guideline 458, HTTP 403: the site
does not serve this client), **NTP** (HTTP 403), **EFSA** (HTTP 429 on every request, including after a rest;
it was asked too fast once, which was this crawl's fault, and the host still refuses this address). They stay
in the seed list: run the script again later. Tox21's own pages carry no terms, so each keeps one 400-character
quotation; the EMA S7B PDF carries "(c) EMEA 2006" and is kept short as well. A page that only scripts build
(the CompTox dashboard's data views) yields nothing readable and is not pretended to be collected.

## Approving, extending, rebuilding

* Approve: edit `approval` in the manifest (`status: approved`, `approver`, `on`), regenerate
  `content_sha256`. The loader refuses an approved pack that names no approver.
* Add sources: extend the tables at the top of `backend/control/scripts/build_knowledge_seed.py`
  (it fetches the public record, keeps only what the licence allows, and rewrites the manifest), or
  write the JSONL by hand and run the loader's validation (`tests/unit/test_knowledge_packs.py`,
  `tests/unit/test_knowledge_corpus.py`). Run it with an interpreter that has RDKit and, for a
  reproducible rebuild, with `--offline-cache DIR`. Compounds for K1R are pinned by ChEMBL id in
  `CHEMBL_HERG`; a K3 example's quotation is checked against its PubChem record at build time.
* Identity: K1R matches a run's compound only by the exact canonical SMILES the predictor produces
  (`smiles:<canonical>`), so a structure that differs by one group finds nothing -- by design.
* Retrieval is BM25 over the passages in scope, by purpose: `about_subject` (exact identity only) or
  `principle` (need not name the compound). No network, no embedding.
