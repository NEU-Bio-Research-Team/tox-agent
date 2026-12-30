# Search pipeline

Written for engineers who extend search, and for the science team who judge what it may find.
Measured on 2026-12-30; the numbers below are from `backend/control/evals/search/results/`.

## The shape

```text
question
  -> planner (server): builds queries from names the server holds, never from names the model supplied
  -> outbound gate: a lane that leaves the machine refuses a query that names the compound or its structure
  -> lanes, each a ResearchProvider (search -> SearchHit):
       local    search_knowledge        BM25 over the reviewed packs; nothing leaves the machine
       records  PubChem / ChEMBL / openFDA   exact keys
       papers   Europe PMC              the model's query, plus a ranked query (below)
       web      SearXNG -> Tavily       named domains only; the first lane that can be asked answers
  -> merge and de-duplicate (DOI / PMID / PMCID / URL): one source counts once
  -> host policy -> relevance gate (deterministic) -> promotion budget
  -> stored as evidence with the reason it was kept or rejected
```

A request goes to exactly one of two places. If its `source_types` are web types it goes to the web lane;
otherwise to the literature index. The two extra queries (the one built from names the server holds for the
compound, and the ranked one) are Europe PMC syntax and run **only on the literature index**. Before
2026-12-30 the first of them could follow a web-routed request onto the web lane, carrying the compound's
names past a refusal that only reads the model's own query; `tests/integration/test_principle_search.py`
now pins it.

Three rules the code keeps:

* **A lane is a plug, not the architecture.** `research/interfaces.py` is the whole contract. A new lane
  changes nothing in policy or relevance.
* **Admission does not depend on the engine.** A hit from SearXNG and one from Tavily meet the same host
  allowlist and relevance gate. A web page is a candidate: title, address, the engine's excerpt,
  `page_read: false`.
* **"Could not ask" is not "found nothing".** An outage, a rate limit, an open circuit and engines that
  did not answer all raise; an empty answer from lanes that were asked is returned as empty.

## What was added (2026-12-30)

| Piece | Where |
|---|---|
| Ranked query for method / principle questions | `research/query_plan.py::principle_query`, used by `search_toxicology_evidence` |
| SearXNG web lane (off unless `TOXAGENT_SEARXNG_URL` is set) | `research/providers/searxng.py` |
| Lane chain: first lane that can be asked answers | `research/providers/web_chain.py` |
| Shared web helpers, and a PMID/PMCID taken from a paper's own page address so a web hit and a literature hit are one source | `research/providers/web_common.py` |
| Known-item evaluation (30 queries, no model) | `backend/control/evals/search/` |

### The ranked query

Europe PMC's default order is the newest paper that contains every word. For a question that names a
method or an assay principle ("firefly luciferase inhibitors that cause false positives in reporter
assays") the first page is recent and beside the point. When the agent writes plain words, the tool also
asks for the four most specific words (codes such as hERG, QSAR and Tox21 first, then the longest) in the
title or abstract, most cited first, and puts what that finds ahead of the model's own results. A query
the agent wrote in Europe PMC's syntax, or with its own `sort_`, is asked once as written; a ranked query
that fails or finds nothing leaves the model's own search untouched.

For an unbound literature turn, when a long plain query yields no abstracts,
`topic_query` replaces the ranked query with the leading concept plus at least
one qualifier. It does not add a request. The tool counts new records per run
and stops repeated searches without progress. Read an abstract, measurement or
an actual passage before citing findings. `contains` filters a cached full text
locally before paging; it is not a network search or an absence test. A citation
to a passage must identify a locator shown to this run, not merely a locator
that exists somewhere in the cached document.

### The SearXNG lane

SearXNG is a free metasearch engine the deployment runs itself. What matters about it:

* **The query still leaves the machine.** Google, DuckDuckGo and the others see it. The refusal of a
  query that names the compound applies to this lane exactly as to Tavily.
* **JSON output is off by default** and the instance answers 403 until `search.formats` in `settings.yml`
  lists `json`. The lane reports that as such.
* **It has no domain filter.** Results are filtered here to the named hosts; the lane can also add
  `site:` terms to the query.
* **Engines that did not answer, with no results, are an outage**, so a chain falls through to the next
  lane instead of reporting "nothing found".

Run one for a test (it used about 100 MiB idle):

```bash
docker run -d --name searx --memory 512m --memory-swap 512m -p 127.0.0.1:8888:8080 \
  -v "$PWD/settings.yml:/etc/searxng/settings.yml:ro" searxng/searxng:latest
# settings.yml: use_default_settings: true; server: {secret_key: <random>, limiter: false};
#               search: {formats: [html, json]}
export TOXAGENT_SEARXNG_URL=http://127.0.0.1:8888      # with TOXAGENT_WEB_SEARCH_API_KEY, Tavily is the fallback
```

SearXNG is AGPL-3.0; the product only calls it over HTTP.

## What was measured

Thirty known-item queries (`evals/search/gold.jsonl`): 20 papers that are sources in the knowledge packs,
4 PubChem assay records, 6 agency pages matched softly (host plus a word of the title). The queries are in
plain words and were written by the same person who knew the answers, so they are easier than a stranger's.
No model is called.

**Papers, Europe PMC lane** (20 queries):

| | found@1 | found@5 | found@10 | MRR |
|---|---|---|---|---|
| the query as the agent wrote it | 0 | 0 | 1 | 0.005 |
| with the ranked query (what the tool now does) | 11 | 14 | 14 | 0.617 |

The four-word rule was tuned on queries 1-10 and then scored on 11-20, which it had not seen: 9/10 and
5/10 at top five. So about half is a fair out-of-sample figure; the 14/20 total includes the half it was
tuned on. A paper found at rank 1 still passes the relevance gate afterwards, as before.

**SearXNG lane**, plain query, run while the upstream engines still answered:

| query type | answered | found@1 | found@5 |
|---|---|---|---|
| papers (20) | 18 | 12 | 13 |
| PubChem assay records (4) | 4 | 0 | 1 |
| agency pages, soft match (6) | 6 | 6 | 6 |

Agency pages came back at rank 1 (OECD Test No. 458, FDA guidance, the CompTox dashboard, tox21.gov, EPA
endocrine disruption); those are the pages the plan's web lane is for and the literature lane cannot reach.
PubChem assay records are mostly not found by a general engine: use the record provider for those.

**What the SearXNG run also showed, and why it cannot be the only web lane:** after about 100 requests
in roughly 20 minutes from one home IP (each fans out to the engines behind it), DuckDuckGo answered with a
CAPTCHA and Google CSE with "too many requests", and SearXNG reported them as suspended. After a
seven-minute rest DuckDuckGo answered again, and even at one query per 8 seconds it refused after two answers. All of the later SearXNG queries were therefore
outages, and the question whether scoping with `site:` helps could not be settled: the single probe made
before the block returned 10 of 10 results on named hosts against 1 of 10 for the plain query, and that is
one query, not a measurement. The lane reported the block as "no engine behind SearXNG answered", not as an
empty result, which is the behaviour the chain needs.

## What this means for the design

* Keep SearXNG as the first, free web lane for light use, with Tavily as the fallback when it has a key.
  Do not rely on it alone for a public deployment: a burst of users is the burst that gets it blocked.
* The agency domains are a *closed set* (eleven named hosts). Their pages are collected once, with rights checked, into pack K5 and served by `search_knowledge` from a local index: 15 pages, 229 passages, no query leaves the machine. See [knowledge-packs.md](knowledge-packs.md#how-k5-was-collected) for what the crawl did and what the sites refused.
* Not measured, and not claimed: Tavily (no key was available), `site:` scoping, how many results survive
  the relevance gate once a compound is bound, and any result on a compound the packs do not know.
* Not added, on purpose: a crawler or browser (page text from the open web brings injection, SSRF and
  rights questions, and 0.5-2 GB of RAM each), a cloud semantic-search vendor, Redis, and a learned
  reranker (it would change what is citable; measure the ordering problem first).

## Run the evaluation

```bash
cd backend/control
.venv-test/bin/python -m evals.search.run --lanes literature                       # no service needed
.venv-test/bin/python -m evals.search.run --lanes searxng-plain --searxng-url http://127.0.0.1:8888 --pause 8
```

Ask a SearXNG instance slowly and one variant at a time: upstream engines block fast askers.
