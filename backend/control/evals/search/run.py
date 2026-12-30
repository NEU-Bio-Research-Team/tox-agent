"""Known-item search evaluation (search-pipeline step 1).

    python -m evals.search.run [--lanes literature,searxng] [--searxng-url URL] [--out FILE]

Each query in ``gold.jsonl`` is a natural-language question whose answer is a document we already hold
(a source in the knowledge packs, or a PubChem assay record). A lane is asked the question exactly as
the agent would ask it; the evaluation records whether the document comes back, and where.

It measures *retrieval*, not what becomes citable: the relevance gate, the host policy and the
compound-name refusal are the product's and are not run here. Lanes:

* ``literature`` -- the Europe PMC lane (papers only), asked twice: ``before`` is the query as the agent
  wrote it, ``product`` adds the ranked query the search tool now asks (``research/query_plan.py``).
* ``searxng`` -- the SearXNG lane, once with the query scoped by ``site:`` terms (``searxng-site``) and
  once plain (``searxng-plain``), so the scoping can be judged by its result. Upstream engines suspend a
  metasearch instance that asks too fast (SearXNG keeps an engine off for up to an hour), so run the two
  variants one at a time, slowly, against a freshly started instance.

A lane is only asked the queries marked for it; a lane that could not be asked is counted as an outage
and is never read as "found nothing". No model is called. The Tavily lane is not run: it needs a key.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from toxagent.domain.errors import EvidenceUnavailable, ProviderRateLimited
from toxagent.knowledge import load_packaged
from toxagent.platform.config import ResearchSettings
from toxagent.research.providers.europepmc import EuropePmcProvider
from toxagent.research.providers.searxng import SearxngProvider
from toxagent.research.query_plan import principle_query, ranked_first

HERE = Path(__file__).parent
_AID = re.compile(r"/bioassay/(\d+)|/aid/(\d+)", re.IGNORECASE)


def load_gold() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (HERE / "gold.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def pmcids_by_pmid() -> dict[str, str]:
    """Where the packs know a paper's PMCID, a PMC page of it counts as the paper."""
    found: dict[str, str] = {}
    for pack in load_packaged():
        for source in pack.sources:
            if source.pmid and source.pmcid:
                found[source.pmid] = source.pmcid.upper()
    return found


def identities(hit) -> dict[str, str | None]:
    url = hit.canonical_url or ""
    aid = _AID.search(url)
    return {"pmid": hit.identifier.pmid, "pmcid": (hit.identifier.pmcid or "").upper() or None,
            "aid": (aid.group(1) or aid.group(2)) if aid else None,
            "host": (urlparse(url).hostname or "").lower(), "title": (hit.title or "").lower()}


def matches(hit, targets: dict[str, list[str]], pmcids: dict[str, str]) -> bool:
    who = identities(hit)
    if "host_any" in targets:
        host_ok = any(who["host"] == h or who["host"].endswith("." + h) for h in targets["host_any"])
        return host_ok and any(word in who["title"] for word in targets.get("title_any", ()))
    wanted_pmc = {pmcids[p] for p in targets.get("pmid", []) if p in pmcids}
    return bool((who["pmid"] and who["pmid"] in targets.get("pmid", []))
                or (who["pmcid"] and who["pmcid"] in wanted_pmc)
                or (who["aid"] and who["aid"] in targets.get("aid", [])))


def first_rank(hits, targets, pmcids) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if matches(hit, targets, pmcids):
            return rank
    return None


async def ask(lane, name: str, item: dict[str, Any], pmcids: dict[str, str], limit: int) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {"id": item["id"], "lane": name, "soft": bool(item.get("soft"))}
    try:
        if isinstance(lane, SearxngProvider):
            body = await lane.fetch(item["query"])
            record["raw_results"] = len(body.get("results") or [])
            record["silent_engines"] = sorted({f"{e[0]}: {e[1]}" if len(e) > 1 else str(e[0])
                                               for e in body.get("unresponsive_engines") or [] if e})
            hits = lane.hits_from(body, source_types=None, date_from=None, limit=limit)
            if not hits and not record["raw_results"] and record["silent_engines"]:
                raise EvidenceUnavailable("no engine behind SearXNG answered")
        else:
            hits = await lane.search(query=item["query"], source_types=None, date_from=None, limit=limit)
            planned = principle_query(item["query"]) if name.endswith(":product") else None
            if planned:        # the product's own path: the ranked query first, then the model's results
                ranked = await lane.search(query=planned, source_types=None, date_from=None, limit=limit)
                if ranked:
                    hits = ranked_first(ranked, hits, limit)
    except (EvidenceUnavailable, ProviderRateLimited) as exc:
        record.update(outcome="outage", error=str(exc)[:160], seconds=round(time.perf_counter() - started, 2))
        return record
    rank = first_rank(hits, item["targets"], pmcids)
    record.update(outcome="found" if rank else ("empty" if not hits else "missed"), rank=rank,
                  returned=len(hits), seconds=round(time.perf_counter() - started, 2),
                  top=[{"title": h.title[:90], "url": h.canonical_url or h.identifier.pmid} for h in hits[:3]])
    return record


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    asked = [r for r in records if r["outcome"] != "outage"]
    found = [r["rank"] for r in asked if r.get("rank")]
    seconds = sorted(r["seconds"] for r in records)

    def at(k: int) -> int:
        return sum(1 for rank in found if rank <= k)

    n = len(records)
    out = {
        "queries": n, "outages": n - len(asked), "answered": len(asked),
        "found@1": at(1), "found@5": at(5), "found@10": at(10),
        "recall@5_of_all": round(at(5) / n, 3) if n else None,
        "recall@5_of_answered": round(at(5) / len(asked), 3) if asked else None,
        "mrr_of_all": round(sum(1 / r for r in found) / n, 3) if n else None,
        "empty": sum(1 for r in asked if r["outcome"] == "empty"),
        "seconds_p50": statistics.median(seconds) if seconds else None,
        "seconds_p95": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))] if seconds else None,
    }
    raw = [r["raw_results"] for r in records if "raw_results" in r]
    if raw:
        out["raw_results_mean"] = round(statistics.mean(raw), 1)
    returned = [r["returned"] for r in records if "returned" in r]
    if returned:
        out["returned_on_named_hosts_mean"] = round(statistics.mean(returned), 1)
    silent = sorted({e for r in records for e in r.get("silent_engines", [])})
    if silent:
        out["engines_seen_silent"] = silent
    reasons = sorted({r["error"] for r in records if r.get("error")})
    if reasons:
        out["outage_reasons"] = reasons[:3]
    return out


async def run(args: argparse.Namespace) -> dict[str, Any]:
    gold = load_gold()
    pmcids = pmcids_by_pmid()
    wanted = set(args.lanes.split(","))
    settings = replace(ResearchSettings(), searxng_url=args.searxng_url or "")
    lanes: list[tuple[str, str, Any]] = []        # (report name, gold lane key, provider)
    if "literature" in wanted:
        lanes.append(("literature:europepmc:before", "literature", EuropePmcProvider(settings)))
        lanes.append(("literature:europepmc:product", "literature", EuropePmcProvider(settings)))
    if wanted & {"searxng", "searxng-site", "searxng-plain"}:
        if not args.searxng_url:
            raise SystemExit("--searxng-url is required for the searxng lanes")
        if wanted & {"searxng", "searxng-site"}:
            lanes.append(("web:searxng:site-scoped", "web", SearxngProvider(settings, site_scope="or")))
        if wanted & {"searxng", "searxng-plain"}:
            lanes.append(("web:searxng:plain", "web", SearxngProvider(settings, site_scope="none")))
    report: dict[str, Any] = {"date": date.today().isoformat(), "limit": args.limit,
                              "gold_queries": len(gold), "lanes": {}}
    try:
        for name, key, lane in lanes:
            records = []
            for item in gold:
                if key not in item["lanes"]:
                    continue
                records.append(await ask(lane, name, item, pmcids, args.limit))
                await asyncio.sleep(args.pause)
            hard = [r for r in records if not r["soft"]]
            soft = [r for r in records if r["soft"]]
            report["lanes"][name] = {"known_items": summarise(hard), "agency_pages_soft_match": summarise(soft) if soft else None,
                                     "records": records}
            print(name, json.dumps(report["lanes"][name]["known_items"]))
            if soft:
                print("   soft", json.dumps(report["lanes"][name]["agency_pages_soft_match"]))
    finally:
        for _, _, lane in lanes:
            await lane.aclose()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lanes", default="literature")
    parser.add_argument("--searxng-url", default="")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between queries (be polite)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = asyncio.run(run(args))
    out = args.out or HERE / "results" / f"search-eval-{report['date']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
