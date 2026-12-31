#!/usr/bin/env python3
"""Stage 1 of the Springer harvest: find foundation papers, then keep the original PDFs on disk.

    python3 -I backend/control/scripts/harvest_springer.py discover --root ~/knowledge-raw/springer-2026-12
    python3 -I backend/control/scripts/harvest_springer.py download --root ~/knowledge-raw/springer-2026-12
    python3 -I backend/control/scripts/harvest_springer.py epmc --root ~/knowledge-raw/springer-2026-12 --delay 1

Only the standard library is used. Nothing here writes into the repository's knowledge packs: the
raw store is private and is never served. Turning papers into passages is stage 2 and a separate step.

discover  asks OpenAlex (a catalogue: DOI, title, citations, licence) per topic, keeps the most cited
          journal articles whose DOI belongs to Springer (link.springer.com), and writes
          ``candidates.jsonl``. It downloads no paper.
download  fetches each candidate's PDF from link.springer.com with an honest user agent and an
          anonymous cookie jar (Springer hands out a session cookie; no account or personal cookie is
          used). One request every few seconds. It stops at once on HTTP 403/429 or on two failures
          in a row (the page it got instead is kept in ``_not_pdf/``). Springer's host later answered with a JavaScript "Client Challenge" (an anti-bot check); this script
stops there and does not try to pass it. ``epmc`` is the sanctioned route for the CC papers left over.
Every file is written to ``cc/`` (a Creative Commons licence is on record) or
          ``restricted/`` (anything else, kept private), with a line in ``manifest.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import http.cookiejar
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

UA = "tox-agent-research/0.1 (personal knowledge archive; polite, rate-limited)"
SPRINGER_PREFIXES = ("10.1007/", "10.1186/")
OPENALEX = "https://api.openalex.org/works"
MAX_PDF_BYTES = 80 * 1024 * 1024

# topic id -> (OpenAlex title/abstract search, minimum citations)
TOPICS: dict[str, tuple[str, int]] = {
    "herg_cipa": ('herg AND (qsar OR "in silico" OR "drug safety" OR proarrhythmia OR "qt prolongation" OR cipa OR cardiotoxicity OR "drug discovery")', 20),
    "tox21_interference": ('(tox21 OR toxcast OR qhts OR "pan assay interference" OR "quantitative high-throughput screening") AND (interference OR cytotoxicity OR artifact OR artefact OR promiscuous OR luciferase OR "false positive" OR assay)', 15),
    "qsar_validation": ('(qsar OR "structure-activity") AND (validation OR "applicability domain" OR "best practices" OR "oecd principles")', 20),
    "read_across": ('"read-across" AND (toxicity OR chemicals OR toxicology)', 10),
    "evaluation_splits": ('("scaffold split" OR "time-split" OR "data leakage" OR "benchmark dataset" OR "cross-validation") AND ("molecular property" OR qsar OR "drug discovery" OR cheminformatics)', 20),
    "calibration_uncertainty": ('("conformal prediction" OR "uncertainty quantification" OR "uncertainty estimation" OR "model calibration") AND (qsar OR cheminformatics OR "drug discovery" OR "molecular property" OR "toxicity prediction")', 10),
    "explainability": ('(explainable OR interpretability OR interpretable OR attribution OR saliency) AND (qsar OR cheminformatics OR "drug discovery" OR "molecular property" OR "molecular graph" OR "toxicity prediction")', 10),
    "gnn_smiles_pretrain": ('("graph neural network" OR smiles OR "molecular representation" OR "molecular graph") AND ("molecular property" OR "property prediction" OR "drug discovery" OR cheminformatics OR qsar)', 20),
}
PER_TOPIC = 32


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def discover(root: Path) -> None:
    """Per topic: take OpenAlex's most *relevant* works, keep the Springer ones, rank them by citations.

    (Sorting the whole index by citations first pulls in famous papers that merely share a word.)
    """
    root.mkdir(parents=True, exist_ok=True)
    found: dict[str, dict] = {}
    for topic, (query, min_cites) in TOPICS.items():
        pool: dict[str, dict] = {}
        for page in (1, 2, 3):
            params = {
                "search": query,
                "filter": f"type:article,cited_by_count:>{min_cites - 1}",
                "per-page": "200",
                "page": str(page),
                "select": "doi,title,publication_year,cited_by_count,primary_location,open_access,relevance_score",
            }
            try:
                data = get_json(OPENALEX + "?" + urllib.parse.urlencode(params))
            except urllib.error.URLError as exc:
                print(f"[{topic}] page {page}: {exc}", file=sys.stderr)
                break
            for w in data.get("results", []):
                doi = (w.get("doi") or "").removeprefix("https://doi.org/").lower()
                if not doi.startswith(SPRINGER_PREFIXES):
                    continue
                loc = w.get("primary_location") or {}
                pool[doi] = {
                    "doi": doi,
                    "title": w.get("title"),
                    "year": w.get("publication_year"),
                    "cited_by": w.get("cited_by_count"),
                    "journal": ((loc.get("source") or {}).get("display_name")),
                    "oa_status": (w.get("open_access") or {}).get("oa_status"),
                    "license": loc.get("license"),
                    "topics": [],
                }
            time.sleep(1.0)
        top = sorted(pool.values(), key=lambda r: -(r["cited_by"] or 0))[:PER_TOPIC]
        for r in top:
            found.setdefault(r["doi"], r)["topics"].append(topic)
        print(f"[{topic}] relevant springer works {len(pool)}, kept {len(top)}")
    rows = sorted(found.values(), key=lambda r: -(r["cited_by"] or 0))
    with open(root / "candidates.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            r["lane"] = "cc" if str(r.get("license") or "").lower().startswith("cc") else "restricted"
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    cc = sum(r["lane"] == "cc" for r in rows)
    print(f"candidates: {len(rows)} (cc {cc}, restricted {len(rows) - cc}) -> {root / 'candidates.jsonl'}")


def slug(doi: str) -> str:
    return doi.replace("/", "_")


def download(root: Path, limit: int, delay: float) -> None:
    cands = [json.loads(line) for line in open(root / "candidates.jsonl", encoding="utf-8")]
    manifest_path = root / "manifest.jsonl"
    done: set[str] = set()
    if manifest_path.exists():
        done = {json.loads(line)["doi"] for line in open(manifest_path, encoding="utf-8")}
    for lane in ("cc", "restricted"):
        (root / lane).mkdir(exist_ok=True)
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [("User-Agent", UA), ("Accept", "application/pdf")]
    todo = [c for c in cands if c["doi"] not in done][:limit]
    print(f"{len(done)} already archived, fetching {len(todo)}")
    streak = 0
    for i, c in enumerate(todo, 1):
        url = f"https://link.springer.com/content/pdf/{c['doi']}.pdf"
        status, body, ctype = None, b"", ""
        try:
            with opener.open(url, timeout=90) as r:
                status, ctype = r.status, r.headers.get("Content-Type", "")
                body = r.read(MAX_PDF_BYTES + 1)
        except urllib.error.HTTPError as exc:
            status = exc.code
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"[{i}/{len(todo)}] {c['doi']}: network error {exc}")
        if status in (403, 429):
            print(f"STOP: HTTP {status} on {c['doi']} - the site is refusing; nothing more is requested.")
            return
        ok = status == 200 and body[:5] == b"%PDF-" and len(body) <= MAX_PDF_BYTES
        if not ok:
            streak += 1
            if body and body[:5] != b"%PDF-":
                # keep what the site said instead of a paper: it is the reason we were turned away
                (root / "_not_pdf").mkdir(exist_ok=True)
                (root / "_not_pdf" / f"{slug(c['doi'])}.html").write_bytes(body[:20000])
            print(f"[{i}/{len(todo)}] {c['doi']}: not archived (status {status}, type {ctype!r}, {len(body)} bytes)")
            if streak >= 2:
                print("STOP: two failures in a row - read _not_pdf/ before running again.")
                return
        else:
            streak = 0
            path = root / c["lane"] / f"{slug(c['doi'])}.pdf"
            tmp = path.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.rename(path)
            row = {**c, "url": url, "retrieved_at": now(), "bytes": len(body),
                   "sha256": hashlib.sha256(body).hexdigest(), "file": str(path.relative_to(root))}
            with open(manifest_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(todo)}] {c['lane']:10s} {len(body) / 1e6:5.2f} MB  {c['doi']}")
        time.sleep(delay + random.uniform(0, 1.5))
    print("done")


def epmc(root: Path, delay: float) -> None:
    """CC-licensed candidates the Springer host would not serve: Europe PMC's open-access full text (JATS XML).

    Europe PMC publishes this through its public REST API for exactly this use. A paper is kept only if
    Europe PMC itself reports a Creative Commons licence for it.
    """
    cands = [json.loads(line) for line in open(root / "candidates.jsonl", encoding="utf-8")]
    manifest_path = root / "manifest.jsonl"
    done = {json.loads(line)["doi"] for line in open(manifest_path, encoding="utf-8")} if manifest_path.exists() else set()
    (root / "cc").mkdir(exist_ok=True)
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    todo = [c for c in cands if c["lane"] == "cc" and c["doi"] not in done]
    print(f"{len(todo)} CC candidates not yet archived")
    kept = 0
    for i, c in enumerate(todo, 1):
        q = urllib.parse.urlencode({"query": f'DOI:"{c["doi"]}"', "resultType": "core", "format": "json", "pageSize": "1"})
        try:
            hit = (get_json(f"{base}/search?{q}").get("resultList", {}).get("result") or [None])[0]
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            print(f"[{i}/{len(todo)}] {c['doi']}: lookup failed {exc}")
            time.sleep(delay)
            continue
        lic = (hit or {}).get("license") or ""
        pmcid = (hit or {}).get("pmcid")
        if not hit or not pmcid or (hit.get("isOpenAccess") != "Y") or not lic.lower().startswith("cc"):
            print(f"[{i}/{len(todo)}] {c['doi']}: skipped (pmcid={pmcid}, license={lic!r})")
            time.sleep(delay)
            continue
        url = f"{base}/{pmcid}/fullTextXML"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read(MAX_PDF_BYTES + 1)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            print(f"[{i}/{len(todo)}] {c['doi']}: fetch failed {exc}")
            time.sleep(delay)
            continue
        if b"<article" not in body[:3000] or len(body) > MAX_PDF_BYTES:  # JATS may open with <?xml or <!DOCTYPE
            print(f"[{i}/{len(todo)}] {c['doi']}: not JATS XML ({len(body)} bytes)")
            time.sleep(delay)
            continue
        path = root / "cc" / f"{slug(c['doi'])}.xml"
        path.write_bytes(body)
        row = {**c, "license": lic, "pmcid": pmcid, "url": url, "source": "europepmc", "retrieved_at": now(),
               "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "file": str(path.relative_to(root))}
        with open(manifest_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept += 1
        print(f"[{i}/{len(todo)}] cc  {len(body) / 1e3:7.0f} KB  {pmcid}  {c['doi']}  ({lic})")
        time.sleep(delay)
    print(f"done: {kept} archived from Europe PMC")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("discover", "download", "epmc"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=250)
    ap.add_argument("--delay", type=float, default=3.0)
    a = ap.parse_args()
    root = a.root.expanduser()
    if a.command == "discover":
        discover(root)
    elif a.command == "download":
        download(root, a.limit, a.delay)
    else:
        epmc(root, a.delay)


if __name__ == "__main__":
    main()
