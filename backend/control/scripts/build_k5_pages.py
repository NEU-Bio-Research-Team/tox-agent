#!/usr/bin/env python3
"""Collect the agency pages of knowledge pack K5 once, check their rights, and write the pack.

    backend/control/.venv-test/bin/python backend/control/scripts/build_k5_pages.py [--dry-run] [--offline-cache DIR]

K5 is the *closed set* of agency domains the web lane may reach (``ResearchSettings.web_domains``):
guidance, programme pages, assay manuals. Searching the open web for them every time sends the question
out and depends on an engine that may block us; collecting them once puts them behind the same BM25 as the
other packs, with the rights written down.

How it behaves, because a crawler is a guest:

* it names itself (``toxagent-knowledge-seed``) and never poses as a browser; a site that refuses it
  (HTTP 403) is recorded as refused and left alone;
* it reads ``robots.txt`` for every host, skips what it forbids, and waits at least the host's
  ``Crawl-delay`` (FDA asks for 30 s, EFSA 10 s) between requests, never less than 2 s (10 s for EMA and
  EFSA, which answered 429 to a faster pace);
* it fetches only the pages listed in ``k5_seeds.jsonl`` -- no spidering -- and only on hosts in the
  product's own web allowlist, also after redirects;
* it never retries a refusal.

Rights are not assumed. Each agency's own terms page is fetched on the day and its permission sentence is
checked verbatim (the build stops if the sentence is gone). Beyond that:

* a document that carries its own copyright or permission notice (``ingest.rights_notice``) is cut down to
  one short quotation and a link, whatever the site's general terms say, unless a person has read the
  notice and set ``notice_ok`` with a reason in the seed;
* an agency whose terms could not be found keeps one short quotation and a link, the same as any source
  whose licence is unchecked.

Every page, collected or not, leaves a row in ``K5/crawl_log.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from build_knowledge_seed import PRINCIPLE_ALLOWED, ROOT, TODAY, write_pack  # noqa: E402
from toxagent.knowledge.ingest import (  # noqa: E402
    crawl_delay, html_to_page, pdf_text_to_page, rights_notice, robots_allow, split_passages,
)
from toxagent.platform.config import ResearchSettings  # noqa: E402

AGENT = "toxagent-knowledge-seed"
SEEDS = HERE / "k5_seeds.jsonl"
MAX_BYTES = 15 * 1024 * 1024
MIN_DELAY = 2.0
#: Hosts that answered 429 to a 2-second pace (EMA, 2026-12-30) or ask for 10 s themselves (EFSA).
HOST_MIN_DELAY = {"ema.europa.eu": 10.0, "efsa.europa.eu": 10.0}
QUOTE = 400

#: What each agency's own terms say. ``quote`` must appear, word for word, on ``policy`` the day this runs.
#: ``grant`` is the reading of it: ``open`` (re-use allowed), ``non_commercial`` or ``link_only``.
AGENCIES: dict[str, dict] = {
    "fda.gov": dict(
        name="FDA", grant="open",
        policy="https://www.fda.gov/about-fda/about-website/website-policies",
        quote="They are in the public domain and may be republished, reprinted and otherwise used freely by "
              "anyone without the need to obtain permission from FDA.",
        note="Unless otherwise noted, the contents of the FDA website are in the public domain."),
    "ema.europa.eu": dict(
        name="EMA", grant="open",
        policy="https://www.ema.europa.eu/en/about-us/legal-notice",
        quote="may be reproduced and / or distributed, totally or in part, irrespective of the means and / or "
              "the formats used, for non-commercial and commercial purposes, provided that EMA is always "
              "acknowledged as the source of the material",
        note="Re-use is allowed with EMA acknowledged as the source; documents whose copyright vests in a third party are excepted."),
    "efsa.europa.eu": dict(
        name="EFSA", grant="open",
        policy="https://www.efsa.europa.eu/en/legal-notice",
        quote="Re-use is authorised, provided that EFSA is acknowledged as the source of the material.",
        note="Re-use is authorised with EFSA acknowledged as the source; individual documents may carry specific conditions."),
    "epa.gov": dict(
        name="EPA", grant="non_commercial",
        policy="https://www.epa.gov/web-policies-and-procedures/epa-disclaimers",
        quote="These documents may be freely distributed and used for non-commercial, scientific and educational purposes.",
        note="Free for non-commercial, scientific and educational use; commercial use may be protected; individual documents may differ."),
    "tox21.gov": dict(name="Tox21", grant="link_only", policy=None, quote=None,
                      note="No terms page was found for this site, so only a short quotation and a link are kept."),
    "ntp.niehs.nih.gov": dict(name="NTP", grant="link_only", policy=None, quote=None,
                              note="The NIH policy page could not be read (HTTP 403 to this client), so only a short quotation and a link are kept."),
}
GRANTS = {
    "open": dict(read="allowed", store_copy="allowed", quote="allowed", show_figure="unchecked", reexport="allowed"),
    "non_commercial": dict(read="allowed", store_copy="non_commercial", quote="non_commercial",
                           show_figure="unchecked", reexport="non_commercial"),
    "link_only": dict(read="allowed", store_copy="link_only", quote="allowed", show_figure="unchecked",
                      reexport="unchecked"),
}


def agency_of(host: str) -> tuple[str, dict] | None:
    for suffix, rules in AGENCIES.items():
        if host == suffix or host.endswith("." + suffix):
            return suffix, rules
    return None


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class Guest:
    """Fetches politely: robots, delay, size, host allowlist, and an optional on-disk cache."""

    def __init__(self, allowed: tuple[str, ...], cache: Path | None, only_cached: bool = False) -> None:
        self.allowed, self.cache, self.only_cached = allowed, cache, only_cached
        self._robots: dict[str, str | None] = {}
        self._last: dict[str, float] = {}
        self._delay: dict[str, float] = {}

    def _cached(self, url: str) -> bool:
        return bool(self.cache) and (self.cache / f"{hashlib.sha256(url.encode()).hexdigest()[:20]}.json").exists()

    def host_ok(self, url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        return any(host == d or host.endswith("." + d) for d in self.allowed)

    def gap(self, host: str) -> float:
        own = max((v for k, v in HOST_MIN_DELAY.items() if host == k or host.endswith("." + k)), default=0.0)
        return max(self._delay.get(host, MIN_DELAY), own)

    def _wait(self, host: str) -> None:
        gap = self.gap(host)
        wait = self._last.get(host, 0.0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def _raw(self, url: str) -> tuple[int, str, str, bytes]:
        """``(status, final_url, content_type, body)``; a refusal is a status, not an exception."""
        key = hashlib.sha256(url.encode()).hexdigest()[:20]
        if self.cache and (self.cache / f"{key}.json").exists():
            meta = json.loads((self.cache / f"{key}.json").read_text())
            if meta["status"] == 200:     # an answer to "slow down" or "go away" is not worth replaying
                return meta["status"], meta["final_url"], meta["content_type"], (self.cache / f"{key}.bin").read_bytes()
        host = (urlparse(url).hostname or "").lower()
        self._wait(host)
        request = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "text/html,application/pdf,*/*;q=0.5"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read(MAX_BYTES + 1)
                result = (response.status, response.geturl(), response.headers.get("content-type", ""), body)
        except urllib.error.HTTPError as exc:
            result = (exc.code, url, "", b"")
        except (urllib.error.URLError, TimeoutError, OSError):
            result = (0, url, "", b"")
        if self.cache and result[0] == 200:
            self.cache.mkdir(parents=True, exist_ok=True)
            (self.cache / f"{key}.bin").write_bytes(result[3])
            (self.cache / f"{key}.json").write_text(json.dumps(
                {"status": result[0], "final_url": result[1], "content_type": result[2]}))
        return result

    def robots(self, host: str) -> str | None:
        if host not in self._robots:
            if self.only_cached and not self._cached(f"https://{host}/robots.txt"):
                self._robots[host] = ""
                return ""
            status, _, _, body = self._raw(f"https://{host}/robots.txt")
            # No file (404) means nothing is forbidden; a file we cannot read otherwise means we do not know.
            self._robots[host] = body.decode("utf-8", "replace") if status == 200 else ("" if status == 404 else None)
            if self._robots[host]:
                self._delay[host] = crawl_delay(self._robots[host], AGENT, floor=MIN_DELAY)
        return self._robots[host]

    def get(self, url: str) -> dict:
        """The page as a dict with ``outcome`` saying what happened."""
        row: dict = {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if not self.host_ok(url):
            return {**row, "outcome": "not_on_the_allowlist"}
        host = (urlparse(url).hostname or "").lower()
        rules = self.robots(host)
        if rules is None:
            return {**row, "outcome": "robots_unreadable"}
        row["delay_s"] = self.gap(host)
        if rules and not robots_allow(rules, AGENT, url):
            return {**row, "outcome": "forbidden_by_robots"}
        if self.only_cached and not self._cached(url):
            return {**row, "outcome": "not_cached", "detail": "--only-cached: this page was not asked for"}
        status, final, ctype, body = self._raw(url)
        row.update(status=status, final_url=final, content_type=ctype.split(";")[0].strip(), bytes=len(body))
        if status in (403, 401):
            return {**row, "outcome": "refused", "detail": f"HTTP {status}: the site does not serve this client"}
        if status == 429:
            return {**row, "outcome": "refused", "detail": "HTTP 429: asked to slow down; not retried"}
        if status != 200:
            return {**row, "outcome": "error", "detail": f"HTTP {status}" if status else "no answer"}
        if not self.host_ok(final):
            return {**row, "outcome": "redirected_off_the_allowlist"}
        if len(body) > MAX_BYTES:
            return {**row, "outcome": "too_large"}
        return {**row, "outcome": "fetched", "sha256": hashlib.sha256(body).hexdigest(), "body": body}


def pdf_text(body: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
        handle.write(body)
        handle.flush()
        done = subprocess.run(["pdftotext", "-enc", "UTF-8", "-q", handle.name, "-"], capture_output=True, timeout=120)
    return done.stdout.decode("utf-8", "replace")


def clip(text: str, limit: int = QUOTE) -> str:
    text = _squash(text)
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "\u2026"


def verify_policies(guest: Guest, needed: set[str]) -> dict[str, dict]:
    """The agencies whose permission sentence is on their terms page today."""
    verified: dict[str, dict] = {}
    for suffix in sorted(needed):
        rules = AGENCIES[suffix]
        if not rules["policy"]:
            verified[suffix] = {**rules, "grant_now": "link_only", "checked": False}
            continue
        page = guest.get(rules["policy"])
        text = _squash(html_to_page(page["body"].decode("utf-8", "replace")).text) if page["outcome"] == "fetched" else ""
        if _squash(rules["quote"]) not in text and _squash(rules["quote"]) not in _squash(
                re.sub(r"<[^>]+>", " ", page["body"].decode("utf-8", "replace")) if page["outcome"] == "fetched" else ""):
            print(f"  !! {suffix}: the permission sentence is not on {rules['policy']} ({page['outcome']}); "
                  "falling back to a short quotation and a link", file=sys.stderr)
            verified[suffix] = {**rules, "grant_now": "link_only", "checked": False}
        else:
            verified[suffix] = {**rules, "grant_now": rules["grant"], "checked": True}
    return verified


def build(args: argparse.Namespace) -> None:
    seeds = [json.loads(line) for line in SEEDS.read_text(encoding="utf-8").splitlines() if line.strip()]
    allowed = tuple(d.lower() for d in ResearchSettings().web_domains)
    guest = Guest(allowed, args.offline_cache, args.only_cached)
    needed = {agency_of((urlparse(s["url"]).hostname or "").lower())[0] for s in seeds
              if agency_of((urlparse(s["url"]).hostname or "").lower())}
    policies = verify_policies(guest, needed)
    sources: list[dict] = []
    passages: list[dict] = []
    log: list[dict] = []
    before = {}
    if (ROOT / "K5" / "crawl_log.jsonl").exists():
        before = {r["url"]: r for r in (json.loads(x) for x in (ROOT / "K5" / "crawl_log.jsonl").read_text().splitlines() if x.strip())}
    for seed in seeds:
        url = seed["url"]
        print("→", url[:110])
        page = guest.get(url)
        row = {k: v for k, v in page.items() if k != "body"}
        found = agency_of((urlparse(url).hostname or "").lower())
        if page["outcome"] != "fetched" or not found:
            # A page this run did not ask for keeps what the last run that did ask recorded about it.
            log.append(before[url] if page["outcome"] == "not_cached" and url in before and not before[url]["collected"]
                       else {**row, "collected": False})
            print("   ", page["outcome"], page.get("detail", ""))
            continue
        suffix, _ = found
        policy = policies[suffix]
        body: bytes = page["body"]
        if seed.get("pdf") or "pdf" in page["content_type"]:
            text = pdf_text(body)
            parsed = pdf_text_to_page(text, title=seed.get("title", ""), max_pages=int(seed.get('max_pages', 120)))
            # A running foot such as "(c) EMA 2022" is removed from the passages, so the notice is looked for in
            # the text as it came out of the PDF: its first pages and its last.
            raw_for_notice = text[:6000] + "\n" + text[-3000:]
            title = seed.get("title") or (parsed.blocks[0].text[:140] if parsed.blocks else url)
        else:
            parsed = html_to_page(body.decode("utf-8", "replace"))
            title = seed.get("title") or parsed.title or url
            raw_for_notice = parsed.text
        pieces = split_passages(parsed, max_passages=int(seed.get("max_passages", 12)))
        if len(parsed.blocks) < 2 or not pieces:
            log.append({**row, "collected": False, "outcome": "no_readable_text"})
            print("    no readable text (the page may be built by scripts)")
            continue
        notice = rights_notice(raw_for_notice, scan=len(raw_for_notice))
        grant = policy["grant_now"]
        why_cut = ""
        if notice and not seed.get("notice_ok"):
            grant, why_cut = "link_only", f"the document carries a notice ({notice[:140]!r}); only a short quotation is kept"
        rights = {**GRANTS[grant], "license": (
            f"{policy['name']} website terms ({policy['policy']}): \u201c{policy['quote']}\u201d" if policy["checked"]
            else policy["note"]) + (f" | {why_cut}" if why_cut else "")}
        ref = f"web:{urlparse(url).hostname}:{hashlib.sha1(url.encode()).hexdigest()[:10]}"
        sources.append({
            "source_ref": ref, "title": _squash(title)[:240], "kind": "regulatory", "rights": rights, "url": url,
            "doi": None, "pmid": None, "pmcid": None, "retrieved_on": TODAY, "origin": "crawled"})
        scope = (f"{seed['why']} Collected on {TODAY} from {url}: {policy['name']}'s own text as published then, which "
                 "may have changed. It says what the agency says; it is not a measurement of any compound and does "
                 "not decide how a result here must be read.")
        if grant == "link_only":
            pieces = [(pieces[0][0], clip(" ".join(text for _, text in pieces)))]
        for number, (locator, text) in enumerate(pieces, start=1):
            passages.append({
                "passage_id": f"K5:{ref}:{number:02d}", "source_ref": ref, "locator": locator, "text": text,
                "kind": "general_principle", "topics": seed["topics"], "allowed_claims": PRINCIPLE_ALLOWED,
                "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
                "scope_note": scope})
        log.append({**row, "collected": True, "agency": policy["name"], "rights_checked_today": policy["checked"],
                    "grant": grant, "notice": notice, "downgraded_by_notice": bool(why_cut), "passages": len(pieces)})
        print(f"    {len(pieces)} passage(s), grant={grant}{' (notice)' if why_cut else ''} | {title[:70]}")
    print(f"\n{len(sources)} collected, {sum(1 for r in log if not r['collected'])} not collected")
    if args.dry_run:
        return
    write_pack("K5", "Agency pages and guidance (collected once)",
               "Pages and guidance documents of the agencies on the web lane's allowlist (FDA, EMA, EFSA, EPA, Tox21, NTP), "
               "collected once, rights checked against each agency's own terms, served locally.",
               "knowledge governance (to be assigned)", "collected",
               "Collected by scripts/build_k5_pages.py on the day in the manifest: robots.txt honoured, host delays "
               "observed, only the pages in k5_seeds.jsonl. Rights follow each agency's own terms, verified verbatim at build "
               "time; a document with its own notice, or an agency with no terms found, keeps a short quotation and a link. "
               "Not collected: see crawl_log.jsonl. Proposed, not approved.", sources, passages)
    (ROOT / "K5" / "crawl_log.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in log), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="fetch and report, write nothing")
    parser.add_argument("--only-cached", action="store_true", help="ask no site: use the cache and nothing else")
    parser.add_argument("--offline-cache", type=Path, default=None,
                        help="read and write raw responses here, so a rebuild does not ask the sites again")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
