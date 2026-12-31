"""K5, the agency pages collected once (2026-12-30): what it holds, what it may be used for, what it did not get."""
from __future__ import annotations

import json
from collections import Counter
from urllib.parse import urlparse

import pytest

from toxagent.knowledge import Purpose, load_packaged, retrieve
from toxagent.knowledge.ingest import MAX_PASSAGE_CHARS
from toxagent.knowledge.packs import LINK_ONLY_QUOTE_CHARS, PACKAGED_DIR
from toxagent.platform.config import ResearchSettings

PACKS = {p.manifest.pack_id: p for p in load_packaged()}
K5 = PACKS["K5"]
LOG = [json.loads(line) for line in (PACKAGED_DIR / "K5" / "crawl_log.jsonl").read_text().splitlines() if line.strip()]
ALLOWED = tuple(ResearchSettings().web_domains)


def _on_allowlist(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED)


def test_k5_is_collected_not_approved_and_says_what_it_did_not_get():
    assert K5.manifest.origin == "collected" and not K5.manifest.approval.approved
    assert "Not collected" in K5.manifest.notes and "robots.txt" in K5.manifest.notes
    assert all(s.origin == "crawled" and s.kind == "regulatory" and s.retrieved_on for s in K5.sources)


def test_every_source_is_a_page_on_a_host_the_web_lane_may_reach():
    assert len(K5.sources) >= 12
    for source in K5.sources:
        assert source.url.startswith("https://") and _on_allowlist(source.url), source.url
        assert source.doi is None and source.pmid is None          # an agency page names no paper


def test_each_collected_source_has_a_log_row_and_each_refusal_is_recorded_not_hidden():
    collected = {r["url"] for r in LOG if r["collected"]}
    assert collected == {s.url for s in K5.sources}
    refused = [r for r in LOG if not r["collected"]]
    assert refused, "a crawl that was never refused anywhere is more likely to be unrecorded than lucky"
    for row in refused:
        assert row["outcome"] in {"refused", "error", "forbidden_by_robots", "robots_unreadable", "no_readable_text",
                                  "not_cached", "not_on_the_allowlist"}
    assert any(r.get("status") == 403 for r in refused)             # a site that does not serve this client stays unserved
    assert not any("sha256" in r and not r["collected"] and r["outcome"] == "fetched" for r in LOG)


def test_the_crawl_waited_as_long_as_each_host_asked():
    delays = {urlparse(r["url"]).hostname: r["delay_s"] for r in LOG if r.get("delay_s")}
    assert delays["www.fda.gov"] >= 30            # FDA's robots.txt asks for 30 s
    assert all(d >= 2 for d in delays.values())


@pytest.mark.parametrize("host_suffix, state", [("fda.gov", "allowed"), ("epa.gov", "non_commercial"),
                                                ("ema.europa.eu", "allowed"), ("tox21.gov", "link_only")])
def test_rights_follow_each_agencys_own_terms(host_suffix, state):
    sources = [s for s in K5.sources if (urlparse(s.url).hostname or "").endswith(host_suffix)]
    assert sources
    for source in sources:
        r = source.rights
        if host_suffix == "ema.europa.eu" and r.store_copy.value == "link_only":
            continue                                               # a document with its own notice: see below
        assert r.store_copy.value == state, (source.url, r.store_copy.value)
        if state != "link_only":
            assert "website terms (https://" in r.license and "\u201c" in r.license    # the sentence relied on is quoted
    # A permission that needs attribution says so in the licence the reader sees.
    if host_suffix == "ema.europa.eu":
        assert any("acknowledged as the source" in s.rights.license for s in sources)


def test_a_source_with_only_a_short_quotation_has_exactly_one_passage_of_at_most_that_many_characters():
    by_source = Counter(p.source_ref for p in K5.passages)
    short = [s for s in K5.sources if s.rights.store_copy.value == "link_only"]
    assert short
    for source in short:
        assert by_source[source.source_ref] == 1, source.url
    assert all(len(p.text) <= LINK_ONLY_QUOTE_CHARS for p in K5.passages if p.source_ref in {s.source_ref for s in short})


def test_a_document_with_its_own_copyright_notice_is_cut_down_whatever_the_site_terms_say():
    flagged = [r for r in LOG if r.get("notice")]
    assert flagged, "the EMA S7B PDF carries a copyright line; the check that finds it is the point"
    for row in flagged:
        source = next(s for s in K5.sources if s.url == row["url"])
        assert row["downgraded_by_notice"] and source.rights.store_copy.value == "link_only"
        assert "carries a notice" in source.rights.license


def test_passages_are_clean_text_inside_the_loaders_limits_and_forbid_what_an_agency_page_cannot_say():
    for p in K5.passages:
        assert 0 < len(p.text) <= MAX_PASSAGE_CHARS and p.locator and p.topics
        assert p.kind.value == "general_principle" and p.about_subject is None
        assert {"measured_on_subject", "set_verdict", "override_prediction"} <= {c.value for c in p.forbidden_claims}
        assert "Contains Nonbinding Recommendations" not in p.text      # a running head of the PDF, not content
        assert "...." not in p.text                                     # a table of contents' dot leaders
        assert "not a measurement of any compound" in p.scope_note


def test_a_question_an_agent_would_ask_finds_the_agency_text_that_answers_it():
    def titles(question, **kw):
        found = retrieve(PACKS.values(), Purpose.PRINCIPLE, question, limit=5, **kw)
        by_ref = {s.source_ref: s for p in PACKS.values() for s in p.sources}
        return [(h.pack_id, by_ref[h.passage.source_ref].title) for h in found.hits]

    assert any(pack == "K5" and "E14 and S7B" in t for pack, t in
               titles("best practice considerations for in vitro hERG studies"))
    assert any(pack == "K5" and "ToxCast" in t for pack, t in titles("ToxCast owner's manual data flags"))
    assert any(pack == "K5" and "Tox21" in t for pack, t in titles("what is the Tox21 program"))
    assert any(pack == "K5" and "Androgen" in t.title() or "Alternative" in t for pack, t in
               titles("androgen receptor pathway model for endocrine screening"))


def test_nothing_is_claimed_about_a_site_that_would_not_serve_us():
    served = {urlparse(s.url).hostname for s in K5.sources}
    assert "www.oecd.org" not in served and "ntp.niehs.nih.gov" not in served
