"""The controlled web lane (M2 pilot): what it asks, what it keeps, what it refuses."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import httpx
import pytest

from toxagent.domain.errors import EvidenceUnavailable, ProviderRateLimited
from toxagent.platform.config import ResearchSettings
from toxagent.research.providers import build_provider
from toxagent.research.providers.composite import LiteratureAndWebProvider
from toxagent.research.providers.web_search import WebSearchProvider

pytestmark = pytest.mark.anyio

KEY = "tvly-SECRET-KEY-do-not-log"
SETTINGS = replace(ResearchSettings(), web_api_key=KEY, web_domains=("epa.gov", "oecd.org"))


def _provider(handler):
    return WebSearchProvider(SETTINGS, transport=httpx.MockTransport(handler))


def _page(url, title="A page", content="An assay description.", **over):
    return {"url": url, "title": title, "content": content, "score": 0.9, **over}


async def test_the_request_names_the_domains_and_carries_the_key_only_in_the_header():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json={"results": []})

    await _provider(handler).search(query="androgen receptor assay interference", source_types=None,
                                    date_from=None, limit=5)
    assert seen["body"]["include_domains"] == ["epa.gov", "oecd.org"]
    assert seen["body"]["include_raw_content"] is False and seen["body"]["include_answer"] is False
    assert KEY not in json.dumps(seen["body"]) and seen["auth"] == f"Bearer {KEY}"


async def test_a_result_from_a_host_that_was_not_asked_for_is_dropped_not_recorded():
    def handler(request):
        return httpx.Response(200, json={"results": [
            _page("https://www.epa.gov/chemical-research/tox21"),
            _page("https://evil.example/epa.gov/page"),
            _page("https://notepa.gov.example.com/x")]})

    hits = await _provider(handler).search(query="tox21", source_types=None, date_from=None, limit=5)
    assert [h.canonical_url for h in hits] == ["https://www.epa.gov/chemical-research/tox21"]


async def test_a_web_hit_is_a_candidate_that_says_the_page_was_not_read():
    def handler(request):
        return httpx.Response(200, json={"results": [_page(
            "https://www.oecd.org/chemicalsafety/doc", published_date="2024-05-02")]})

    (hit,) = await _provider(handler).search(query="oecd guidance", source_types=None,
                                             date_from=None, limit=5)
    assert hit.source_type.value == "regulatory" and hit.published_at == date(2024, 5, 2)
    assert hit.normalized_facts["page_read"] is False and hit.normalized_facts["search_provider"] == "tavily"


async def test_failures_are_told_apart_and_none_is_an_empty_search():
    for status, error in ((429, ProviderRateLimited), (500, EvidenceUnavailable)):
        provider = _provider(lambda r, s=status: httpx.Response(s, json={}))
        with pytest.raises(error):
            await provider.search(query="x", source_types=None, date_from=None, limit=3)

    def boom(request):
        raise httpx.ConnectTimeout("slow")

    with pytest.raises(EvidenceUnavailable):
        await _provider(boom).search(query="x", source_types=None, date_from=None, limit=3)


async def test_repeated_failures_pause_the_lane_instead_of_paying_a_timeout_each_time():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500, json={})

    provider = _provider(handler)
    for _ in range(SETTINGS.circuit_failure_threshold + 3):
        with pytest.raises(EvidenceUnavailable):
            await provider.search(query="x", source_types=None, date_from=None, limit=3)
    assert calls["n"] == SETTINGS.circuit_failure_threshold


def test_the_lane_does_not_start_without_a_key_or_without_named_domains():
    with pytest.raises(ValueError, match="KEY"):
        WebSearchProvider(replace(SETTINGS, web_api_key=""))
    with pytest.raises(ValueError, match="DOMAINS"):
        WebSearchProvider(replace(SETTINGS, web_domains=()))


def test_with_no_key_nothing_changes_and_with_one_the_literature_index_stays_first():
    assert not hasattr(build_provider(ResearchSettings()), "routes_to_web")
    provider = build_provider(SETTINGS)
    assert isinstance(provider, LiteratureAndWebProvider) and provider.name == "europepmc"
    assert provider.routes_to_web(["other"]) and not provider.routes_to_web(None)
    assert not provider.routes_to_web(["article"]) and not provider.routes_to_web(["other", "article"])


async def test_a_search_with_no_source_restriction_never_reaches_the_web():
    class Lane:
        def __init__(self, name):
            self.name, self.calls = name, 0

        async def search(self, **kw):
            self.calls += 1
            return []

    literature, web = Lane("europepmc"), Lane("tavily")
    composite = LiteratureAndWebProvider(literature, web)
    await composite.search(query="q", source_types=None, date_from=None, limit=3)
    await composite.search(query="q", source_types=["regulatory"], date_from=None, limit=3)
    assert (literature.calls, web.calls) == (1, 1)
