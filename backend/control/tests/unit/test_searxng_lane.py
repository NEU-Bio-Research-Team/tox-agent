"""The SearXNG web lane and the chain that puts it before Tavily (search-pipeline step 2)."""
from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from toxagent.domain.errors import EvidenceUnavailable, ProviderRateLimited
from toxagent.platform.config import ResearchSettings
from toxagent.research.providers import build_provider
from toxagent.research.providers.composite import LiteratureAndWebProvider
from toxagent.research.providers.searxng import SearxngProvider
from toxagent.research.providers.web_chain import FallbackWebProvider
from toxagent.research.providers.web_common import identifier_for
from toxagent.research.providers.web_search import WebSearchProvider

pytestmark = pytest.mark.anyio

SETTINGS = replace(ResearchSettings(), searxng_url="http://searx.test:8080",
                   web_domains=("epa.gov", "oecd.org", "ncbi.nlm.nih.gov"))


def _lane(handler, **kw):
    return SearxngProvider(SETTINGS, transport=httpx.MockTransport(handler), **kw)


def _result(url, title="A page", content="An assay description.", **over):
    return {"url": url, "title": title, "content": content, "engines": ["duckduckgo"], "score": 1.0, **over}


async def _search(lane, query="androgen receptor assay interference", **kw):
    return await lane.search(query=query, source_types=kw.get("source_types"), date_from=None,
                             limit=kw.get("limit", 5))


async def test_the_request_asks_for_json_and_scopes_the_query_to_the_named_domains():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        seen["headers"] = dict(request.headers)
        return httpx.Response(200, json={"results": [_result("https://www.epa.gov/x")]})

    await _search(_lane(handler))
    assert seen["params"]["format"] == "json" and seen["params"]["categories"] == "general"
    q = seen["params"]["q"]
    assert q.startswith("androgen receptor assay interference (")
    assert all(f"site:{d}" in q for d in SETTINGS.web_domains)
    assert "authorization" not in seen["headers"]          # no key: nothing secret to leak


async def test_site_scope_can_be_switched_off_so_the_evaluation_can_compare_the_two():
    seen: dict = {}

    def handler(request):
        seen["q"] = request.url.params["q"]
        return httpx.Response(200, json={"results": []})

    await _search(_lane(handler, site_scope="none"))
    assert seen["q"] == "androgen receptor assay interference"


async def test_a_result_from_a_host_that_was_not_named_is_dropped_and_a_repeat_counts_once():
    def handler(request):
        return httpx.Response(200, json={"results": [
            _result("https://www.epa.gov/a"), _result("https://www.epa.gov/a"),
            _result("https://evil.example/www.epa.gov/b"), _result("https://notepa.gov.example.com/c"),
            _result("https://www.oecd.org/d")]})

    hits = await _search(_lane(handler))
    assert [h.canonical_url for h in hits] == ["https://www.epa.gov/a", "https://www.oecd.org/d"]


async def test_a_hit_is_a_candidate_that_says_the_page_was_not_read_and_which_lane_found_it():
    def handler(request):
        return httpx.Response(200, json={"results": [_result(
            "https://www.oecd.org/chemicalsafety/doc", publishedDate="2024-05-02T00:00:00")]})

    (hit,) = await _search(_lane(handler))
    assert hit.normalized_facts["page_read"] is False
    assert hit.normalized_facts["search_provider"] == "searxng"
    assert hit.source_type.value == "regulatory" and str(hit.published_at) == "2024-05-02"


async def test_a_403_is_reported_as_json_not_enabled_and_not_as_nothing_found():
    lane = _lane(lambda request: httpx.Response(403, text="Forbidden"))
    with pytest.raises(EvidenceUnavailable, match="JSON output is not enabled"):
        await _search(lane)


async def test_engines_that_did_not_answer_are_an_outage_and_not_an_empty_result():
    def handler(request):
        return httpx.Response(200, json={"results": [],
                                         "unresponsive_engines": [["google", "CAPTCHA"], ["brave", "timeout"]]})

    with pytest.raises(EvidenceUnavailable, match="no engine behind SearXNG answered"):
        await _search(_lane(handler))


async def test_a_real_empty_answer_is_an_answer_and_a_partial_outage_still_returns_what_was_found():
    assert await _search(_lane(lambda r: httpx.Response(200, json={"results": []}))) == []

    def partial(request):
        return httpx.Response(200, json={"results": [_result("https://www.epa.gov/a")],
                                         "unresponsive_engines": [["google", "CAPTCHA"]]})

    assert len(await _search(_lane(partial))) == 1


async def test_a_rate_limit_is_its_own_error_and_repeated_failures_open_the_circuit():
    with pytest.raises(ProviderRateLimited):
        await _search(_lane(lambda r: httpx.Response(429)))
    calls = {"n": 0}

    def down(request):
        calls["n"] += 1
        return httpx.Response(500)

    lane = _lane(down)
    for _ in range(SETTINGS.circuit_failure_threshold):
        with pytest.raises(EvidenceUnavailable):
            await _search(lane)
    before = calls["n"]
    with pytest.raises(EvidenceUnavailable, match="paused"):
        await _search(lane)
    assert calls["n"] == before                            # the open circuit asked nobody


async def test_something_that_is_not_json_is_an_outage():
    with pytest.raises(EvidenceUnavailable, match="not JSON"):
        await _search(_lane(lambda r: httpx.Response(200, text="<html>captcha</html>")))


@pytest.mark.parametrize("url, expected", [
    ("https://pubmed.ncbi.nlm.nih.gov/22921073/", "pmid:22921073"),
    ("https://europepmc.org/article/MED/22921073", "pmid:22921073"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4349800/", "pmcid:pmc4349800"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/", "pmcid:pmc4349800"),
    ("https://www.epa.gov/chemical-research/tox21", None),
    ("https://pubmed.ncbi.nlm.nih.gov/?term=herg", None),
])
def test_a_page_that_is_a_papers_page_carries_the_papers_identifier(url, expected):
    identifier = identifier_for(url)
    assert identifier.dedupe_key == expected
    assert identifier.other == f"url:{url}"


# --- the chain ---------------------------------------------------------------------------------

class _Lane:
    def __init__(self, name, *, hits=(), error=None, hosts=("epa.gov",)):
        self.name, self._hits, self._error, self.allowed_hosts, self.asked = name, list(hits), error, hosts, 0

    async def search(self, **kw):
        self.asked += 1
        if self._error:
            raise self._error
        return self._hits


async def _chain_search(chain):
    return await chain.search(query="q", source_types=None, date_from=None, limit=3)


async def test_a_lane_that_could_not_be_asked_is_passed_over_and_the_next_one_answers():
    first = _Lane("searxng", error=EvidenceUnavailable("down"))
    second = _Lane("tavily", hits=["hit"])
    assert await _chain_search(FallbackWebProvider([first, second])) == ["hit"]
    assert (first.asked, second.asked) == (1, 1)


async def test_a_lane_that_found_nothing_is_an_answer_and_the_second_vendor_is_not_asked():
    first, second = _Lane("searxng", hits=[]), _Lane("tavily", hits=["hit"])
    assert await _chain_search(FallbackWebProvider([first, second])) == []
    assert second.asked == 0
    first, second = _Lane("searxng", hits=[]), _Lane("tavily", hits=["hit"])
    assert await _chain_search(FallbackWebProvider([first, second], fall_back_on_empty=True)) == ["hit"]


async def test_when_no_lane_can_be_asked_the_failure_names_each_and_is_an_outage():
    chain = FallbackWebProvider([_Lane("searxng", error=EvidenceUnavailable("down")),
                                 _Lane("tavily", error=ProviderRateLimited("slow down"))])
    with pytest.raises(EvidenceUnavailable, match="searxng: down; tavily: slow down"):
        await _chain_search(chain)


def test_the_chain_allows_the_hosts_of_every_lane_once():
    chain = FallbackWebProvider([_Lane("a", hosts=("epa.gov", "oecd.org")), _Lane("b", hosts=("oecd.org", "fda.gov"))])
    assert chain.allowed_hosts == ("epa.gov", "oecd.org", "fda.gov") and chain.name == "a+b"


# --- wiring ------------------------------------------------------------------------------------

def test_no_web_setting_means_no_web_lane():
    assert not isinstance(build_provider(replace(ResearchSettings(), searxng_url="", web_api_key="")),
                          LiteratureAndWebProvider)


def test_searxng_alone_is_the_web_lane_and_it_routes_web_source_types_only():
    provider = build_provider(SETTINGS)
    assert isinstance(provider, LiteratureAndWebProvider)
    assert provider.routes_to_web(["regulatory"]) and not provider.routes_to_web(["journal_article", "regulatory"])
    assert provider.allowed_hosts[-3:] == SETTINGS.web_domains


def test_with_both_the_free_lane_comes_first_and_the_keyed_one_is_the_fallback():
    provider = build_provider(replace(SETTINGS, web_api_key="tvly-key"))
    chain = provider._web
    assert isinstance(chain, FallbackWebProvider)
    assert [type(lane) for lane in chain.lanes] == [SearxngProvider, WebSearchProvider]
