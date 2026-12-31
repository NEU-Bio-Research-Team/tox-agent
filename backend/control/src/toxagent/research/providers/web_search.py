"""A controlled web search lane (M2 pilot): Tavily, restricted to named domains.

Not a default and not a source of claims. It exists to find what the literature
index misses -- an agency report, a guidance page, an assay description -- and
what it returns is a *candidate*: a title, a URL and the page's own excerpt,
recorded as evidence with ``provider='tavily'`` and never read as a measurement.

What keeps it controlled:

* **off unless configured** (``TOXAGENT_WEB_SEARCH_API_KEY``); the key is never
  logged and never part of a recorded payload;
* **only named domains**: the request carries them as ``include_domains`` and a
  result from any other host is dropped here, before it can become a record
  (``research/policy.py`` checks the host again);
* **no subject in the query**: the tool refuses a web query that names the
  compound or its structure (``tools/definitions/evidence.py``), because an
  unpublished compound's name must not leave the machine to find a principle;
* **bounded**: a result cap, a response-size cap, one timeout, a circuit breaker.

An excerpt is all this reads. A claim resting on it owes the reader the
"full text not read" limitation, like any abstract.
"""
from __future__ import annotations

import hashlib
from datetime import date
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx

from ...domain.errors import EvidenceUnavailable, ProviderRateLimited
from ...platform.config import ResearchSettings
from ..circuit_breaker import CircuitBreaker, CircuitOpen
from ..interfaces import SearchHit

# Shared with the other web lane (providers/web_common.py); the old private names stay as aliases.
from .web_common import (  # noqa: E402
    MAX_EXCERPT_CHARS, host_allowed as _host_allowed, identifier_for,
    parse_published as _published, source_type_for as _source_type,
)


class WebSearchProvider:
    name = "tavily"

    def __init__(self, settings: ResearchSettings, *,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not settings.web_api_key:
            raise ValueError("TOXAGENT_WEB_SEARCH_API_KEY is required for the web search lane")
        if not settings.web_domains:
            raise ValueError("TOXAGENT_WEB_ALLOWED_DOMAINS must name at least one domain: the web "
                             "lane is never open to the whole web")
        self._settings = settings
        self._domains = tuple(d.lower() for d in settings.web_domains)
        self._breaker = CircuitBreaker(failure_threshold=settings.circuit_failure_threshold,
                                       reset_after_s=settings.circuit_reset_after_s)
        self._client = httpx.AsyncClient(
            base_url=settings.web_url.rstrip("/"),
            timeout=httpx.Timeout(settings.hard_timeout_s, connect=settings.timeout_s),
            transport=transport, follow_redirects=False,
            headers={"accept": "application/json",
                     "authorization": f"Bearer {settings.web_api_key}"})

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        return self._domains

    async def search(self, *, query: str, source_types: Sequence[str] | None,
                     date_from: date | None, limit: int) -> list[SearchHit]:
        try:
            self._breaker.before_call()
        except CircuitOpen as exc:
            raise EvidenceUnavailable("the web search lane is paused after repeated failures") from exc
        body: dict[str, Any] = {
            "query": query, "max_results": max(1, min(limit, self._settings.max_results)),
            "search_depth": "basic", "include_domains": list(self._domains),
            "include_answer": False, "include_raw_content": False, "include_images": False}
        try:
            response = await self._client.post("/search", json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the web search lane could not be reached") from exc
        if response.status_code == 429:
            self._breaker.record_failure()
            raise ProviderRateLimited("the web search lane is rate limited")
        if response.status_code >= 400:
            self._breaker.record_failure()
            raise EvidenceUnavailable(f"the web search lane answered {response.status_code}")
        if len(response.content) > self._settings.max_response_bytes:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the web search response is larger than allowed")
        try:
            results = response.json().get("results") or []
        except ValueError as exc:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the web search lane returned something that is not JSON") from exc
        self._breaker.record_success()
        hits: list[SearchHit] = []
        for item in results:
            url = str(item.get("url") or "")
            if not url or not _host_allowed(url, self._domains):
                continue  # asked to stay on the named domains; a stray result is dropped
            kind = _source_type(url)
            if source_types and kind.value not in source_types:
                continue
            published = _published(item.get("published_date"))
            if date_from is not None and published is not None and published < date_from:
                continue
            digest = hashlib.sha256(url.encode()).hexdigest()[:24]
            hits.append(SearchHit(
                provider_record_id=f"web:{digest}", source_type=kind,
                title=str(item.get("title") or url)[:300], published_at=published,
                canonical_url=url, identifier=identifier_for(url),
                abstract_or_excerpt=str(item.get("content") or "")[:MAX_EXCERPT_CHARS] or None,
                normalized_facts={"search_provider": self.name, "record_kind": "web_page",
                                  "host": urlparse(url).hostname, "page_read": False,
                                  "score": item.get("score")},
                raw={"url": url, "score": item.get("score")}))
        return hits
