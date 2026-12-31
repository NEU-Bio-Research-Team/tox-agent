"""A web lane backed by a SearXNG instance the deployment runs (search-pipeline step 2).

SearXNG is a metasearch engine: it asks Google, Bing, DuckDuckGo and others on the deployment's behalf
and returns one JSON list. It costs no per-query fee, but three things about it shape this adapter:

* **The query still leaves the machine.** Self-hosting the engine does not keep the question local; the
  upstream engines see it. So this lane sits behind the same refusal as the Tavily lane: a query that
  names the compound or its structure is never sent (``tools/definitions/evidence.py``).
* **Its JSON output is off unless the operator enables it** (``search.formats`` in ``settings.yml``); an
  instance without it answers 403. That is reported as such, not as "nothing found".
* **It has no domain filter.** Whatever the engines return is filtered here to the hosts the deployment
  named, so a result from anywhere else never becomes a record. The query may also be scoped with
  ``site:`` terms; whether the engines honour them is something the evaluation measures, not assumed.

A page found this way is a candidate: a title, an address and the engine's own excerpt, ``page_read``
false, never a measurement. An empty answer from engines that did not answer is an *outage*, not "no
result": it raises, so the caller can say "could not ask".
"""
from __future__ import annotations

import hashlib
from datetime import date
from typing import Any, Literal, Sequence
from urllib.parse import urlparse

import httpx

from ...domain.errors import EvidenceUnavailable, ProviderRateLimited
from ...platform.config import ResearchSettings
from ..circuit_breaker import CircuitBreaker, CircuitOpen
from ..interfaces import SearchHit
from .web_common import MAX_EXCERPT_CHARS, host_allowed, identifier_for, parse_published, source_type_for

SiteScope = Literal["none", "or"]


class SearxngProvider:
    name = "searxng"

    def __init__(self, settings: ResearchSettings, *, site_scope: SiteScope = "or",
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not settings.searxng_url:
            raise ValueError("TOXAGENT_SEARXNG_URL is required for the SearXNG web lane")
        if not settings.web_domains:
            raise ValueError("TOXAGENT_WEB_ALLOWED_DOMAINS must name at least one domain: the web "
                             "lane is never open to the whole web")
        self._settings = settings
        self._domains = tuple(d.lower() for d in settings.web_domains)
        self._site_scope = site_scope
        self._breaker = CircuitBreaker(failure_threshold=settings.circuit_failure_threshold,
                                       reset_after_s=settings.circuit_reset_after_s)
        self._client = httpx.AsyncClient(
            base_url=settings.searxng_url.rstrip("/"),
            timeout=httpx.Timeout(settings.hard_timeout_s, connect=settings.timeout_s),
            transport=transport, follow_redirects=False, headers={"accept": "application/json"})

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        return self._domains

    def _scoped(self, query: str) -> str:
        if self._site_scope == "or":
            return f"{query} ({' OR '.join(f'site:{d}' for d in self._domains)})"
        return query

    async def fetch(self, query: str) -> dict[str, Any]:
        """The instance's JSON answer for ``query``, after every failure has been named.

        Exposed (not private) so the evaluation can read ``unresponsive_engines`` too.
        """
        try:
            self._breaker.before_call()
        except CircuitOpen as exc:
            raise EvidenceUnavailable("the SearXNG lane is paused after repeated failures") from exc
        try:
            response = await self._client.get("/search", params={
                "q": self._scoped(query), "format": "json", "categories": "general", "language": "en",
                "safesearch": 0})
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the SearXNG instance could not be reached") from exc
        if response.status_code == 403:
            # Not an outage of the engines: the instance refuses JSON until the operator enables it.
            self._breaker.record_failure()
            raise EvidenceUnavailable(
                "the SearXNG instance answered 403: JSON output is not enabled "
                "(settings.yml, search.formats) or the request was blocked")
        if response.status_code == 429:
            self._breaker.record_failure()
            raise ProviderRateLimited("the SearXNG instance is rate limited")
        if response.status_code >= 400:
            self._breaker.record_failure()
            raise EvidenceUnavailable(f"the SearXNG instance answered {response.status_code}")
        if len(response.content) > self._settings.max_response_bytes:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the SearXNG response is larger than allowed")
        try:
            body = response.json()
        except ValueError as exc:
            self._breaker.record_failure()
            raise EvidenceUnavailable("the SearXNG instance returned something that is not JSON") from exc
        if not isinstance(body, dict):
            self._breaker.record_failure()
            raise EvidenceUnavailable("the SearXNG instance returned an unexpected shape")
        self._breaker.record_success()
        return body

    async def search(self, *, query: str, source_types: Sequence[str] | None,
                     date_from: date | None, limit: int) -> list[SearchHit]:
        body = await self.fetch(query)
        if not (body.get("results") or []) and (body.get("unresponsive_engines") or []):
            # Engines that did not answer say nothing about the question: that is "could not ask".
            named = ", ".join(sorted({str(e[0]) for e in body["unresponsive_engines"] if e}))
            raise EvidenceUnavailable(f"no engine behind SearXNG answered ({named})")
        return self.hits_from(body, source_types=source_types, date_from=date_from, limit=limit)

    def hits_from(self, body: dict[str, Any], *, source_types: Sequence[str] | None,
                  date_from: date | None, limit: int) -> list[SearchHit]:
        """The records one answer yields: only the named hosts, each page once, at most ``limit``."""
        cap = max(1, min(limit, self._settings.max_results))
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in body.get("results") or []:
            url = str(item.get("url") or "")
            if not url or url in seen or not host_allowed(url, self._domains):
                continue  # asked to stay on the named domains; a stray result is dropped
            seen.add(url)
            kind = source_type_for(url)
            if source_types and kind.value not in source_types:
                continue
            published = parse_published(item.get("publishedDate"))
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
                                  "engines": list(item.get("engines") or [])[:6],
                                  "score": item.get("score")},
                raw={"url": url, "score": item.get("score")}))
            if len(hits) >= cap:
                break
        return hits
