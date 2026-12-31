"""Several web lanes, in order of preference: the first that can be asked answers.

A lane that *could not be asked* (an outage, a rate limit, an open circuit) is passed over; a lane that
was asked and found nothing is an answer, and it is returned as it is -- falling through to a second
vendor on every empty result would spend that vendor's quota, and send the question to one more party,
for something the first lane already said. ``fall_back_on_empty`` turns that on where a measurement
shows it is worth it.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

from ...domain.errors import EvidenceUnavailable, ProviderRateLimited
from ..interfaces import ResearchProvider, SearchHit


class FallbackWebProvider:
    def __init__(self, lanes: Sequence[ResearchProvider], *, fall_back_on_empty: bool = False) -> None:
        if not lanes:
            raise ValueError("a web lane chain needs at least one lane")
        self._lanes = tuple(lanes)
        self._fall_back_on_empty = fall_back_on_empty
        self.name = "+".join(lane.name for lane in self._lanes)

    @property
    def lanes(self) -> tuple[ResearchProvider, ...]:
        return self._lanes

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        hosts: list[str] = []
        for lane in self._lanes:
            for host in getattr(lane, "allowed_hosts", ()):
                if host not in hosts:
                    hosts.append(host)
        return tuple(hosts)

    async def search(self, *, query: str, source_types: Sequence[str] | None,
                     date_from: date | None, limit: int) -> list[SearchHit]:
        failures: list[str] = []
        for lane in self._lanes:
            try:
                hits = await lane.search(query=query, source_types=source_types, date_from=date_from,
                                         limit=limit)
            except (EvidenceUnavailable, ProviderRateLimited) as exc:
                failures.append(f"{lane.name}: {exc}")
                continue
            if hits or not self._fall_back_on_empty or lane is self._lanes[-1]:
                return hits
        raise EvidenceUnavailable("no web lane could be asked (" + "; ".join(failures) + ")")

    async def aclose(self) -> None:
        for lane in self._lanes:
            close = getattr(lane, "aclose", None)
            if close is not None:
                await close()
