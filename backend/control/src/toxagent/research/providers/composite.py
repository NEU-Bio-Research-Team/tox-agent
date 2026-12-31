"""One search tool, two lanes: the literature index and the controlled web lane.

A question for ``source_types`` that only a web page can be (agency, guidance,
vendor documentation, other) goes to the web lane; anything else -- including
"no restriction" -- goes to the literature index, so enabling the web lane never
changes what an ordinary literature search does.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

from ..interfaces import ResearchProvider, SearchHit
from .web_common import WEB_SOURCE_TYPES


class LiteratureAndWebProvider:
    def __init__(self, literature: ResearchProvider, web: ResearchProvider) -> None:
        self._literature, self._web = literature, web
        # The literature lane's name stays the composite's: it is what the
        # query planner and the stored records of an ordinary search say.
        self.name = literature.name

    def routes_to_web(self, source_types: Sequence[str] | None) -> bool:
        return bool(source_types) and set(source_types) <= WEB_SOURCE_TYPES

    async def search(self, *, query: str, source_types: Sequence[str] | None,
                     date_from: date | None, limit: int) -> list[SearchHit]:
        lane = self._web if self.routes_to_web(source_types) else self._literature
        return await lane.search(query=query, source_types=source_types, date_from=date_from,
                                 limit=limit)

    # Everything else (full text, text caches, closing) belongs to the literature lane.
    def __getattr__(self, attribute: str):
        return getattr(self._literature, attribute)

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        return (*getattr(self._literature, "allowed_hosts", ()),
                *getattr(self._web, "allowed_hosts", ()))

    async def aclose(self) -> None:
        for lane in (self._literature, self._web):
            close = getattr(lane, "aclose", None)
            if close is not None:
                await close()
