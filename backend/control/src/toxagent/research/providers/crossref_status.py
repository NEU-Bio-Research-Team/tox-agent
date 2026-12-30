"""Has a paper been corrected, flagged or retracted?  (M3, U22)

Crossref records the notices publishers deposit (and Retraction Watch's) as works
that *update* a DOI. This asks for the notices that name one DOI and reports the
worst standing found. Three things it will not do:

* it will not read "no notice found" as "no problem": notices are incomplete, and
  the state is worded so;
* it will not read an outage as an answer: ``unavailable`` is its own state and a
  later call asks again;
* it will not send anything but the DOI -- a public identifier, never a structure,
  a name or a question.

Off unless ``TOXAGENT_SOURCE_STATUS_ENABLED`` is set: a new outward channel is
opened by a person, not by shipping the code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from ...domain.errors import EvidenceUnavailable

STATES = ("retracted", "partially_retracted", "expression_of_concern", "corrected",
          "no_notice_found", "unavailable")
_TYPE_TO_STATE = {
    "retraction": "retracted", "withdrawal": "retracted", "removal": "retracted",
    "partial_retraction": "partially_retracted",
    "expression_of_concern": "expression_of_concern",
    "correction": "corrected", "corrigendum": "corrected", "erratum": "corrected",
    "addendum": "corrected", "clarification": "corrected",
}
#: Worst first: the state reported is the first of these that any notice has.
_SEVERITY = ("retracted", "partially_retracted", "expression_of_concern", "corrected")
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")


@dataclass(frozen=True, slots=True)
class SourceStatus:
    doi: str
    state: str
    notices: tuple[dict[str, Any], ...]
    checked_at: str
    via: str = "crossref"

    def to_dict(self) -> dict[str, Any]:
        return {"doi": self.doi, "state": self.state, "notices": [dict(n) for n in self.notices],
                "checked_at": self.checked_at, "via": self.via}


def _date(raw: Any) -> str | None:
    try:
        parts = raw["date-parts"][0]
        return "-".join(f"{int(p):02d}" if i else str(int(p)) for i, p in enumerate(parts))
    except (KeyError, IndexError, TypeError, ValueError):
        return None


class CrossrefStatusProvider:
    def __init__(self, *, base_url: str = "https://api.crossref.org", contact: str = "",
                 timeout_s: float = 15.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers = {"accept": "application/json",
                   "user-agent": f"toxagent-source-status{f' (mailto:{contact})' if contact else ''}"}
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                         transport=transport, headers=headers, follow_redirects=False)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check(self, doi: str) -> SourceStatus:
        doi = (doi or "").strip().lower().removeprefix("https://doi.org/")
        if not _DOI.match(doi):
            raise ValueError("not a DOI")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            response = await self._client.get(
                "/works", params={"filter": f"updates:{doi}", "rows": 20,
                                  "select": "DOI,update-to,type,issued"})
        except (httpx.TimeoutException, httpx.TransportError):
            return SourceStatus(doi, "unavailable", (), now)
        if response.status_code >= 400:
            return SourceStatus(doi, "unavailable", (), now)
        try:
            items = (response.json().get("message") or {}).get("items") or []
        except ValueError:
            return SourceStatus(doi, "unavailable", (), now)
        notices: list[dict[str, Any]] = []
        for item in items:
            for update in item.get("update-to") or ():
                if str(update.get("DOI", "")).lower() != doi:
                    continue
                state = _TYPE_TO_STATE.get(str(update.get("type", "")).lower())
                if state is None:
                    continue
                notices.append({"type": update.get("type"), "state": state,
                                "notice_doi": item.get("DOI"), "date": _date(update.get("updated")),
                                "source": update.get("source") or "publisher"})
        worst = next((s for s in _SEVERITY if any(n["state"] == s for n in notices)), "no_notice_found")
        return SourceStatus(doi, worst, tuple(notices), now)


async def check_or_raise(provider: CrossrefStatusProvider | None, doi: str) -> SourceStatus:
    if provider is None:
        raise EvidenceUnavailable("the source-status check is not enabled on this deployment")
    return await provider.check(doi)
