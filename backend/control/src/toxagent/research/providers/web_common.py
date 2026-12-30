"""What the controlled web lanes (Tavily, SearXNG) share.

A web page is a candidate, never a measurement: it is typed from its host, trimmed to an excerpt, and
kept only when its host is one the deployment named. The identifier a page can honestly carry is
worked out here too, so that a web hit for a paper the literature index also returned is the same
source and is counted once.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Sequence
from urllib.parse import urlparse

from ...domain.evidence import SourceIdentifier, SourceType

#: Source types a web page can honestly claim to be.
WEB_SOURCE_TYPES = frozenset({"other", "regulatory", "vendor_documentation"})
REGULATORY_HOSTS = ("epa.gov", "fda.gov", "oecd.org", "efsa.europa.eu", "ema.europa.eu", "nih.gov")
MAX_EXCERPT_CHARS = 2_000


def host_allowed(url: str, domains: Sequence[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def source_type_for(url: str) -> SourceType:
    host = (urlparse(url).hostname or "").lower()
    return SourceType.REGULATORY if any(host == d or host.endswith("." + d)
                                         for d in REGULATORY_HOSTS) else SourceType.OTHER


def parse_published(raw: Any) -> date | None:
    if not isinstance(raw, str):
        return None
    for parse in (date.fromisoformat, lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).date()):
        try:
            return parse(raw[:25] if "T" in raw else raw[:10])
        except ValueError:
            continue
    return None


_PMID_PAGE = re.compile(r"^(?:pubmed\.ncbi\.nlm\.nih\.gov/|europepmc\.org/(?:article/MED/|abstract/MED/))(\d{1,9})/?$")
_PMC_PAGE = re.compile(r"^(?:www\.ncbi\.nlm\.nih\.gov/pmc/articles/|pmc\.ncbi\.nlm\.nih\.gov/articles/|"
                       r"europepmc\.org/(?:article/PMC/|articles/))(PMC\d{4,9})/?")


def identifier_for(url: str) -> SourceIdentifier:
    """The identifier a page's own address states, else the address itself.

    Only an address that *is* a paper's page names the paper: a PubMed or Europe PMC page of a PMID,
    a PMC page of a PMCID. Anything else is identified by its URL and nothing more is claimed.
    """
    parsed = urlparse(url)
    where = f"{(parsed.hostname or '').lower()}{parsed.path}"
    found = _PMID_PAGE.match(where)
    if found:
        return SourceIdentifier(pmid=found.group(1), other=f"url:{url}")
    found = _PMC_PAGE.match(where)
    if found:
        return SourceIdentifier(pmcid=found.group(1).upper(), other=f"url:{url}")
    return SourceIdentifier(other=f"url:{url}")
