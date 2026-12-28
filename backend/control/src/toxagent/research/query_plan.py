"""A literature query the server builds from names it holds.

The model writes a free-text query ("sotalol hERG potassium channel blockade IC50 patch clamp").
Europe PMC ranks that over full texts, so the first page is mostly reviews that discuss the channel
and mention the drug only in the body; the relevance policy then rejects every one of them because
neither the title nor the abstract names the compound (live 2026-12-28, sotalol: 10 read, 0 citable).
The papers that report the numbers do name the drug in the abstract.

This builds the second query that asks for exactly that: the compound named in the title or abstract,
the endpoint's own vocabulary, and a value-bearing method. The names are the ones the server holds for
the molecule (the analysis snapshot and the compound resolver), never ones the model supplied, so a
query plan cannot be used to search for what the model expected to find.

Pure functions, no I/O.
"""
from __future__ import annotations

from typing import Final, Sequence

#: How each endpoint is named in the literature. An endpoint with no entry gets no plan.
ENDPOINT_TERMS: Final[dict[str, tuple[str, ...]]] = {
    "herg": ("hERG", "KCNH2", '"Kv11.1"', "IKr"),
}

#: What marks a paper that reports a measured value rather than discusses the topic.
VALUE_TERMS: Final[tuple[str, ...]] = ("IC50", '"patch clamp"', '"patch-clamp"')

#: A name is a word or phrase, not a structure or query syntax: anything with these in it (a SMILES
#: string, a quoted phrase, a field operator) is not put into a query.
_FORBIDDEN: Final = set('"\\()[]{}:*?^~<>|=/#@+;,&!%$')

MAX_NAMES: Final = 6
MIN_LENGTH: Final = 4
MAX_LENGTH: Final = 60


def _usable(name: str) -> str | None:
    cleaned = " ".join(str(name).split())
    if not (MIN_LENGTH <= len(cleaned) <= MAX_LENGTH):
        return None
    if any(ch in _FORBIDDEN for ch in cleaned):
        return None
    if not any(ch.isalpha() for ch in cleaned):
        return None
    return cleaned


def fielded_query(names: Sequence[str], endpoint: str | None) -> str | None:
    """The Europe PMC query for these names and this endpoint, or ``None`` when there is nothing to ask."""
    terms = ENDPOINT_TERMS.get(endpoint or "")
    if not terms:
        return None
    chosen: list[str] = []
    seen: set[str] = set()
    for name in names:
        cleaned = _usable(name)
        if cleaned is None or cleaned.casefold() in seen:
            continue
        seen.add(cleaned.casefold())
        chosen.append(cleaned)
        if len(chosen) == MAX_NAMES:
            break
    if not chosen:
        return None
    compound = " OR ".join(f'TITLE_ABS:"{name}"' for name in chosen)
    return f"({compound}) AND ({' OR '.join(terms)}) AND ({' OR '.join(VALUE_TERMS)})"
