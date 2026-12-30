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

A second plan serves the other kind of question, the one that names no compound: "firefly luciferase
inhibitors that cause false positives in reporter assays". Europe PMC's default order puts the newest paper
that contains every word first, so for a method or an assay principle the first page is recent and beside
the point (measured 2026-12-30: the paper was in the first ten for 1 of 20 such questions). ``principle_query``
asks for the few most specific words in the title or abstract, most cited first.

Pure functions, no I/O.
"""
from __future__ import annotations

import re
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


#: Words that carry no topic. ``and``/``or``/``not`` are also Europe PMC operators and must never be
#: passed on as words.
STOPWORDS: Final = frozenset(
    "a an the of to in on for and or not that this these those is are was were be been how why what which "
    "when can could do does did with without from by as at it its into than then so such about via using "
    "use used cause causes make makes look after before between over under near".split())

#: What marks a query the agent wrote in Europe PMC's own syntax; such a query is passed on as written.
#: Operators count only in capitals: "hERG channels and arrhythmia" is a sentence, not a Boolean query.
_SYNTAX: Final = re.compile(r'["():\[\]]|\b(?:AND|OR|NOT)\b|(?i:sort_(?:cited|date):)')
_WORD: Final = re.compile(r"[A-Za-z][A-Za-z0-9\-]*")

def _is_code(word: str) -> bool:
    return any(c.isupper() for c in word[1:]) or any(c.isdigit() for c in word)


PRINCIPLE_WORDS: Final = 4
PRINCIPLE_MIN_WORDS: Final = 2


def _content_words(text: str) -> list[str]:
    if not text or _SYNTAX.search(text):
        return []
    seen: set[str] = set()
    words: list[str] = []
    for word in _WORD.findall(text):
        lowered = word.lower()
        if len(word) < 3 or lowered in STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        words.append(word)
    return words


def topic_query(text: str) -> str | None:
    """A second chance for a long, plain topic query that returned no abstracts.

    Keep the leading concept (often shorter than the qualifiers), require it
    in the title/abstract with at least one qualifier. Replaces, never adds to,
    the second Europe PMC request. Never derive terms from the session.
    """
    words = _content_words(text)
    if len(words) <= PRINCIPLE_WORDS or not text.isascii():
        return None
    lead, *others = [f'"{w}"' if "-" in w else w for w in words[:6]]
    return f"TITLE_ABS:({lead} AND ({' OR '.join(others)})) sort_cited:y"


def principle_query(text: str) -> str | None:
    """The Europe PMC query for a plain-text question about a method or principle, or ``None``.

    The ``PRINCIPLE_WORDS`` longest content words (a rough stand-in for the most specific), all required
    in the title or abstract, most cited first. ``None`` when the text is already in Europe PMC syntax or
    holds too few words to ask a narrower question than the one asked.
    """
    words = _content_words(text)
    if len(words) < PRINCIPLE_MIN_WORDS:
        return None
    # Acronyms and codes (hERG, QSAR, Tox21) are short and the most specific words a question has;
    # after them, the longer a word the more likely it is a topic word rather than a connective.
    ranked = sorted(words, key=lambda w: (not _is_code(w), -len(w)))[:PRINCIPLE_WORDS]
    chosen = [w for w in words if w in ranked]
    terms = " AND ".join(f'"{w}"' if "-" in w else w for w in chosen)
    return f"TITLE_ABS:({terms}) sort_cited:y"


def ranked_first(ranked: Sequence, own: Sequence, cap: int) -> list:
    """What the ranked query found, then what the model's own query found that it did not, up to ``cap``
    (never fewer than the ranked ones). Records are told apart by ``provider_record_id``."""
    seen = {hit.provider_record_id for hit in ranked}
    merged = [*ranked, *(hit for hit in own if hit.provider_record_id not in seen)]
    return merged[:max(cap, len(ranked))]
