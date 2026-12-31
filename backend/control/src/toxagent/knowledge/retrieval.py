"""Two retrievals, by purpose -- not one top-k for every question.

*About the subject* looks only at passages that name the subject, by exact
identity, and never ranks a similar-looking one in its place. *About the
principle* looks at the passages that explain an assay, a method or a model,
and does not require them to mention the subject: a good paper on the limits of
an assay is exactly the one that never names the compound. The two are separate
calls with separate receipts; an empty first call never closes the second.

Ranking is BM25 over the passages in scope and nothing else: no network, no
learned model, no embedding service. A passage is scored on its source's title as well as its own text
(the words that name a document are the ones a question uses), and the five that come back hold at most
``per_work`` passages of any one document, filled from the whole ranking: a question about a topic should
meet more than the one guidance document that has two hundred pages of it. Reading one document in depth
is not a search and is not capped. A dense layer is a documented extension
that the data policy has to open first (the query would leave the machine), and
it is kept only if it finds passages this does not on a held-out set.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

from . import glossary
from .tasks import is_definition, task_of, topic_key
from .model import Pack, Passage, PassageKind, Source
from .packs import effective_forbidden

RANKING_VERSION = "bm25-knowledge-2"
K1, B = 1.2, 0.75
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = frozenset("a an and are as at be by for from in is it of on or that the this to was were with".split())


class Purpose(str, Enum):
    #: Passages that name the subject, by exact identity.
    ABOUT_SUBJECT = "about_subject"
    #: Passages that explain an assay, a method, a model or an expected failure,
    #: whether or not they name the subject.
    PRINCIPLE = "principle"


_KINDS = {
    Purpose.ABOUT_SUBJECT: frozenset({PassageKind.DIRECT_MEASUREMENT, PassageKind.SAME_SUBJECT_CONTEXT}),
    Purpose.PRINCIPLE: frozenset({PassageKind.GENERAL_PRINCIPLE, PassageKind.MODEL_DOCUMENTATION}),
}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(glossary.fold(text)) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True, slots=True)
class Hit:
    passage: Passage
    source: Source | None
    pack_id: str
    pack_version: str
    approved: bool
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"passage_id": self.passage.passage_id, "pack_id": self.pack_id,
                "pack_version": self.pack_version, "pack_approved": self.approved,
                "score": round(self.score, 4), "source_ref": self.passage.source_ref,
                "title": self.source.title if self.source else "",
                "locator": self.passage.locator, "kind": self.passage.kind.value,
                "scope_note": self.passage.scope_note,
                "allowed_claims": [c.value for c in self.passage.allowed_claims],
                "forbidden_claims": sorted(c.value for c in effective_forbidden(self.passage)),
                "text": self.passage.text}


@dataclass(frozen=True, slots=True)
class Retrieval:
    """What was asked, of what, and what came back -- including nothing."""

    purpose: Purpose
    query: str
    terms: tuple[str, ...]
    subject: str | None
    hits: tuple[Hit, ...]
    #: Each pack looked at, with how many of its passages were in scope.
    searched: tuple[dict[str, Any], ...]
    #: Why there are no hits, in the server's words; ``None`` when there are.
    empty_reason: str | None = None
    ranking_version: str = RANKING_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {"purpose": self.purpose.value, "query": self.query, "terms": list(self.terms),
                "subject_scoped": self.subject is not None, "ranking": self.ranking_version,
                "searched": [dict(s) for s in self.searched],
                "hits": [h.to_dict() for h in self.hits], "empty_reason": self.empty_reason}


def _bm25(docs: Sequence[list[str]], query: Sequence[str]) -> list[float]:
    if not docs:
        return []
    n = len(docs)
    avg = (sum(len(d) for d in docs) / n) or 1.0
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        counts, length, score = Counter(d), len(d), 0.0
        for term in set(query):
            if term not in counts:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            tf = counts[term]
            score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avg))
        scores.append(score)
    return scores


#: The most places any one document may take of a page of results.
PER_WORK = 2


def _in_force(source: Source | None, as_of: str | None) -> bool:
    """A source is kept for a day unless its edition is *known* not to cover it. An edition whose dates
    were never verified is kept and said to be unverified: a missing date is not a reason to drop the only
    text there is, nor to present it as the text in force."""
    if as_of is None or source is None or source.version is None:
        return True
    return source.version.covers(as_of) is not False


def _work_of(source: Source | None, passage: Passage) -> str:
    """What counts as one document when places are shared: its DOI, else its PMID, else its source."""
    if source is not None:
        return source.doi or source.pmid or source.source_ref
    return passage.source_ref


def retrieve(
    packs: Iterable[Pack], purpose: Purpose, query: str, *,
    subject: str | Sequence[str] | None = None, limit: int = 5, topics: Sequence[str] = (),
    per_work: int | None = PER_WORK, as_of: str | None = None,
) -> Retrieval:
    """The passages in scope for ``purpose`` that best match ``query``.

    ``subject`` is the subject's identity key, or every key it is known by (a
    structure key and the names the server holds); a passage is about the
    subject when its ``about_subject`` is exactly one of them.
    """
    subjects = frozenset([subject] if isinstance(subject, str) else (subject or ()))
    subject = next(iter(sorted(subjects)), None)
    expanded = glossary.expand(query)
    terms = tuple(dict.fromkeys(tokens(expanded)))
    kinds = _KINDS[purpose]
    wanted = frozenset(topic_key(t) for t in topics)
    # Only when *every* topic names a task: a question that also names another topic is not a request
    # for the task's definition, and zero-score definitions must not outrank what matches.
    names_a_task = bool(topics) and all(task_of(t) for t in topics)
    pool: list[tuple[Pack, Passage]] = []
    searched: list[dict[str, Any]] = []
    for pack in packs:
        in_scope = [p for p in pack.passages if p.kind in kinds
                    and (purpose is Purpose.PRINCIPLE or (bool(subjects) and p.about_subject in subjects))
                    and (not wanted or wanted & {topic_key(t) for t in p.topics})
                    and _in_force(pack.source(p.source_ref), as_of)]
        searched.append({"pack_id": pack.manifest.pack_id, "version": pack.manifest.version,
                         "approved": pack.manifest.approval.approved,
                         "passages_in_scope": len(in_scope)})
        pool.extend((pack, p) for p in in_scope)

    if purpose is Purpose.ABOUT_SUBJECT and not subjects:
        return Retrieval(purpose, query, terms, None, (), tuple(searched),
                         "no subject is bound, so there is nothing to look up about it")
    if not pool:
        reason = ("no pack holds a record about this subject" if purpose is Purpose.ABOUT_SUBJECT
                  else "no pack holds a passage of this kind" + (" on these topics" if topics else ""))
        return Retrieval(purpose, query, terms, subject, (), tuple(searched), reason)

    def _title(pack: Pack, passage: Passage) -> str:
        source = pack.source(passage.source_ref)
        return source.title if source is not None else ""

    docs = [tokens(f"{_title(pack, p)} {p.text} {' '.join(p.topics)} {p.scope_note}") for pack, p in pool]
    # For the subject there is nothing to rank away from: every in-scope passage
    # names it, so a query that matches none is still reported, unranked.
    scores = _bm25(docs, terms) if terms else [0.0] * len(pool)
    # Asked about a task by name, the source's own description of the assay comes before anything a
    # curator wrote about it, whatever the question's wording: a definition is looked up, not guessed.
    def _rank(i: int) -> tuple[int, float, str]:
        definition = names_a_task and is_definition(pool[i][1].locator)
        return (0 if definition else 1, -scores[i], pool[i][1].passage_id)

    order = sorted(range(len(pool)), key=_rank)
    ranked = [i for i in order if scores[i] > 0 or purpose is Purpose.ABOUT_SUBJECT
              or (names_a_task and is_definition(pool[i][1].locator))]
    if per_work and purpose is Purpose.PRINCIPLE:
        taken: Counter[str] = Counter()
        keep = []
        for i in ranked:
            work = _work_of(pool[i][0].source(pool[i][1].source_ref), pool[i][1])
            if taken[work] >= per_work:
                continue
            taken[work] += 1
            keep.append(i)
            if len(keep) == limit:
                break
    else:
        keep = ranked[:limit]
    hits = tuple(
        Hit(passage=pool[i][1], source=pool[i][0].source(pool[i][1].source_ref),
            pack_id=pool[i][0].manifest.pack_id, pack_version=pool[i][0].manifest.version,
            approved=pool[i][0].manifest.approval.approved, score=scores[i])
        for i in keep)
    reason = None if hits else "passages of this kind exist, but none matches the question's terms"
    return Retrieval(purpose, query, terms, subject, hits, tuple(searched), reason)
