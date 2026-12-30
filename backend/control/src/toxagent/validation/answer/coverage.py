"""Coverage between the prose and the claims that back it (plan section 9).

Two checks live here, both closing the same hole: a candidate whose
``answer_markdown`` reads as grounded and cited without its ``claims``/
``citation_ids`` actually saying so. Neither is caught elsewhere — the rest of
the validator only inspects ``claims``, never the prose a user actually reads.

* A number in the prose that looks like a predictor value (a decimal or a
  percentage) must equal some claim's ``rendered_value`` verbatim. An empty
  ``claims`` list is not, on its own, a violation anywhere else in this
  module; without this check ``"The hERG probability is 99.99%."`` with
  ``claims=[]`` passes validation outright.
* A raw hyperlink in the prose is rejected outright. This product has no
  sanctioned way for a model to embed a citation in text — evidence flows
  through ``claim.citation_ids`` and a resolved ``EvidenceRecord`` only — so a
  self-authored URL is fabricated provenance, not a shortcut around one.
"""
from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Iterable, Mapping

from ...domain.errors import Violation
from ...domain.evidence import EvidenceRecord
from .candidate_wire import ClaimCandidate

#: A probability/percentage-shaped number embedded in free text: a decimal
#: point or Vietnamese comma is required, or a trailing '%' — this is what
#: keeps plain prose integers ("2 lần", "bước 3", "candidate 1/2") from being
#: misread as an unclaimed prediction. Deliberately narrower than
#: ``numeric._CANONICAL_NUMBER``, which matches a whole, already-isolated
#: token; this instead has to find one embedded inside a sentence.
#:
#: Two exclusions keep *version strings* out. A report's provenance appendix is
#: required to name the predictor version and the renderer that produced the
#: document, so ``0.1.0.dev0`` and ``weasyprint-66.0`` are content that section
#: cannot be written without — and no claim will ever carry ``rendered_value ==
#: "0.1"``, so treating them as unclaimed predictions made a required section
#: impossible to write. A genuine bare probability there is still caught.
#:
#: - ``(?<![\w]-)`` — not the tail of a hyphenated identifier, so the ``66.0`` in
#:   ``weasyprint-66.0`` is part of a name rather than a measurement. A real
#:   negative number is unaffected: the ``-`` in ``" -0.5"`` has no word
#:   character before it.
#: - ``(?![.,]\d)`` — not one component of a dotted version, so ``0.1.0.dev0``
#:   yields nothing rather than yielding ``0.1``.
_NUMERIC_TOKEN = re.compile(
    r"(?<![\w.,])(?<![\w]-)-?\d+(?:[.,]\d+%?|%)(?![\w])(?![.,]\d)"
)

_MARKDOWN_LINK = re.compile(r"\[[^\]\n]*\]\(\s*\S+\s*\)")
_BARE_URL = re.compile(r"\bhttps?://\S+", re.IGNORECASE)


def faithful_rendering(token: str, value: float) -> bool:
    """Whether ``token`` is ``value`` written to the token's own precision.

    ``"0.800"`` renders 0.7999394536 faithfully, and so does ``"80%"``,
    ``"0,80"`` or the full ``"0.7999394536018372"`` a tool printed; ``"0.81"``
    does not. A token that rounds a non-zero value to zero is never faithful:
    "0%" for an inactive assay's 0.004 is exactly the reading
    ``numeric-11-inactive-assay-not-zero`` exists to refuse.
    """
    text = token.strip()
    percent = text.endswith("%")
    body = (text[:-1] if percent else text).replace(",", ".")
    try:
        written = Decimal(body)
        source = Decimal(repr(float(value)))
    except (InvalidOperation, ValueError):
        return False
    if percent:
        source *= 100
    if written == 0:
        return source == 0
    exponent = written.as_tuple().exponent
    quantum = Decimal(1).scaleb(exponent if isinstance(exponent, int) and exponent < 0 else 0)
    return any(
        source.quantize(quantum, rounding=mode) == written
        for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN)
    )


def cited_fact_values(
    evidence_ids: Iterable[str], evidence_by_id: Mapping[str, EvidenceRecord]
) -> tuple[float, ...]:
    """The numbers in the normalized facts of evidence a claim cites.

    A measured IC50 from ChEMBL lives in an evidence record's
    ``normalized_facts`` ("standard_value": "56.0"), not in an observation, so
    no claim can carry it as a ``rendered_value``. Before this, "IC50 56,0 nM"
    in the prose was refused as an unclaimed number and the model dropped the
    measurements from its answer altogether (live e2e, 2026-09-26). A number
    that faithfully renders a fact of a *cited* record is grounded by that
    citation; a record nobody cites grounds nothing.
    """
    values: list[float] = []
    for evidence_id in sorted(set(evidence_ids)):
        record = evidence_by_id.get(evidence_id)
        if record is None:
            continue
        for fact in (record.normalized_facts or {}).values():
            if isinstance(fact, bool):
                continue
            try:
                values.append(float(fact))
            except (TypeError, ValueError):
                continue
    return tuple(values)


def cited_source_names(
    evidence_ids: Iterable[str], evidence_by_id: Mapping[str, EvidenceRecord]
) -> tuple[str, ...]:
    """The titles of the records a claim cites.

    A title is a name, and a name can hold digits that are not measurements: a PubChem
    assay is titled "qHTS for Inhibitors of KCHN2 3.1: Wildtype", and a prose sentence that
    names that assay says "3.1". Refusing it as an unclaimed number cost a live repair its
    only correction (run 8520..., 2026-12-29)."""
    names: list[str] = []
    for evidence_id in sorted(set(evidence_ids)):
        record = evidence_by_id.get(evidence_id)
        if record is not None and record.title:
            names.append(record.title)
    return tuple(names)


_MARKDOWN_EMPHASIS = re.compile(r"[*_`]+")


def _fold(text: str) -> str:
    return " ".join(_MARKDOWN_EMPHASIS.sub("", text).casefold().split())


def part_of_a_name(text: str, start: int, end: int, names: Iterable[str]) -> bool:
    """Whether the number at ``text[start:end]`` is written as part of one of ``names``.

    The word beside it, with it, has to occur in a name verbatim: "KCHN2 3.1" or
    "3.1: Wildtype" in a cited record's title. A number alone never qualifies, so a
    probability written next to no name still has to come from a claim; and a name no
    claim cites grounds nothing."""
    folded = tuple(_fold(name) for name in names if name)
    if not folded:
        return False
    token = _fold(text[start:end])
    candidates: list[str] = []
    left = re.search(r"(\S*[^\W\d_]\S*)\s+$", text[:start])
    if left:
        candidates.append(f"{_fold(left.group(1))} {token}")
    right = re.match(r"([:;,]?\s*\S*[^\W\d_]\S*)", text[end:])
    if right:
        candidates.append(_fold(f"{text[start:end]}{right.group(1)}"))
    return any(candidate in name for candidate in candidates for name in folded)


#: Every number in a passage, integers included: a table cell is often a bare
#: integer ("14"), and the prose check above decides which prose tokens need
#: grounding at all.
_PASSAGE_NUMBER = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)?%?")


def passage_values(text: str) -> tuple[float, ...]:
    """The numbers a quoted passage contains, as values a prose token may
    faithfully render. "65%" is 0.65, which is what ``faithful_rendering``
    compares a percentage token against."""
    values: list[float] = []
    for match in _PASSAGE_NUMBER.finditer(text or ""):
        token = match.group(0)
        percent = token.endswith("%")
        body = (token[:-1] if percent else token).replace(",", ".")
        try:
            number = float(body)
        except ValueError:
            continue
        values.append(number / 100 if percent else number)
    return tuple(values)


def validate_markdown_numeric_coverage(
    answer_markdown: str, claims: tuple[ClaimCandidate, ...], *,
    claimed_values: Iterable[float] = (), source_names: Iterable[str] = (),
) -> list[Violation]:
    """``claimed_values`` are values a prose number may faithfully render
    rather than repeat verbatim: those of the draft's server-resolved claims
    (grounded-answer v2), where the server, not the model, renders each claim,
    and the facts of evidence the draft cites (``cited_fact_values``). Without
    them the rule is exact-string against each claim's ``rendered_value``.

    ``source_names`` are the titles of the records the draft cites
    (``cited_source_names``): a number written as part of one of them is a name, not
    a value (``part_of_a_name``)."""
    source_names = tuple(source_names)
    # "0,680" in Vietnamese prose is the claim's "0.680": the decimal mark is
    # the reader's, not a different number (live e2e, 2026-09-26).
    rendered_values = {
        claim.rendered_value.replace(",", ".") for claim in claims if claim.rendered_value
    }
    values = tuple(claimed_values)
    violations: list[Violation] = []
    seen: set[str] = set()
    for match in _NUMERIC_TOKEN.finditer(answer_markdown):
        token = match.group(0)
        if token.replace(",", ".") in rendered_values or token in seen:
            continue
        if any(faithful_rendering(token, value) for value in values):
            continue
        if part_of_a_name(answer_markdown, match.start(), match.end(), source_names):
            continue
        seen.add(token)
        violations.append(
            Violation(
                "unclaimed_numeric_value",
                f"{token!r} appears in answer_markdown but no claim's rendered_value equals it "
                "— every predictor-derived number in the prose must come from a claim, and a "
                "measured value must come from the facts of an evidence record a claim cites",
                path="answer_markdown",
                actual=token,
            )
        )
    return violations


def validate_no_uncited_links(answer_markdown: str) -> list[Violation]:
    if _MARKDOWN_LINK.search(answer_markdown) or _BARE_URL.search(answer_markdown):
        return [
            Violation(
                "raw_link_in_answer_markdown",
                "answer_markdown contains a hyperlink; citations must go through a claim's "
                "citation_ids and a resolved evidence record, never a link written into the prose",
                path="answer_markdown",
            )
        ]
    return []
