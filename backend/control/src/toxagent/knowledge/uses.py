"""May this passage be used for this statement?  (the third decision)

``assess_use`` is the one function that answers, so the tool, the reviewer's
bundle and a test all read the same rule. It is deliberately small: a passage's
kind decides, the pack may only narrow, and nothing but a direct measurement of
the subject reaches a verdict-shaped statement.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .model import ClaimType, Passage, PassageKind, VERDICT_CLAIMS
from .packs import effective_forbidden


@dataclass(frozen=True, slots=True)
class UseVerdict:
    allowed: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {"allowed": self.allowed, "reason": self.reason}


def _assess(
    kind: PassageKind, allowed: frozenset[ClaimType], forbidden: frozenset[ClaimType],
    about_subject: str | None, claim: ClaimType, subject: str | None,
) -> UseVerdict:
    if claim in forbidden:
        if claim in VERDICT_CLAIMS and kind is not PassageKind.DIRECT_MEASUREMENT:
            return UseVerdict(False, f"a {kind.value.replace('_', ' ')} passage cannot "
                                     "support a statement about this subject's measured value or "
                                     "about the verdict")
        return UseVerdict(False, "the pack forbids this use of the passage")
    if claim not in allowed:
        return UseVerdict(False, f"a {kind.value.replace('_', ' ')} passage supports "
                                 f"{sorted(c.value for c in allowed)}, not {claim.value}")
    if kind in (PassageKind.DIRECT_MEASUREMENT, PassageKind.SAME_SUBJECT_CONTEXT):
        if subject is None or about_subject != subject:
            return UseVerdict(False, "the passage is about another subject")
    return UseVerdict(True, "allowed")


def assess_use(passage: Passage, claim: ClaimType, *, subject: str | None = None) -> UseVerdict:
    """Whether a statement of type ``claim`` may rest on ``passage`` about ``subject``."""
    return _assess(passage.kind, frozenset(passage.allowed_claims), effective_forbidden(passage),
                   passage.about_subject, claim, subject)


def assess_record_use(knowledge: Mapping[str, Any], claim: ClaimType, *,
                      subject: str | None = None) -> UseVerdict:
    """The same rule, read from the ``knowledge`` block a stored record carries (``kind``,
    ``allowed_claims``, ``forbidden_claims``, ``about_subject``), for the places that hold the
    record of a session and not the pack: the answer gate, the brief and the reviewer's bundle.
    A block that cannot be read is not allowed to support anything."""
    try:
        kind = PassageKind(knowledge.get("kind"))
        allowed = frozenset(ClaimType(c) for c in knowledge.get("allowed_claims") or ())
        forbidden = frozenset(ClaimType(c) for c in knowledge.get("forbidden_claims") or ())
    except ValueError:
        return UseVerdict(False, "the record does not say what it may be used for")
    return _assess(kind, allowed, forbidden, knowledge.get("about_subject"), claim, subject)
