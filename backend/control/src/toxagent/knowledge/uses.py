"""May this passage be used for this statement?  (the third decision)

``assess_use`` is the one function that answers, so the tool, the reviewer's
bundle and a test all read the same rule. It is deliberately small: a passage's
kind decides, the pack may only narrow, and nothing but a direct measurement of
the subject reaches a verdict-shaped statement.
"""
from __future__ import annotations

from dataclasses import dataclass

from .model import ClaimType, Passage, PassageKind, VERDICT_CLAIMS
from .packs import effective_forbidden


@dataclass(frozen=True, slots=True)
class UseVerdict:
    allowed: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {"allowed": self.allowed, "reason": self.reason}


def assess_use(passage: Passage, claim: ClaimType, *, subject: str | None = None) -> UseVerdict:
    """Whether a statement of type ``claim`` may rest on ``passage`` about ``subject``."""
    if claim in effective_forbidden(passage):
        if claim in VERDICT_CLAIMS and passage.kind is not PassageKind.DIRECT_MEASUREMENT:
            return UseVerdict(False, f"a {passage.kind.value.replace('_', ' ')} passage cannot "
                                     "support a statement about this subject's measured value or "
                                     "about the verdict")
        return UseVerdict(False, "the pack forbids this use of the passage")
    if claim not in passage.allowed_claims:
        return UseVerdict(False, f"a {passage.kind.value.replace('_', ' ')} passage supports "
                                 f"{sorted(c.value for c in passage.allowed_claims)}, not {claim.value}")
    if passage.kind in (PassageKind.DIRECT_MEASUREMENT, PassageKind.SAME_SUBJECT_CONTEXT):
        if subject is None or passage.about_subject != subject:
            return UseVerdict(False, "the passage is about another subject")
    return UseVerdict(True, "allowed")
