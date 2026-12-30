"""The repair turn's input: edits to named claims, not a second answer.

A reviewer blocked some claims of an answer. The repair is told which, and why, and
sends back only what it changes, by ``local_ref``. The server applies the edits to the
draft the model first sent (``application/investigation/claim_patch.py``), so every
claim, citation and evidence relation the model did not touch is exactly what it was.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .candidate_wire import LimitationCandidate
from .draft_wire import EvidenceSpanV2


class _Wire(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimEditV1(_Wire):
    local_ref: str = Field(
        description="The local_ref of a claim listed under 'blocking' (or one computed from it)."
    )
    action: Literal["revise", "remove"] = Field(
        description=(
            "'revise' corrects or narrows the claim to what its sources state; 'remove' "
            "deletes it, together with every claim computed from it."
        )
    )
    text: str | None = Field(
        default=None, min_length=1, max_length=2000,
        description=(
            "revise only: the corrected claim, saying no more than its sources state and "
            "no more confidently than they do."
        ),
    )
    observation_id: str | None = Field(
        default=None,
        description="revise only: cite a different observation, when the claim belongs to another.",
    )
    field_path: str | None = Field(
        default=None, description="revise only: the field path in observation_id the value is read from."
    )
    transform: str | None = Field(
        default=None, description="revise only: how the cited value is rendered (as in a draft)."
    )
    citation_ids: list[str] | None = Field(
        default=None,
        description=(
            "revise only: the evidence records the claim cites, replacing its current list. "
            "Send the whole list you want, not only what you add."
        ),
    )
    evidence_spans: list[EvidenceSpanV2] | None = Field(
        default=None,
        description=(
            "revise only: the passages the claim quotes, replacing its current list. Each is "
            "an evidence_id in citation_ids and a locator read_evidence_text returned."
        ),
    )

    @model_validator(mode="after")
    def _a_removal_carries_nothing_else(self) -> "ClaimEditV1":
        extras = [
            name for name in ("text", "observation_id", "field_path", "transform",
                              "citation_ids", "evidence_spans")
            if getattr(self, name) is not None
        ]
        if self.action == "remove" and extras:
            raise ValueError(
                f"a 'remove' edit deletes the claim and carries no {extras}; "
                "to change a claim, use 'revise'"
            )
        if self.action == "revise" and not extras:
            raise ValueError(
                "a 'revise' edit must change something: the text, or what the claim cites"
            )
        return self


class AnswerRepairV1(_Wire):
    edits: list[ClaimEditV1] = Field(
        min_length=1, max_length=32,
        description="One edit for each blocked claim, and for any claim computed from one you remove.",
    )
    answer_markdown: str | None = Field(
        default=None, min_length=1, max_length=20_000,
        description=(
            "The answer text, when it has to change: required if a removed claim still has its "
            "{{local_ref}} placeholder in it, or if a sentence of the prose restates a claim you "
            "corrected. Keep the {{local_ref}} placeholder of every claim that stays. Omit it "
            "to keep the answer text as it was."
        ),
    )
    limitations: list[LimitationCandidate] | None = Field(
        default=None, max_length=16,
        description=(
            "Only when the repaired claims owe a different set of limitations (for instance after "
            "citing another observation): the complete list, replacing the current one. Omit it "
            "to keep the limitations as they were."
        ),
    )
