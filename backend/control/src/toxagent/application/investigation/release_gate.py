"""Whether a reviewed answer may be released, and what a repair cost it.

Today the reviewer runs after the answer is accepted and only records
verdicts: "the answer stands and the run proceeds". The design asks for the
semantic check to happen *before* release, with one bounded repair -- an
unsupported claim has to be corrected, narrowed or removed.

This module is that decision, as a pure function, so the rule is testable on
its own and the harness wiring that calls it is a separate, smaller change.

Two things are decided here, and the second is why the first is safe:

**Release.** A ``not_supported`` verdict blocks: the claim says something its
sources do not. A ``partially_supported`` verdict is recorded and does **not**
block (1ea0dbf, for latency: see ``BLOCKING_VERDICTS``); the repair it used to
buy was narrowing a claim to the scope its sources carry, and a claim that
overstates its scope is the specific error this project calls out, so whether
that trade is right is a policy question, not a settled one. ``cannot_judge``
does not block -- the reviewer has no read tool and was given
a bundle, so it usually means the bundle was not enough, which is a fact about
the review and not about the claim.

**What the repair cost.** A system can pass any support check by deleting
every claim. Factual precision goes up, the answer stops being useful, and the
final pass rate alone cannot tell the difference. So a repair is measured:
what was removed, what was narrowed, what was added, and whether a required
limitation was lost on the way. A repair that only deletes is reported as
such.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ...domain.decision_state import CLAIM_VERDICTS
from ...domain.errors import Violation
from ...domain.run_result import BLOCKING_VERDICTS_BY_POLICY

#: Verdicts that stop an answer being released as written, under the legacy gate and
#: ``strict-reviewed-v1``. ``partially_supported`` does not (latency: it bought a full
#: repair turn plus a second review, ~60 s, for a claim whose scope was only too
#: wide). The verdict is still recorded in the release's reviews, so a reader can see
#: which claims were only partly supported; it simply does not trigger a repair.
#: This set is what the study protocol ran under: do not widen it. The public policy,
#: ``strict-reviewed-v2``, blocks on ``partially_supported`` too; see
#: ``blocking_verdicts_for``.
BLOCKING_VERDICTS: frozenset[str] = BLOCKING_VERDICTS_BY_POLICY["strict-reviewed-v1"]


def blocking_verdicts_for(policy: str | None) -> frozenset[str]:
    """The verdicts that block under ``policy``; the legacy gate's set for any
    policy that declares none (``legacy``, ``hard-only-v1``)."""
    return BLOCKING_VERDICTS_BY_POLICY.get(policy or "", BLOCKING_VERDICTS)


#: What the model is asked to do about each blocking verdict. An unsupported
#: claim has three honest exits and this names them, so "say it more
#: confidently" is not among the options.
_REMEDIES: dict[str, str] = {
    "not_supported": (
        "its sources do not state this: correct it to what they do state, or remove it"
    ),
    "partially_supported": (
        "its sources state this for a narrower or different scope: narrow the claim "
        "to that scope, or remove it"
    ),
}


@dataclass(frozen=True)
class ReleaseDecision:
    release: bool
    violations: tuple[Violation, ...] = ()
    blocking_claim_ids: tuple[str, ...] = ()
    counts: Mapping[str, int] = field(default_factory=dict)
    #: Set when the review could not be used as a gate at all, e.g. no
    #: verdicts arrived. The answer is released and the reason is recorded --
    #: a missing reviewer must not silently become a passing review.
    ungated_reason: str | None = None


def release_decision(
    reviews: Sequence[Mapping[str, Any]],
    *,
    reviewed_claim_ids: Sequence[str],
    blocks: frozenset[str] = BLOCKING_VERDICTS,
) -> ReleaseDecision:
    """Whether this answer may be released as written.

    ``reviews`` are the reviewer's verdicts; ``reviewed_claim_ids`` is what the
    server put under review. A verdict for a claim that was not under review
    is ignored rather than trusted, and a claim under review with no verdict
    leaves the review incomplete -- which is recorded, not treated as support.
    So is a verdict outside the reviewer's vocabulary: it is not a verdict, and
    it is counted as no verdict rather than let through as one that did not block.
    ``blocks`` is the policy's set of verdicts that stop a release.
    """
    expected = list(reviewed_claim_ids)
    if not expected:
        return ReleaseDecision(
            release=True, ungated_reason="the answer makes no reviewable claim"
        )
    by_claim = {
        str(item.get("claim_id")): item
        for item in reviews
        if str(item.get("claim_id")) in set(expected)
    }
    if not by_claim:
        return ReleaseDecision(
            release=True, ungated_reason="the reviewer returned no usable verdict"
        )

    counts: dict[str, int] = {}
    violations: list[Violation] = []
    blocking: list[str] = []
    for claim_id in expected:
        item = by_claim.get(claim_id)
        if item is None:
            counts["no_verdict"] = counts.get("no_verdict", 0) + 1
            continue
        verdict = str(item.get("verdict") or "")
        if verdict not in CLAIM_VERDICTS:
            counts["no_verdict"] = counts.get("no_verdict", 0) + 1
            continue
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict not in blocks:
            continue
        blocking.append(claim_id)
        reason = str(item.get("reason") or "").strip()
        violations.append(
            Violation(
                code=f"claim_{verdict}",
                message=(
                    f"the reviewer judged this claim {verdict.replace('_', ' ')}: "
                    f"{_REMEDIES[verdict]}"
                    + (f" Reviewer's reason: {reason}" if reason else "")
                ),
                path=f"claims[{claim_id}]",
            )
        )
    return ReleaseDecision(
        release=not violations,
        violations=tuple(violations),
        blocking_claim_ids=tuple(blocking),
        counts=counts,
    )


def _claim_texts(answer: Any) -> dict[str, str]:
    """Claims by their lineage key. The server issues a new claim_id on every
    submission, so comparing ids reports an unchanged claim as one removed and
    one added; the draft's own ``local_ref`` survives a repair, and is used
    whenever the claim has one."""
    return {
        (getattr(c, "local_ref", None) or c.claim_id): c.text
        for c in getattr(answer, "claims", ())
    }


def submitted_draft_for(answer_id: str, drafts: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The draft the model sent that became ``answer_id``, exactly as it sent it.

    This is what a repair should be shown. The committed answer is the server's
    rendering of that draft: ``{{herg_p}}`` has become ``0,141361385584``, so a
    repair shown the rendering copies twelve-digit numbers into its prose by
    hand -- the very thing the answer format forbids, and the commonest reason
    a draft is refused -- and the links the draft carried between claims are
    gone. The draft as sent still has the placeholders, the links, the
    evidence relations and the development posture. ``None`` when no such
    draft was recorded, and the caller falls back to ``repair_answer_view``.
    """
    for draft in drafts:
        if draft.get("answer_id") != answer_id or draft.get("outcome") == "rejected":
            continue
        payload = draft.get("payload")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                continue
        if isinstance(payload, Mapping) and payload.get("answer_markdown"):
            return dict(payload)
    return None


#: The claim fields a repair turn is shown when the submitted draft is not on
#: record. They are the draft's own field names, because the repair has to hand
#: the whole answer back as a draft.
_REPAIR_CLAIM_KEYS = ("local_ref", "kind", "text", "observation_id", "field_path",
                      "transform", "citation_ids", "evidence_spans")


def repair_answer_view(answer: Any) -> dict[str, Any]:
    """The committed answer, in the draft's own shape, for a repair whose
    submitted draft is not on record (``submitted_draft_for`` is preferred).

    A repair is one more draft, so its view has to carry everything the draft
    schema requires of the claims it keeps. The server issues new claim ids on
    every submission, which is why the links between claims -- a difference
    claim's inputs, a recommendation's basis -- are shown as the draft's own
    ``local_ref`` labels. Without them a repair that keeps a difference claim
    has nothing to put in ``input_local_refs`` and the hard validator refuses
    the draft (observed: ``a difference claim needs exactly two
    input_local_refs, got 0``).
    """
    claims = tuple(getattr(answer, "claims", ()))
    label = {c.claim_id: (getattr(c, "local_ref", None) or c.claim_id) for c in claims}

    def labels(claim_ids: Sequence[str]) -> list[str]:
        return [label.get(claim_id, claim_id) for claim_id in claim_ids]

    claim_views: list[dict[str, Any]] = []
    for claim in claims:
        view = {k: v for k, v in claim.to_dict().items() if k in _REPAIR_CLAIM_KEYS}
        if getattr(claim, "input_claim_ids", ()):
            view["input_local_refs"] = labels(claim.input_claim_ids)
        claim_views.append(view)
    return {
        "answer_markdown": answer.answer_markdown,
        "claims": claim_views,
        "limitations": [limitation.to_dict() for limitation in answer.limitations],
        "recommended_next_steps": [
            {"text": step.text, "basis_local_refs": labels(step.basis_claim_ids)}
            for step in getattr(answer, "recommended_next_steps", ())
        ],
    }


def scoped_repair_brief(
    draft: Mapping[str, Any],
    *,
    blocking: Sequence[Mapping[str, Any]],
    sources: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """What a claim-scoped repair is shown: the refused claims in full, the rest briefly.

    ``draft`` is the answer as the model sent it. ``blocking`` is one entry per refused
    claim (``local_ref``, ``review``). ``sources`` are what the reviewer was shown for a
    claim, keyed by ``local_ref``. A claim that was not refused appears as its label, kind
    and text only -- enough to see what the prose rests on, not enough to retype it -- so the
    repair's prompt grows with what is wrong with the answer, not with how long the answer is.
    """
    from . import claim_patch

    claims = list(draft.get("claims") or ())
    refused = [b["local_ref"] for b in blocking]
    dependents = claim_patch.computed_from(claims, refused)
    by_ref = {c["local_ref"]: c for c in claims}
    blocked_view: list[dict[str, Any]] = []
    for item in blocking:
        ref = item["local_ref"]
        claim = by_ref.get(ref) or {}
        cites = {k: claim[k] for k in ("observation_id", "field_path", "transform",
                                       "citation_ids", "evidence_spans")
                 if claim.get(k) not in (None, [], "identity")}
        entry: dict[str, Any] = {
            "local_ref": ref, "kind": claim.get("kind"), "text": claim.get("text"),
            "cites": cites, "review": item.get("review"),
        }
        if sources and sources.get(ref):
            entry["sources_the_reviewer_saw"] = list(sources[ref])
        if dependents.get(ref):
            entry["computed_from_it"] = dependents[ref]
        blocked_view.append(entry)
    kept = []
    for claim in claims:
        if claim["local_ref"] in refused:
            continue
        view = {k: claim[k] for k in ("local_ref", "kind", "text") if k in claim}
        if claim.get("input_local_refs"):
            view["computed_from"] = list(claim["input_local_refs"])
        kept.append(view)
    return {
        "blocking": blocked_view,
        "kept": kept,
        "answer_markdown": draft.get("answer_markdown"),
        "limitations": [item.get("code") for item in draft.get("limitations") or ()],
    }


def _limitation_codes(answer: Any) -> set[str]:
    codes: set[str] = set()
    for limitation in getattr(answer, "limitations", ()):
        code = getattr(limitation, "code", None) or getattr(limitation, "kind", None)
        codes.add(str(getattr(code, "value", code)))
    return {c for c in codes if c and c != "None"}


@dataclass(frozen=True)
class RepairEffect:
    """What one repair turn did to the answer, beyond whether it passed.

    Reported alongside the pass rate because a repair that only removes claims
    raises claim precision and lowers how much of the required information
    survived, and the pass rate alone shows the first and hides the second.
    """

    claims_before: int
    claims_after: int
    #: Lineage keys: a claim's local_ref where it has one, else its claim_id.
    removed_claim_ids: tuple[str, ...]
    added_claim_ids: tuple[str, ...]
    reworded_claim_ids: tuple[str, ...]
    limitations_before: int
    limitations_after: int
    lost_limitation_codes: tuple[str, ...]
    relations_before: int
    relations_after: int

    @property
    def removal_only(self) -> bool:
        """Nothing was added and nothing reworded: the repair only deleted."""
        return bool(self.removed_claim_ids) and not (
            self.added_claim_ids or self.reworded_claim_ids
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claims_before": self.claims_before,
            "claims_after": self.claims_after,
            "removed_claim_ids": list(self.removed_claim_ids),
            "added_claim_ids": list(self.added_claim_ids),
            "reworded_claim_ids": list(self.reworded_claim_ids),
            "limitations_before": self.limitations_before,
            "limitations_after": self.limitations_after,
            "lost_limitation_codes": list(self.lost_limitation_codes),
            "relations_before": self.relations_before,
            "relations_after": self.relations_after,
            "removal_only": self.removal_only,
        }


def repair_effect(
    before: Any,
    after: Any,
    *,
    relations_before: int = 0,
    relations_after: int = 0,
) -> RepairEffect:
    """Compare the answer before a repair with the answer after it."""
    old, new = _claim_texts(before), _claim_texts(after)
    old_limitations, new_limitations = _limitation_codes(before), _limitation_codes(after)
    return RepairEffect(
        claims_before=len(old),
        claims_after=len(new),
        removed_claim_ids=tuple(sorted(set(old) - set(new))),
        added_claim_ids=tuple(sorted(set(new) - set(old))),
        reworded_claim_ids=tuple(
            sorted(cid for cid in set(old) & set(new) if old[cid] != new[cid])
        ),
        limitations_before=len(old_limitations),
        limitations_after=len(new_limitations),
        lost_limitation_codes=tuple(sorted(old_limitations - new_limitations)),
        relations_before=relations_before,
        relations_after=relations_after,
    )
