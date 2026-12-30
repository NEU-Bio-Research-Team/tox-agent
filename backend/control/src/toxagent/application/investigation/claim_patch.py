"""A repair is a patch to the draft the model sent, not a second draft.

The release gate's repair used to hand the model its whole answer and ask for the
whole answer back. One unsupported claim among six therefore reopened every claim,
every citation and every evidence relation to be retyped, and any of them could
come back changed -- the dependency links between claims (``input_local_refs``) were
the commonest casualty, observed as "a difference claim needs exactly two
input_local_refs, got 0".

Here the model names only what it changes, by ``local_ref``, and the server applies
that to the draft **as the model sent it**. Three rules make this a repair and not a
second investigation:

* **Scope.** Only the claims the reviewer blocked, and the claims computed from them,
  may be edited. Every other claim, citation, evidence relation and the posture are the
  server's copy of what the model sent, untouched, so they cannot drift.
* **A repair only subtracts or narrows.** The two honest exits for an unsupported
  claim are to correct it to what its sources state or to remove it. A claim removed
  takes with it what was computed from it, and a recommendation or posture that rested
  on it loses that basis; each of those is reported, never silent.
* **Every blocked claim is addressed.** A blocked claim left as it was is not a repair.

The patched draft then goes through the same submission path as any draft, so the hard
validator, the evidence relations and the posture checks are not bypassed; this module
only builds the draft. It is pure: no I/O, so each rule is testable on its own.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ...domain.errors import Violation
from ...validation.answer.claim_resolver import PLACEHOLDER_PATTERN

#: What a revision may change on a claim. ``kind`` is not here: a claim that changes
#: what kind of statement it is, is a different claim, and the way to say that is to
#: remove this one.
REVISABLE_FIELDS: tuple[str, ...] = (
    "text", "observation_id", "field_path", "transform", "citation_ids", "evidence_spans",
)

#: The claim fields that make two versions of a claim the same claim to the reviewer.
_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "text", "observation_id", "field_path", "transform", "citation_ids", "evidence_spans",
)


@dataclass(frozen=True)
class PatchResult:
    """The patched draft, or why there is none.

    ``removed`` and ``revised`` are the claims the model touched; ``cascaded`` are claims
    the server removed because they were computed from a removed claim; ``dropped`` are
    recommendations or the posture that lost their basis. Every one is something the
    answer no longer says, so the caller reports them.
    """

    draft: dict[str, Any] | None
    violations: tuple[Violation, ...] = ()
    revised: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    cascaded: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.draft is not None and not self.violations


def computed_from(claims: Iterable[Mapping[str, Any]], refs: Iterable[str]) -> dict[str, list[str]]:
    """For each ref, the claims computed from it, directly or through another claim.

    Read from ``input_local_refs``: the references a derived claim was built on, which
    is exactly what a change to one of them invalidates (``dependencies.affected`` does
    the same walk for case claims across turns; this is the within-draft form).
    """
    claims = list(claims)
    users: dict[str, list[str]] = {}
    for claim in claims:
        for source in claim.get("input_local_refs") or ():
            users.setdefault(source, []).append(claim["local_ref"])
    out: dict[str, list[str]] = {}
    for ref in refs:
        seen: list[str] = []
        frontier = list(users.get(ref, ()))
        while frontier:
            current = frontier.pop(0)
            if current in seen or current == ref:
                continue
            seen.append(current)
            frontier.extend(users.get(current, ()))
        out[ref] = seen
    return out


def editable_refs(draft: Mapping[str, Any], blocking: Sequence[str]) -> set[str]:
    """The claims a repair may touch: the blocked ones and what is computed from them."""
    scope = set(blocking)
    for dependents in computed_from(draft.get("claims") or (), blocking).values():
        scope.update(dependents)
    return scope


def _violation(code: str, message: str, path: str = "edits") -> Violation:
    return Violation(code=code, message=message, path=path)


def apply_repair(
    draft: Mapping[str, Any],
    *,
    blocking: Sequence[str],
    edits: Sequence[Mapping[str, Any]],
    answer_markdown: str | None = None,
    limitations: Sequence[Mapping[str, Any]] | None = None,
) -> PatchResult:
    """Apply a repair to ``draft`` and return the patched draft, or the violations.

    ``blocking`` are the ``local_ref`` labels the reviewer blocked. ``edits`` are plain
    mappings: ``{"local_ref", "action": "revise"|"remove", <revisable fields>}``. The
    input draft is never mutated.
    """
    claims = [dict(c) for c in copy.deepcopy(list(draft.get("claims") or ()))]
    by_ref = {c["local_ref"]: c for c in claims}
    scope = editable_refs(draft, blocking)
    violations: list[Violation] = []

    seen: set[str] = set()
    removed: list[str] = []
    revised: list[str] = []
    for index, edit in enumerate(edits):
        ref = edit.get("local_ref")
        path = f"edits[{index}]"
        if ref not in by_ref:
            violations.append(_violation(
                "repair_unknown_claim",
                f"{ref!r} is not a claim of your answer; the claims are "
                f"{sorted(by_ref)}", path))
            continue
        if ref not in scope:
            violations.append(_violation(
                "repair_out_of_scope",
                f"{ref!r} was not blocked and is not computed from a blocked claim, so this "
                f"repair may not change it; the claims you may edit are {sorted(scope)}", path))
            continue
        if ref in seen:
            violations.append(_violation(
                "repair_claim_edited_twice", f"{ref!r} appears in more than one edit", path))
            continue
        seen.add(ref)
        action = edit.get("action")
        if action == "remove":
            removed.append(ref)
        elif action == "revise":
            changes = {k: edit[k] for k in REVISABLE_FIELDS if edit.get(k) is not None}
            if not changes:
                violations.append(_violation(
                    "repair_empty_revision",
                    f"revising {ref!r} changes nothing; give the corrected text, or remove it",
                    path))
                continue
            if "evidence_spans" in changes:
                changes["evidence_spans"] = [dict(span) for span in changes["evidence_spans"]]
            by_ref[ref].update(changes)
            revised.append(ref)
        else:
            violations.append(_violation(
                "repair_unknown_action", f"action must be 'revise' or 'remove', got {action!r}",
                path))

    unaddressed = sorted(set(blocking) - seen)
    if unaddressed:
        violations.append(_violation(
            "repair_blocking_unaddressed",
            f"the reviewer blocked {unaddressed} and this repair does not edit "
            "them: correct each to what its sources state, narrow it, or remove it"))

    # A removed claim takes what was computed from it: a difference with one input
    # gone is not a difference.
    cascade = computed_from(claims, removed)
    cascaded = sorted({d for deps in cascade.values() for d in deps} - set(removed))
    gone = set(removed) | set(cascaded)

    markdown = answer_markdown if answer_markdown is not None else draft.get("answer_markdown", "")
    named = sorted({m for m in PLACEHOLDER_PATTERN.findall(markdown) if m in gone})
    if named:
        violations.append(_violation(
            "repair_markdown_names_removed_claim",
            f"answer_markdown still has the placeholder(s) {named} of claims this repair "
            "removes" + (f" ({sorted(cascaded)} are removed with them, being computed from "
                         "them)" if cascaded else "")
            + "; send answer_markdown without them",
            "answer_markdown"))

    if violations:
        return PatchResult(draft=None, violations=tuple(violations))

    patched = {k: copy.deepcopy(v) for k, v in draft.items()}
    patched["claims"] = [c for c in claims if c["local_ref"] not in gone]
    patched["answer_markdown"] = markdown
    if limitations is not None:
        patched["limitations"] = [dict(item) for item in limitations]

    dropped: list[str] = []
    steps = []
    for number, step in enumerate(patched.get("recommended_next_steps") or ()):
        basis = list(step.get("basis_local_refs") or ())
        kept = [ref for ref in basis if ref not in gone]
        if basis and not kept:
            dropped.append(f"recommended_next_steps[{number}]")
            continue
        steps.append({**step, "basis_local_refs": kept})
    if "recommended_next_steps" in patched:
        patched["recommended_next_steps"] = steps

    posture = patched.get("development_posture")
    if posture:
        basis = list(posture.get("basis_local_refs") or ())
        contrary = list(posture.get("contrary_local_refs") or ())
        kept_basis = [ref for ref in basis if ref not in gone]
        if basis and not kept_basis:
            patched["development_posture"] = None
            dropped.append("development_posture")
        else:
            patched["development_posture"] = {
                **posture, "basis_local_refs": kept_basis,
                "contrary_local_refs": [ref for ref in contrary if ref not in gone],
            }

    return PatchResult(
        draft=patched, revised=tuple(revised), removed=tuple(removed),
        cascaded=tuple(cascaded), dropped=tuple(dropped),
    )


def claim_fingerprint(claim: Any, *, local_refs: Mapping[str, str]) -> tuple:
    """What the reviewer's verdict on a claim depends on, from the committed claim.

    ``local_refs`` maps this answer's claim ids to their ``local_ref`` labels, because the
    server issues new ids on every submission and ids cannot be compared across answers.
    """
    spans = tuple(sorted(tuple(span) for span in getattr(claim, "evidence_spans", ()) or ()))
    return (
        claim.text, claim.observation_id, claim.field_path, getattr(claim, "transform", None),
        tuple(sorted(claim.citation_ids)), spans,
        tuple(sorted(local_refs.get(cid, cid) for cid in claim.input_claim_ids)),
    )


def changed_claims(before: Any, after: Any) -> set[str] | None:
    """The ``local_ref`` of every claim in ``after`` the reviewer has not already judged.

    A claim is judged again when it is new, when anything its verdict rests on changed, or
    when it is computed from one that did. Everything else keeps its verdict. ``None`` when
    the claims cannot be matched by label (a claim without a ``local_ref``), so the caller
    reviews all of them rather than carry a verdict across a match it cannot make.
    """
    old_claims, new_claims = tuple(before.claims), tuple(after.claims)
    if any(not getattr(c, "local_ref", None) for c in (*old_claims, *new_claims)):
        return None
    old_labels = {c.claim_id: c.local_ref for c in old_claims}
    new_labels = {c.claim_id: c.local_ref for c in new_claims}
    old = {c.local_ref: claim_fingerprint(c, local_refs=old_labels) for c in old_claims}
    changed = {
        c.local_ref for c in new_claims
        if old.get(c.local_ref) != claim_fingerprint(c, local_refs=new_labels)
    }
    frontier = set(changed)
    while frontier:
        grown = {
            c.local_ref for c in new_claims
            if c.local_ref not in changed
            and any(new_labels.get(cid) in frontier for cid in c.input_claim_ids)
        }
        changed |= grown
        frontier = grown
    return changed


def carried_verdicts(
    first_verdicts: Iterable[Mapping[str, Any]], before: Any, after: Any, changed: set[str],
) -> list[dict[str, Any]]:
    """The reviewer's earlier verdicts for the claims this repair left alone, re-keyed to
    the repaired answer's claim ids. Only the reviewer's own verdicts are carried: what
    code decides is recomputed for the whole answer on every round."""
    old_ref = {c.claim_id: c.local_ref for c in before.claims}
    new_id = {c.local_ref: c.claim_id for c in after.claims}
    out: list[dict[str, Any]] = []
    for verdict in first_verdicts:
        if verdict.get("checked_by") != "reviewer":
            continue
        ref = old_ref.get(str(verdict.get("claim_id")))
        if ref is None or ref in changed or ref not in new_id:
            continue
        out.append({**verdict, "claim_id": new_id[ref], "carried_from": verdict.get("claim_id")})
    return out
