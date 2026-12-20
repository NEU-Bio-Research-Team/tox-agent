"""The closed set of case operations, and ``apply`` / ``replay`` over them."""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from .model import (
    CONCLUSION_PROPOSED,
    CONCLUSION_RELEASED,
    MAX_ACTIONS,
    MAX_CONTEXT,
    MAX_EVIDENCE,
    MAX_HYPOTHESES,
    MAX_NEXT_TESTS,
    MAX_TEXT,
    MAX_UNCERTAINTIES,
    REF_KIND,
    Action,
    ActionDecision,
    Actor,
    CaseStatus,
    CaseUpdate,
    Conclusion,
    ConclusionLine,
    ContextItem,
    DataScope,
    Directness,
    EvidenceEntry,
    Hypothesis,
    HypothesisKind,
    HypothesisStatus,
    InvalidCaseUpdate,
    NextTest,
    RunRecord,
    ScientificCaseV1,
    Severity,
    SourceClass,
    Stance,
    Uncertainty,
    MAX_DERIVED_CLAIMS,
    UncertaintyKind,
    _values,
)
from ..investigation_gap import Gap
from .dependencies import (
    CLAIM_PROPOSED,
    DerivedClaim,
    Justification,
    apply_change,
    introduced_cycles,
)
from .values import VALUE_REF_SCHEME, VerificationStatus


def _text(payload: Mapping[str, Any], key: str, *, required: bool = True,
          limit: int = MAX_TEXT) -> str:
    value = payload.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise InvalidCaseUpdate(f"{key} is required")
        return ""
    if not isinstance(value, str):
        raise InvalidCaseUpdate(f"{key} must be text")
    value = value.strip()
    if len(value) > limit:
        raise InvalidCaseUpdate(f"{key} exceeds {limit} characters")
    return value


def _choice(payload: Mapping[str, Any], key: str, enum: type[Enum], default: str | None = None) -> str:
    value = payload.get(key, default)
    allowed = _values(enum)
    if value not in allowed:
        raise InvalidCaseUpdate(f"{key} must be one of {allowed}; got {value!r}")
    return value


def _texts(payload: Mapping[str, Any], key: str, *, limit: int = 8) -> tuple[str, ...]:
    raw = payload.get(key) or ()
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise InvalidCaseUpdate(f"{key} must be a list of text")
    if len(raw) > limit:
        raise InvalidCaseUpdate(f"{key} holds at most {limit} items")
    out: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise InvalidCaseUpdate(f"{key}[{index}] must be non-empty text")
        if len(item) > MAX_TEXT:
            raise InvalidCaseUpdate(f"{key}[{index}] exceeds {MAX_TEXT} characters")
        out.append(item.strip())
    return tuple(out)


def _known_ids(case: ScientificCaseV1, raw: Any, *, kind: str, key: str) -> tuple[str, ...]:
    ids = tuple(dict.fromkeys(raw or ()))
    known = {
        "hypothesis": {h.id for h in case.hypotheses},
        "evidence": {e.id for e in case.evidence},
        "uncertainty": {u.id for u in case.uncertainties},
    }[kind]
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise InvalidCaseUpdate(
            f"{key} names {kind} ids this case does not have: {unknown}; known: {sorted(known)}"
        )
    return ids


def _next_local_id(prefix: str, existing: Iterable[str]) -> str:
    highest = 0
    for value in existing:
        if value.startswith(prefix) and value[len(prefix):].isdigit():
            highest = max(highest, int(value[len(prefix):]))
    return f"{prefix}{highest + 1}"


def parse_ref(ref: str) -> tuple[str, str]:
    kind, sep, identifier = str(ref).partition(":")
    if not sep or not identifier:
        raise InvalidCaseUpdate(f"source_ref must look like 'kind:id'; got {ref!r}")
    return kind, identifier


#: The EvidenceScope axes (domain/evidence_relation.py) and the two keys the
#: ledger accepted before them. A relation's scope reaches the ledger axis for
#: axis: collapsing target, assay or unit away is how "both say hERG" turns
#: into a false contradiction one turn later.
SCOPE_KEYS: frozenset[str] = frozenset({
    "endpoint", "species", "dose", "use_context", "ligand_id", "target_id", "target_variant",
    "target_sequence_sha256", "assay_type", "readout", "unit", "comparator",
    "experimental_context", "assay", "compound",
})


def _scope(payload: Mapping[str, Any]) -> dict[str, str]:
    raw = payload.get("scope") or {}
    if not isinstance(raw, Mapping):
        raise InvalidCaseUpdate("scope must be an object")
    unknown = sorted(set(raw) - SCOPE_KEYS)
    if unknown:
        raise InvalidCaseUpdate(f"scope keys must be among {sorted(SCOPE_KEYS)}; got {unknown}")
    return {k: str(v)[:200] for k, v in raw.items() if v not in (None, "")}


def _spans(payload: Mapping[str, Any]) -> tuple[str, ...]:
    raw = payload.get("spans") or ()
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise InvalidCaseUpdate("spans must be a list of passage locators")
    if len(raw) > 16:
        raise InvalidCaseUpdate("an entry names at most 16 spans")
    out: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip() or len(item) > 120:
            raise InvalidCaseUpdate(f"spans[{index}] must be a passage locator")
        if item.strip() not in out:
            out.append(item.strip())
    return tuple(out)


def _provenance(payload: Mapping[str, Any], actor: str) -> dict[str, str]:
    raw = payload.get("provenance") or {}
    if not isinstance(raw, Mapping):
        raise InvalidCaseUpdate("provenance must be an object")
    if raw and actor != Actor.SERVER.value:
        # Where a source came from is the server's record, not a claim.
        raise InvalidCaseUpdate("only the server records an entry's provenance")
    return {str(k)[:60]: str(v)[:200] for k, v in raw.items() if v not in (None, "")}


def _open(case: ScientificCaseV1 | None, u: CaseUpdate) -> ScientificCaseV1:
    if case is not None:
        raise InvalidCaseUpdate("the case is already open")
    p = u.payload
    return ScientificCaseV1(
        id=str(p["case_id"]), session_id=str(p["session_id"]), subject_key=str(p["subject_key"]),
        question=_text(p, "question", required=False, limit=2000),
        decision_context=_text(p, "decision_context", required=False),
        subject_refs=tuple(dict.fromkeys(p.get("subject_refs") or ())),
        requester=_text(p, "requester", required=False, limit=200),
        data_scope=DataScope(**p["data_scope"]) if p.get("data_scope") else DataScope(),
        subject=dict(p.get("subject") or {}),
        created_at=u.at,
    )


def _set_question(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    return replace(
        case, question=_text(u.payload, "question", limit=2000),
        decision_context=_text(u.payload, "decision_context", required=False)
        or case.decision_context,
    )


def _set_scope(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    allowed = u.payload.get("external_search")
    if not isinstance(allowed, bool):
        raise InvalidCaseUpdate("external_search must be true or false")
    reason = _text(u.payload, "reason", required=not allowed, limit=500)
    scope = DataScope(external_search=allowed, reason=reason, run_id=u.run_id)
    if scope == case.data_scope:
        return case
    return replace(case, data_scope=scope)


#: What a context item may be scoped to (#46/US4): the axes an activity or
#: toxicity measurement is compared on. Anything else is refused, not kept
#: as a free-form tag nobody checks.
CONTEXT_SCOPE_AXES = ("target_id", "variant", "experimental_context", "assay", "species",
                      "endpoint")


def _context_scope(payload: Mapping[str, Any]) -> dict[str, str] | None:
    scope = payload.get("scope")
    if scope in (None, {}):
        return None
    if not isinstance(scope, Mapping):
        raise InvalidCaseUpdate("scope must be an object")
    unknown = sorted(set(scope) - set(CONTEXT_SCOPE_AXES))
    if unknown:
        raise InvalidCaseUpdate(f"scope axes {unknown} are not among {list(CONTEXT_SCOPE_AXES)}")
    return {axis: _text(scope, axis, limit=120) for axis in sorted(scope)}


def verification_for(u: CaseUpdate) -> str | None:
    """The stated verification status, if the actor may state it (#61).

    ``sme_verified`` is the status the study's gold is built on, so a run
    cannot award it to its own input: only an update the researcher made may
    carry it. A caller that asks for it is refused with the reason, rather
    than silently downgraded, so the refusal is visible in the run.

    Today ``add_context`` is the researcher's operation alone (``_OPS``), so
    this is the second lock rather than the first. It is here because the
    first one is an allowlist about *who may add context*, and this is a rule
    about *what standing a value may claim* -- if that allowlist ever widens
    to the server, the rule still holds.
    """
    stated = u.payload.get("verification")
    if stated in (None, ""):
        return None
    status = _choice(u.payload, "verification", VerificationStatus)
    if status == VerificationStatus.SME_VERIFIED.value and u.actor != Actor.USER.value:
        raise InvalidCaseUpdate(
            "verification 'sme_verified' may only be set by the researcher; a value this "
            "run supplied is 'user_asserted' or 'source_backed'"
        )
    return status


def _add_context(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.context) >= MAX_CONTEXT:
        raise InvalidCaseUpdate(f"a case holds at most {MAX_CONTEXT} context items")
    key = _text(u.payload, "key", limit=120)
    item = ContextItem(
        id=_next_local_id("c", (c.id for c in case.context)),
        key=key, value=_text(u.payload, "value"),
        note=_text(u.payload, "note", required=False), actor=u.actor, run_id=u.run_id,
        unit=_text(u.payload, "unit", required=False, limit=40) or None,
        source=_text(u.payload, "source", required=False, limit=120) or None,
        scope=_context_scope(u.payload),
        verification=verification_for(u),
    )
    superseded = tuple(c for c in case.context if c.key == key)
    case = replace(case, context=case.context + (item,))
    if not superseded or not case.derived_claims:
        return case
    # §5.3: correcting a value marks what was computed from it, here, rather
    # than in a caller that might forget. The ref of the version just
    # superseded is what the claims cite -- the new version is cited by
    # nothing yet.
    stale = f"{VALUE_REF_SCHEME}:{key}@v{len(superseded)}"
    return replace(case, derived_claims=apply_change(case.derived_claims, (stale,)))


def _record_derived_claim(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    """Record a derived claim, or add a justification to one that exists (#60).

    Adding a second justification to a claim is how §5.3's "claim còn một
    justification khác hợp lệ" case comes about, so it is the same operation
    rather than a second one: a run that reaches an existing claim another way
    says so, and the claim stops depending on one premise alone.
    """
    statement = _text(u.payload, "statement", limit=MAX_TEXT)
    rule = _text(u.payload, "rule", limit=120)
    inputs = _texts(u.payload, "inputs", limit=16)
    if not inputs:
        raise InvalidCaseUpdate(
            "a derived claim needs its inputs: the refs it was computed from, so a change "
            "to one of them can find it"
        )
    assumptions = _texts(u.payload, "assumptions", limit=8)
    existing = next((c for c in case.derived_claims
                     if c.statement.casefold() == statement.casefold()), None)
    if existing is None and len(case.derived_claims) >= MAX_DERIVED_CLAIMS:
        raise InvalidCaseUpdate(f"a case holds at most {MAX_DERIVED_CLAIMS} derived claims")

    def _justification(owner: DerivedClaim | None) -> Justification:
        return Justification(
            id=_next_local_id("j", (j.id for j in (owner.justifications if owner else ()))),
            rule=rule, inputs=inputs, assumptions=assumptions,
        )

    if existing is not None:
        if any(j.rule == rule and j.inputs == inputs for j in existing.justifications):
            return case  # an idempotent repeat
        updated = replace(existing,
                          justifications=existing.justifications + (_justification(existing),))
        return replace(case, derived_claims=tuple(
            updated if c.id == existing.id else c for c in case.derived_claims))

    claim = DerivedClaim(
        id=_next_local_id("dc", (c.id for c in case.derived_claims)),
        statement=statement, justifications=(_justification(None),),
        status=CLAIM_PROPOSED, actor=u.actor, run_id=u.run_id,
    )
    return replace(case, derived_claims=case.derived_claims + (claim,))


def _reassess_claims(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    """Mark what a change outside the case's own values reaches (#60).

    A corrected researcher value marks its own downstream in ``_add_context``.
    This is for the other premises: a re-run predictor snapshot, an evidence
    record withdrawn, an assumption the researcher no longer accepts.
    """
    changed = _texts(u.payload, "changed", limit=16)
    if not changed:
        raise InvalidCaseUpdate("reassess_claims needs the refs that changed")
    note = _text(u.payload, "note", required=False, limit=MAX_TEXT)
    return replace(case, derived_claims=apply_change(case.derived_claims, changed, note=note))


def _add_hypothesis(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.hypotheses) >= MAX_HYPOTHESES:
        raise InvalidCaseUpdate(
            f"a case holds at most {MAX_HYPOTHESES} hypotheses; revise or refute one instead"
        )
    statement = _text(u.payload, "statement", limit=500)
    if any(h.statement.casefold() == statement.casefold() for h in case.hypotheses):
        raise InvalidCaseUpdate("this hypothesis is already in the case")
    hypothesis = Hypothesis(
        id=_next_local_id("h", (h.id for h in case.hypotheses)), statement=statement,
        kind=_choice(u.payload, "kind", HypothesisKind),
        refutation_condition=_text(u.payload, "refutation_condition", limit=500),
        actor=u.actor, run_id=u.run_id,
    )
    return replace(case, hypotheses=case.hypotheses + (hypothesis,))


def _revise_hypothesis(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    target = _known_ids(case, [u.payload.get("hypothesis_id")], kind="hypothesis",
                        key="hypothesis_id")[0]
    status = _choice(u.payload, "status", HypothesisStatus)
    reason = _text(u.payload, "reason", limit=500)
    needed = {
        HypothesisStatus.SUPPORTED.value: Stance.SUPPORTS.value,
        HypothesisStatus.REFUTED.value: Stance.CONTRADICTS.value,
        HypothesisStatus.WEAKENED.value: Stance.CONTRADICTS.value,
    }.get(status)
    if needed and not case.evidence_for(target, needed):
        raise InvalidCaseUpdate(
            f"{target} cannot become {status} without a ledger entry that {needed} it; "
            "record_evidence first, or say why it is unresolvable"
        )
    hypotheses = tuple(
        replace(h, status=status, status_reason=reason, status_run_id=u.run_id)
        if h.id == target else h
        for h in case.hypotheses
    )
    return replace(case, hypotheses=hypotheses)


def _record_evidence(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.evidence) >= MAX_EVIDENCE:
        raise InvalidCaseUpdate(f"a case holds at most {MAX_EVIDENCE} evidence entries")
    p = u.payload
    source_class = _choice(p, "source_class", SourceClass)
    source_ref = _text(p, "source_ref", limit=120)
    kind, identifier = parse_ref(source_ref)
    if kind != REF_KIND[source_class]:
        raise InvalidCaseUpdate(
            f"a {source_class} entry cites a '{REF_KIND[source_class]}:' ref, not '{kind}:'"
        )
    if kind == "context" and identifier not in {c.id for c in case.context}:
        raise InvalidCaseUpdate(f"this case has no context item {identifier!r}")
    hypothesis_ids = _known_ids(case, p.get("hypothesis_ids"), kind="hypothesis",
                                key="hypothesis_ids")
    stance = _choice(p, "stance", Stance)
    if stance in (Stance.SUPPORTS.value, Stance.CONTRADICTS.value) and not hypothesis_ids:
        raise InvalidCaseUpdate(f"an entry that {stance} something names the hypothesis_ids it bears on")
    entry = EvidenceEntry(
        id=_next_local_id("e", (e.id for e in case.evidence)), claim=_text(p, "claim"),
        source_class=source_class, source_ref=f"{kind}:{identifier}", stance=stance,
        directness=_choice(p, "directness", Directness, Directness.NOT_ASSESSED.value),
        hypothesis_ids=hypothesis_ids, locator=_text(p, "locator", required=False, limit=300) or None,
        scope=_scope(p), actor=u.actor, run_id=u.run_id, spans=_spans(p),
        provenance=_provenance(p, u.actor),
    )
    duplicate = next((
        e for e in case.evidence
        if (e.source_ref, e.claim.casefold(), e.stance, e.hypothesis_ids)
        == (entry.source_ref, entry.claim.casefold(), entry.stance, entry.hypothesis_ids)
    ), None)
    if duplicate is not None:
        return case  # idempotent: the same entry recorded twice is one entry
    return replace(case, evidence=case.evidence + (entry,))


def _record_uncertainty(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.uncertainties) >= MAX_UNCERTAINTIES:
        raise InvalidCaseUpdate(f"a case holds at most {MAX_UNCERTAINTIES} uncertainties")
    p = u.payload
    item = Uncertainty(
        id=_next_local_id("u", (x.id for x in case.uncertainties)),
        kind=_choice(p, "kind", UncertaintyKind), description=_text(p, "description"),
        severity=_choice(p, "severity", Severity, Severity.MEDIUM.value),
        hypothesis_ids=_known_ids(case, p.get("hypothesis_ids"), kind="hypothesis",
                                  key="hypothesis_ids"),
        actor=u.actor, run_id=u.run_id,
    )
    if any((x.kind, x.description.casefold()) == (item.kind, item.description.casefold())
           and x.status == "open" for x in case.uncertainties):
        return case
    return replace(case, uncertainties=case.uncertainties + (item,))


def _resolve_uncertainty(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    target = _known_ids(case, [u.payload.get("uncertainty_id")], kind="uncertainty",
                        key="uncertainty_id")[0]
    resolution = _text(u.payload, "resolution")
    refs = _known_ids(case, u.payload.get("evidence_ids"), kind="evidence", key="evidence_ids")
    items = tuple(
        replace(x, status="resolved", resolution=resolution, resolving_refs=refs)
        if x.id == target else x
        for x in case.uncertainties
    )
    return replace(case, uncertainties=items)


def _gap_for(payload: Mapping[str, Any]) -> str:
    """The gap an action says it addresses (#70, §6.2).

    Refused rather than coerced when it is not one of the seven: a run that
    invents a gap name has not said which gap it is closing, and letting the
    string through would put free text in a field a benchmark groups by.
    """
    stated = payload.get("gap")
    if stated in (None, ""):
        return ""
    return _choice(payload, "gap", Gap)


def _record_action(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.actions) >= MAX_ACTIONS:
        return case  # the log is bounded; the run's tool calls remain the full record
    p = u.payload
    action = Action(
        id=_next_local_id("a", (a.id for a in case.actions)),
        action=_text(p, "action", limit=120), purpose=_text(p, "purpose", limit=500),
        decision=_choice(p, "decision", ActionDecision, ActionDecision.CONTINUE.value),
        outcome=_text(p, "outcome", required=False, limit=500),
        hypothesis_ids=_known_ids(case, p.get("hypothesis_ids"), kind="hypothesis",
                                  key="hypothesis_ids"),
        actor=u.actor, run_id=u.run_id,
        gap=_gap_for(p),
    )
    return replace(case, actions=case.actions + (action,))


def _propose_next_test(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    if len(case.next_tests) >= MAX_NEXT_TESTS:
        raise InvalidCaseUpdate(f"a case holds at most {MAX_NEXT_TESTS} proposed tests")
    p = u.payload
    discriminates = _known_ids(case, p.get("discriminates"), kind="hypothesis", key="discriminates")
    if not discriminates:
        raise InvalidCaseUpdate(
            "a proposed test names the hypotheses its result would discriminate between"
        )
    test = NextTest(
        id=_next_local_id("t", (t.id for t in case.next_tests)), test=_text(p, "test", limit=500),
        rationale=_text(p, "rationale"), discriminates=discriminates,
        expected_readouts=_texts(p, "expected_readouts", limit=6), actor=u.actor, run_id=u.run_id,
    )
    return replace(case, next_tests=case.next_tests + (test,))


def _set_conclusion(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    p = u.payload
    raw_lines = p.get("can_say") or ()
    if not isinstance(raw_lines, (list, tuple)) or len(raw_lines) > 8:
        raise InvalidCaseUpdate("can_say is a list of at most 8 lines")
    lines: list[ConclusionLine] = []
    for index, raw in enumerate(raw_lines):
        if not isinstance(raw, Mapping):
            raise InvalidCaseUpdate(f"can_say[{index}] must be an object with text and evidence_ids")
        evidence_ids = _known_ids(case, raw.get("evidence_ids"), kind="evidence",
                                  key=f"can_say[{index}].evidence_ids")
        if not evidence_ids:
            raise InvalidCaseUpdate(
                f"can_say[{index}] names no evidence; a line the case cannot trace to its "
                "ledger belongs in cannot_say or is a hypothesis"
            )
        lines.append(ConclusionLine(text=_text(raw, "text"), evidence_ids=evidence_ids))
    status = p.get("status", CONCLUSION_RELEASED)
    if status not in (CONCLUSION_PROPOSED, CONCLUSION_RELEASED):
        raise InvalidCaseUpdate(f"a conclusion is proposed or released; got {status!r}")
    conclusion = Conclusion(
        can_say=tuple(lines), cannot_say=_texts(p, "cannot_say"),
        what_would_change=_texts(p, "what_would_change"),
        approver=_text(p, "approver", required=False, limit=200), run_id=u.run_id,
        status=status,
    )
    if status == CONCLUSION_PROPOSED:
        # Keep what was last trusted beside the proposal (#47).
        kept = (
            case.conclusion if case.conclusion.status == CONCLUSION_RELEASED
            and (case.conclusion.can_say or case.conclusion.cannot_say)
            else case.released_conclusion
        )
        return replace(case, conclusion=conclusion, released_conclusion=kept)
    return replace(case, conclusion=conclusion, released_conclusion=None)


def _promote_conclusion(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    """#47: the run's answer was published, so the conclusion it proposed
    becomes the case's. A conclusion another run proposed is not touched."""
    run_id = _run_id(u)
    if case.conclusion.status != CONCLUSION_PROPOSED or case.conclusion.run_id != run_id:
        return case
    return replace(case, conclusion=replace(case.conclusion, status=CONCLUSION_RELEASED),
                   released_conclusion=None)


def _run_id(u: CaseUpdate) -> str:
    run_id = u.run_id or u.payload.get("run_id")
    if not run_id:
        raise InvalidCaseUpdate(f"{u.op} needs the run it is about")
    return str(run_id)


def _attach_run(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    run_id = _run_id(u)
    if any(r.run_id == run_id for r in case.runs):
        return case
    binding = u.payload.get("binding") or {}
    if not isinstance(binding, Mapping):
        raise InvalidCaseUpdate("binding must be an object")
    record = RunRecord(run_id=run_id, goal=_text(u.payload, "goal", required=False, limit=2000),
                       binding=dict(binding))
    return replace(case, runs=case.runs + (record,))


def _finish_run(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    run_id = _run_id(u)
    current = next((r for r in case.runs if r.run_id == run_id), None)
    if current is not None and (
        current.stop_reason, current.answer_id, dict(current.usage), current.disposition
    ) == (u.payload.get("stop_reason"), u.payload.get("answer_id"),
          dict(u.payload.get("usage") or {}), u.payload.get("disposition")):
        return case  # the same ending recorded twice is one ending
    runs = tuple(
        replace(r, stop_reason=u.payload.get("stop_reason"), answer_id=u.payload.get("answer_id"),
                usage=dict(u.payload.get("usage") or {}),
                disposition=u.payload.get("disposition"))
        if r.run_id == run_id else r
        for r in case.runs
    )
    return replace(case, runs=runs)


def _close(case: ScientificCaseV1, u: CaseUpdate) -> ScientificCaseV1:
    return replace(case, status=CaseStatus.CLOSED.value)


_OPS = {
    "set_question": (_set_question, {Actor.MODEL, Actor.USER}),
    #: Only the researcher widens or narrows what the case may reach.
    "set_scope": (_set_scope, {Actor.USER}),
    "add_context": (_add_context, {Actor.USER}),
    #: #60. The server's, like the calculation itself: §9.1 has a derived
    #: numeric claim checked by an approved calculation over cited inputs, so
    #: the component that performed the calculation is the one that records
    #: what it was computed from. Opening this to the investigator means
    #: giving `update_scientific_case` the op and the prompt guidance for it,
    #: which is #69/#70's work, not a wider actor set here.
    "record_derived_claim": (_record_derived_claim, {Actor.SERVER}),
    #: Marking what a change reaches is the server's: it is a consequence of
    #: a premise moving, not a judgement a run gets to make about its own work.
    "reassess_claims": (_reassess_claims, {Actor.SERVER}),
    "add_hypothesis": (_add_hypothesis, {Actor.MODEL, Actor.USER}),
    "revise_hypothesis": (_revise_hypothesis, {Actor.MODEL, Actor.USER}),
    "record_evidence": (_record_evidence, {Actor.MODEL, Actor.USER, Actor.SERVER}),
    "record_uncertainty": (_record_uncertainty, {Actor.MODEL, Actor.USER, Actor.SERVER}),
    "resolve_uncertainty": (_resolve_uncertainty, {Actor.MODEL, Actor.USER}),
    "record_action": (_record_action, {Actor.MODEL, Actor.SERVER}),
    "propose_next_test": (_propose_next_test, {Actor.MODEL, Actor.USER}),
    "set_conclusion": (_set_conclusion, {Actor.MODEL}),
    "promote_conclusion": (_promote_conclusion, {Actor.SERVER}),
    "attach_run": (_attach_run, {Actor.SERVER}),
    "finish_run": (_finish_run, {Actor.SERVER}),
    "close": (_close, {Actor.USER, Actor.SERVER}),
}


#: The operations a model may send through update_scientific_case.
MODEL_OPS = tuple(sorted(op for op, (_, actors) in _OPS.items() if Actor.MODEL in actors))


def apply(case: ScientificCaseV1 | None, update: CaseUpdate, *,
          historical: bool = False) -> ScientificCaseV1:
    """Apply one update. Returns ``case`` itself when the update is a no-op
    (an idempotent repeat), so a caller can skip writing it.

    A newly submitted update that would make derived claims depend on each other in a
    cycle is refused (#60). ``historical=True`` is for rebuilding a case from a log that
    was already accepted: it is not re-judged, so a log written before this refusal
    existed still replays, and its cycles are still found by ``cycles``."""
    if update.op == "open":
        opened = _open(case, update)
        return replace(opened, revision=1, updated_at=update.at)
    if case is None:
        raise InvalidCaseUpdate("the case is not open")
    try:
        transition, actors = _OPS[update.op]
    except KeyError:
        raise InvalidCaseUpdate(f"unknown operation {update.op!r}; one of {sorted(_OPS)}") from None
    if update.actor not in {a.value for a in actors}:
        raise InvalidCaseUpdate(f"{update.op} cannot be performed by the {update.actor}")
    if case.status == CaseStatus.CLOSED.value and update.op not in ("finish_run",):
        raise InvalidCaseUpdate("the case is closed")
    updated = transition(case, update)
    if updated is case:
        return case
    if not historical and update.op == "record_derived_claim":
        closed = introduced_cycles(case.derived_claims, updated.derived_claims)
        if closed:
            raise InvalidCaseUpdate(
                "this would make a claim depend on itself: "
                + "; ".join(" -> ".join(path) for path in closed)
                + ". Cite what the claim was computed from (a value, an observation or "
                "evidence), not a claim that is computed from it"
            )
    return replace(updated, revision=case.revision + 1, updated_at=update.at)


def replay(updates: Sequence[CaseUpdate]) -> ScientificCaseV1:
    """Rebuild a case from its log. The stored snapshot must equal this."""
    case: ScientificCaseV1 | None = None
    for update in updates:
        case = apply(case, update, historical=True)
    if case is None:
        raise InvalidCaseUpdate("an empty log is not a case")
    return case
