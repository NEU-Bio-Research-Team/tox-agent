"""DecisionSupportStateV1: the goal, plan, coverage and stop of one ADS run.

Decision support deliberately does not run a fixed workflow (ADR 0010): the
model chooses what to read and whether to search. That choice left nothing
behind but a tool-call list, so nobody — not a resumed turn, not a benchmark —
could tell whether a run stopped because it had enough or because it ran out.

This is the smallest state that makes those facts data, and it is owned by the
server:

* the model may *propose* propositions (``apply_plan``); the server validates
  them and issues their ids;
* every tool result advances counters and records which artifacts became
  available (``apply_tool_result``);
* the accepted answer's evidence relations resolve propositions
  (``apply_answer``) — a proposition is ``supported`` or ``conflicted`` only
  with artifact refs behind it;
* the run's end fixes ``stop_reason`` (``finalize``).

Every transition is a pure function returning a new state with ``revision``
incremented, so a transition is replayable and testable without a database.
It is not a workflow: nothing here tells the model what to do next.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from .investigation_gap import Gap

SCHEMA_VERSION = "decision-support-state-v1"

#: Upper bound on a plan. More than this is not a plan, it is a transcript.
MAX_PROPOSITIONS = 8


class PropositionStatus(str, Enum):
    OPEN = "open"
    SUPPORTED = "supported"
    #: Resolved against: the evidence establishes the negation.
    CONTRADICTED = "contradicted"
    #: Resolved as disputed: grounded sources on both sides.
    CONFLICTED = "conflicted"
    INSUFFICIENT = "insufficient"


class StopReason(str, Enum):
    #: Every proposition was resolved (supported, contradicted or conflicted)
    #: with refs.
    SUFFICIENT = "sufficient"
    #: The run answered, but at least one proposition stayed unresolved while
    #: budget remained — the model chose to stop; the answer must say what is
    #: missing.
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    #: A limit was reached (a denied call, or searches/reads at their ceiling)
    #: while a proposition was still unresolved.
    BUDGET_EXHAUSTED = "budget_exhausted"
    #: The run ended without an accepted model answer (runtime failure,
    #: deadline, or the deterministic fallback).
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    #: #46: the answer read what the run already had -- a prediction, a
    #: screening -- and cited no evidence; there was nothing to search for.
    #: Recorded as "insufficient_evidence" before, which is what it is not.
    ANSWERED_FROM_ARTIFACTS = "answered_from_artifacts"
    #: #46 (typed_stop_v1): the answer says what only the researcher can
    #: supply and stops there, naming it.
    NEEDS_USER_INPUT = "needs_user_input"
    #: #70 (§6.3): the run answered, and what it could not settle it could
    #: not settle because a provider or corpus would not supply the data --
    #: an access failure, an open breaker, a record the corpus does not
    #: carry. Deliberately not insufficient_evidence: "Provider failure và
    #: thiếu bằng chứng khoa học là hai kết quả khác nhau". One says the
    #: science is unsettled; this one says the product could not look. A run
    #: that produced no answer at all is ``blocked``, which is the runtime
    #: axis and unchanged.
    PROVIDER_FAILURE = "provider_failure"
    #: #70 (§6.3): reachable sources were read and did not settle the
    #: question. Not insufficient_evidence (nothing relevant was in reach):
    #: here the run looked at what it found and the science stayed open.
    SOURCES_UNRESOLVED = "sources_unresolved"


class RequiredSource(str, Enum):
    PREDICTION = "prediction"
    EXPLANATION = "explanation"
    EVIDENCE = "evidence"
    REPORT = "report"


#: Which tool results make which source kind available.
_SOURCE_BY_TOOL: Mapping[str, RequiredSource] = {
    "get_analysis_slice": RequiredSource.PREDICTION,
    "get_analysis_bundle": RequiredSource.PREDICTION,
    "get_explanation_slice": RequiredSource.EXPLANATION,
    "get_attribution": RequiredSource.EXPLANATION,
    "get_evidence_record": RequiredSource.EVIDENCE,
    # This tool returns complete, citable evidence records, not search snippets.
    "get_pubchem_bioassays": RequiredSource.EVIDENCE,
    # The evidence ladder: it asks ChEMBL and openFDA itself, and returns the verdict
    # and the records behind it, so a run that called it has looked for evidence.
    "assess_prediction_standing": RequiredSource.EVIDENCE,
    # #43: a record whose text was read has been read.
    "read_evidence_text": RequiredSource.EVIDENCE,
    "get_report_summary": RequiredSource.REPORT,
    # #44: a replayed screening's artifacts are model and workflow outputs,
    # made available as observations like a prediction's.
    "get_screening_state": RequiredSource.PREDICTION,
    "get_activity_snapshot": RequiredSource.PREDICTION,
    "get_prioritisation_decision": RequiredSource.PREDICTION,
}

_RESOLVED = frozenset(
    {PropositionStatus.SUPPORTED.value, PropositionStatus.CONTRADICTED.value,
     PropositionStatus.CONFLICTED.value}
)

_SEARCH_TOOLS = frozenset({"search_toxicology_evidence"})
_READ_TOOLS = frozenset({"get_evidence_record", "read_evidence_text"})

#: Relation source classes -> the ref prefix and required-source kind.
_REF_BY_SOURCE_CLASS: Mapping[str, tuple[str, RequiredSource | None]] = {
    "predictor_fact": ("observation", RequiredSource.PREDICTION),
    "explanation_fact": ("observation", RequiredSource.EXPLANATION),
    "external_experimental": ("evidence", RequiredSource.EVIDENCE),
    "external_regulatory": ("evidence", RequiredSource.EVIDENCE),
    "report_fact": ("report", RequiredSource.REPORT),
    "agent_synthesis": ("synthesis", None),
}


class InvalidPlan(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Proposition:
    id: str
    question: str
    required_sources: tuple[str, ...]
    status: str = PropositionStatus.OPEN.value
    artifact_refs: tuple[str, ...] = ()
    #: Where the proposition came from: the model's plan, or an answer's
    #: relation that named a proposition no plan had.
    origin: str = "plan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "question": self.question,
            "required_sources": list(self.required_sources), "status": self.status,
            "artifact_refs": list(self.artifact_refs), "origin": self.origin,
        }


@dataclass(frozen=True, slots=True)
class DecisionSupportStateV1:
    session_id: str
    run_id: str
    goal: str
    subject_refs: tuple[str, ...]
    propositions: tuple[Proposition, ...] = ()
    budget_snapshot: Mapping[str, Any] = field(default_factory=dict)
    usage: Mapping[str, int] = field(default_factory=dict)
    #: Artifacts this run read (and so may cite).
    available_refs: tuple[str, ...] = ()
    #: Evidence a search surfaced and accepted for this subject, not yet read.
    found_refs: tuple[str, ...] = ()
    stop_reason: str | None = None
    answer_outcome: str | None = None
    #: ADR 0012: which scientific skills this run was offered and which it
    #: actually read, each pinned by version and content hash, plus the arm
    #: (off/static/dynamic). Empty for a run that met no catalog.
    skills: Mapping[str, Any] = field(default_factory=dict)
    #: W9-12 (flag claim_reviewer_v1): an independent reviewer's verdict on
    #: whether each claim of the accepted answer is supported by the sources
    #: it cites. Recorded, never applied to the answer: the role stays only if
    #: it measurably helps (RETHINK §4.4 step 5). Empty without the flag.
    claim_review: Mapping[str, Any] = field(default_factory=dict)
    #: #46: what the accepted answer rests on -- how many claims cite an
    #: observation, how many cite evidence -- for telling a lookup apart.
    answer_basis: Mapping[str, int] = field(default_factory=dict)
    #: #46 (typed_stop_v1): the stop the answer declared, beside the one the
    #: server derives in ``stop_reason``; a grader reads both.
    declared_stop: Mapping[str, Any] = field(default_factory=dict)
    #: #50 arm B: the fixed workflow's steps, each with a one-line reason.
    workflow: Mapping[str, Any] = field(default_factory=dict)
    #: #70: times a provider or corpus could not supply data, each with the
    #: provider, what was asked and why it failed. Empty is the common case
    #: and means nothing failed -- not that nothing was checked.
    access_failures: tuple[Mapping[str, Any], ...] = ()
    #: #69: the GoalContractV1 this run was admitted under -- route, subject,
    #: what must be answered, the actions allowed, the budget and the stop
    #: conditions. Recorded so a grader can read what the run was *asked* to
    #: do without reconstructing it from four places and a prompt.
    goal_contract: Mapping[str, Any] = field(default_factory=dict)
    #: #70/#71 (decision_loop_v1): the gap ledger -- typed gaps per required
    #: question, the actions taken with the gap each served and one public
    #: reason, competing explanations, and the counter-evidence check.
    decision_loop: Mapping[str, Any] = field(default_factory=dict)
    #: Distinguish an id seen in a search, a title actually opened and
    #: substantive text delivered by a read. No provider prose is stored here.
    evidence_access: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Locators actually handed to this run, not every passage in the shared cache.
    shown_passages: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: #70: what an insufficient stop is missing and which claim it limits.
    stop_detail: tuple[Mapping[str, Any], ...] = ()
    revision: int = 0
    schema_version: str = SCHEMA_VERSION

    @property
    def coverage(self) -> dict[str, int]:
        resolved = sum(1 for p in self.propositions if p.status in _RESOLVED)
        return {"required": len(self.propositions), "resolved": resolved}

    @property
    def unresolved(self) -> tuple[Proposition, ...]:
        return tuple(
            p for p in self.propositions
            if p.status in (PropositionStatus.OPEN.value, PropositionStatus.INSUFFICIENT.value)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "goal": self.goal,
            "subject_refs": list(self.subject_refs),
            "propositions": [p.to_dict() for p in self.propositions],
            "coverage": self.coverage,
            "budget_snapshot": dict(self.budget_snapshot),
            "usage": dict(self.usage),
            "available_refs": list(self.available_refs),
            "found_refs": list(self.found_refs),
            "stop_reason": self.stop_reason,
            "answer_outcome": self.answer_outcome,
            "skills": dict(self.skills),
            "claim_review": dict(self.claim_review),
            "answer_basis": dict(self.answer_basis),
            **({"access_failures": [dict(f) for f in self.access_failures]}
               if self.access_failures else {}),
            **({"goal_contract": dict(self.goal_contract)} if self.goal_contract else {}),
            **({"decision_loop": dict(self.decision_loop)} if self.decision_loop else {}),
            **({"evidence_access": {k: list(v) for k, v in self.evidence_access.items()}}
               if self.evidence_access else {}),
            **({"shown_passages": {k: list(v) for k, v in self.shown_passages.items()}}
               if self.shown_passages else {}),
            **({"stop_detail": [dict(d) for d in self.stop_detail]} if self.stop_detail else {}),
            "declared_stop": dict(self.declared_stop),
            "workflow": dict(self.workflow),
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionSupportStateV1":
        return cls(
            session_id=data["session_id"], run_id=data["run_id"], goal=data.get("goal", ""),
            subject_refs=tuple(data.get("subject_refs") or ()),
            propositions=tuple(
                Proposition(
                    id=p["id"], question=p["question"],
                    required_sources=tuple(p.get("required_sources") or ()),
                    status=p.get("status", "open"),
                    artifact_refs=tuple(p.get("artifact_refs") or ()),
                    origin=p.get("origin", "plan"),
                )
                for p in data.get("propositions") or ()
            ),
            budget_snapshot=dict(data.get("budget_snapshot") or {}),
            usage=dict(data.get("usage") or {}),
            available_refs=tuple(data.get("available_refs") or ()),
            found_refs=tuple(data.get("found_refs") or ()),
            stop_reason=data.get("stop_reason"),
            answer_outcome=data.get("answer_outcome"),
            skills=dict(data.get("skills") or {}),
            claim_review=dict(data.get("claim_review") or {}),
            answer_basis=dict(data.get("answer_basis") or {}),
            declared_stop=dict(data.get("declared_stop") or {}),
            workflow=dict(data.get("workflow") or {}),
            access_failures=tuple(dict(f) for f in data.get("access_failures") or ()),
            goal_contract=dict(data.get("goal_contract") or {}),
            decision_loop=dict(data.get("decision_loop") or {}),
            evidence_access={k: tuple(v) for k, v in (data.get("evidence_access") or {}).items()},
            shown_passages={k: tuple(v) for k, v in (data.get("shown_passages") or {}).items()},
            stop_detail=tuple(dict(d) for d in data.get("stop_detail") or ()),
            revision=int(data.get("revision", 0)),
        )


# --------------------------------------------------------------- transitions

def _next(state: DecisionSupportStateV1, **changes: Any) -> DecisionSupportStateV1:
    return replace(state, revision=state.revision + 1, **changes)


def _guard_open(state: DecisionSupportStateV1) -> None:
    if state.stop_reason is not None:
        raise InvalidPlan(f"the state is final ({state.stop_reason}); it no longer changes")


def initial(
    *, session_id: str, run_id: str, goal: str, subject_refs: Iterable[str],
    budget_snapshot: Mapping[str, Any],
) -> DecisionSupportStateV1:
    return DecisionSupportStateV1(
        session_id=session_id, run_id=run_id, goal=goal.strip()[:2000],
        subject_refs=tuple(dict.fromkeys(subject_refs)),
        budget_snapshot=dict(budget_snapshot),
        usage={"tool_calls": 0, "searches": 0, "evidence_reads": 0, "denied_calls": 0,
               "failed_calls": 0},
        revision=1,
    )


def apply_plan(
    state: DecisionSupportStateV1, proposed: Sequence[Mapping[str, Any]],
) -> DecisionSupportStateV1:
    """Replace the open part of the plan with the model's proposal.

    Already-resolved propositions are kept: a re-plan cannot un-resolve what
    the run has established. Ids are issued here, never taken from input.
    """
    _guard_open(state)
    kept = tuple(p for p in state.propositions if p.status != PropositionStatus.OPEN.value)
    if len(kept) + len(proposed) > MAX_PROPOSITIONS:
        raise InvalidPlan(f"a plan holds at most {MAX_PROPOSITIONS} propositions")
    known_sources = {s.value for s in RequiredSource}
    seen_questions = {p.question.casefold() for p in kept}
    next_index = max((int(p.id[1:]) for p in state.propositions if p.id[1:].isdigit()), default=0)
    fresh: list[Proposition] = []
    for index, item in enumerate(proposed):
        question = str(item.get("question", "")).strip()
        if not question:
            raise InvalidPlan(f"propositions[{index}].question is empty")
        if len(question) > 500:
            raise InvalidPlan(f"propositions[{index}].question exceeds 500 characters")
        if question.casefold() in seen_questions:
            raise InvalidPlan(f"propositions[{index}] repeats an existing question")
        seen_questions.add(question.casefold())
        sources = tuple(dict.fromkeys(item.get("required_sources") or ()))
        unknown = sorted(set(sources) - known_sources)
        if unknown or not sources:
            raise InvalidPlan(
                f"propositions[{index}].required_sources must be a non-empty subset of "
                f"{sorted(known_sources)}; got {list(sources)}"
            )
        next_index += 1
        fresh.append(Proposition(id=f"p{next_index}", question=question, required_sources=sources))
    return _next(state, propositions=kept + tuple(fresh))


def apply_tool_result(
    state: DecisionSupportStateV1, *, tool_name: str, status: str,
    observation_ids: Sequence[str] = (), error_code: str | None = None,
    found_evidence_ids: Sequence[str] = (), read_basis: str = "",
    passage_locators: Sequence[str] = (), budget_denial: bool = False,
) -> DecisionSupportStateV1:
    if state.stop_reason is not None:
        return state
    usage = dict(state.usage)
    usage["tool_calls"] = usage.get("tool_calls", 0) + 1
    if tool_name in _SEARCH_TOOLS:
        usage["searches"] = usage.get("searches", 0) + 1
    if tool_name in _READ_TOOLS:
        usage["evidence_reads"] = usage.get("evidence_reads", 0) + 1
        key = "record_reads" if tool_name == "get_evidence_record" else "full_text_reads"
        usage[key] = usage.get(key, 0) + 1
    available = list(state.available_refs)
    if status == "completed":
        kind = _SOURCE_BY_TOOL.get(tool_name)
        prefix = "evidence" if kind is RequiredSource.EVIDENCE else (
            "report" if kind is RequiredSource.REPORT else "observation"
        )
        if kind is not None:
            for identifier in observation_ids:
                ref = f"{prefix}:{identifier}"
                if ref not in available:
                    available.append(ref)
        found = list(state.found_refs)
        for identifier in found_evidence_ids:
            ref = f"evidence:{identifier}"
            if ref not in found:
                found.append(ref)
        if tool_name in _SEARCH_TOOLS:
            usage["searches_completed"] = usage.get("searches_completed", 0) + 1
            usage["searches_without_gain"] = (
                0 if len(found) > len(state.found_refs) else usage.get("searches_without_gain", 0) + 1
            )
        elif tool_name == "search_knowledge":
            usage["local_searches"] = usage.get("local_searches", 0) + 1
        access = dict(state.evidence_access)
        shown = dict(state.shown_passages)
        if tool_name in _READ_TOOLS and read_basis in ("metadata", "record", "passage", "unavailable"):
            for identifier in observation_ids:
                if read_basis == "passage" and passage_locators:
                    shown[identifier] = tuple(dict.fromkeys(
                        (*shown.get(identifier, ()), *passage_locators)
                    ))
                previous = access.get(identifier, ())
                if read_basis not in previous:
                    access[identifier] = (*previous, read_basis)
                    if read_basis in ("record", "passage"):
                        usage["searches_without_gain"] = 0
        return _next(state, usage=usage, available_refs=tuple(available), found_refs=tuple(found),
                     evidence_access=access, shown_passages=shown)
    elif error_code == "tool_denied":
        usage["denied_calls"] = usage.get("denied_calls", 0) + 1
        if budget_denial:
            usage["budget_denials"] = usage.get("budget_denials", 0) + 1
    else:
        usage["failed_calls"] = usage.get("failed_calls", 0) + 1
    updated = _next(state, usage=usage, available_refs=tuple(available))
    provider = {
        "get_pubchem_bioassays": "pubchem",
        "search_toxicology_evidence": "literature_search",
        "read_evidence_text": "full_text",
    }.get(tool_name)
    if provider and error_code in {"tool_timeout", "evidence_unavailable", "provider_rate_limited"}:
        return record_access_failure(updated, provider=provider, asked_for=tool_name,
                                     reason=error_code)
    return updated


def apply_answer(
    state: DecisionSupportStateV1, *, relations: Sequence[Mapping[str, Any]],
    is_fallback: bool, candidate_generation: int,
    basis: Mapping[str, int] | None = None, declared_stop: Mapping[str, Any] | None = None,
) -> DecisionSupportStateV1:
    """Resolve propositions from the accepted answer's evidence relations.

    ``relations`` items: ``proposition`` (text), ``source_class``,
    ``source_id``, ``relation``. A relation that names a proposition the plan
    did not have adds one (origin ``answer``): an answer is allowed to resolve
    a question nobody wrote down, but the state must record that it did.
    """
    if state.stop_reason is not None:
        return state
    outcome = "fallback" if is_fallback else (
        "accepted_after_correction" if candidate_generation > 1 else "first_pass"
    )
    if is_fallback:
        # A server-authored fallback resolves nothing the model investigated.
        return _next(state, answer_outcome=outcome, answer_basis={}, declared_stop={})
    state = _next(state, answer_basis=dict(basis or {}), declared_stop=dict(declared_stop or {}))
    by_question = {p.question.casefold(): p for p in state.propositions}
    order = [p.id for p in state.propositions]
    labels: dict[str, set[str]] = {}
    refs: dict[str, list[str]] = {}
    next_index = max((int(p.id[1:]) for p in state.propositions if p.id[1:].isdigit()), default=0)
    for item in relations:
        question = str(item.get("proposition", "")).strip()
        if not question:
            continue
        proposition = by_question.get(question.casefold())
        if proposition is None:
            next_index += 1
            prefix, kind = _REF_BY_SOURCE_CLASS.get(item.get("source_class", ""), ("artifact", None))
            proposition = Proposition(
                id=f"p{next_index}", question=question[:500],
                required_sources=(kind.value,) if kind else (), origin="answer",
            )
            by_question[question.casefold()] = proposition
            order.append(proposition.id)
        labels.setdefault(proposition.id, set()).add(str(item.get("relation")))
        prefix, _ = _REF_BY_SOURCE_CLASS.get(item.get("source_class", ""), ("artifact", None))
        if item.get("source_id") and item.get("source_class") != "agent_synthesis":
            refs.setdefault(proposition.id, []).append(f"{prefix}:{item['source_id']}")
    resolved: list[Proposition] = []
    by_id = {p.id: p for p in by_question.values()}
    for proposition_id in order:
        proposition = by_id[proposition_id]
        seen = labels.get(proposition_id, set())
        grounded = tuple(dict.fromkeys((*proposition.artifact_refs, *refs.get(proposition_id, ()))))
        if "supports" in seen and "contradicts" in seen and grounded:
            status = PropositionStatus.CONFLICTED.value
        elif "supports" in seen and grounded:
            status = PropositionStatus.SUPPORTED.value
        elif "contradicts" in seen and grounded:
            status = PropositionStatus.CONTRADICTED.value
        elif seen:
            # contextual/insufficient/not_applicable only, or a support with
            # nothing but synthesis behind it: looked at, not established.
            status = PropositionStatus.INSUFFICIENT.value
        else:
            status = proposition.status
        resolved.append(replace(proposition, status=status, artifact_refs=grounded))
    return _next(state, propositions=tuple(resolved), answer_outcome=outcome)


def record_skills_offered(
    state: DecisionSupportStateV1, *, mode: str, offered: Sequence[Mapping[str, str]],
) -> DecisionSupportStateV1:
    """The catalog arm and the skills this run was shown (RETHINK §4.8).

    In the static arm every offered skill was composed into the prompt, so it
    counts as read; in the dynamic arm only a read records one.
    """
    if state.stop_reason is not None:
        return state
    offered = [dict(item) for item in offered]
    return _next(state, skills={
        "mode": mode, "offered": offered,
        "loaded": list(offered) if mode == "static" else [],
        "references_loaded": [],
    })


def record_skill_loaded(
    state: DecisionSupportStateV1, *, pin: Mapping[str, str], reference: str | None = None,
) -> DecisionSupportStateV1:
    """A dynamic read of a skill body or one of its references. Idempotent."""
    if state.stop_reason is not None:
        return state
    skills = {
        "mode": state.skills.get("mode", "dynamic"),
        "offered": list(state.skills.get("offered") or ()),
        "loaded": list(state.skills.get("loaded") or ()),
        "references_loaded": list(state.skills.get("references_loaded") or ()),
    }
    if reference is None:
        if dict(pin) in skills["loaded"]:
            return state
        skills["loaded"].append(dict(pin))
    else:
        item = {**dict(pin), "reference": reference}
        if item in skills["references_loaded"]:
            return state
        skills["references_loaded"].append(item)
    return _next(state, skills=skills)


CLAIM_VERDICTS = ("supported", "partially_supported", "not_supported", "cannot_judge")


def record_claim_review(
    state: DecisionSupportStateV1, review: Mapping[str, Any],
) -> DecisionSupportStateV1:
    """Store the reviewer's outcome (completed, skipped or failed). Once per
    answer: under the release gate (#47) a repaired answer is reviewed again,
    and the earlier round is kept under ``previous``."""
    if state.stop_reason is not None:
        return state
    current = state.claim_review
    if current.get("status") == "completed":
        if current.get("answer_id") == review.get("answer_id"):
            return state
        previous = [*current.get("previous", ()),
                    {k: v for k, v in current.items() if k != "previous"}]
        return _next(state, claim_review={**dict(review), "previous": previous})
    return _next(state, claim_review={
        **dict(review),
        **({"previous": current["previous"]} if current.get("previous") else {}),
        **({"repair_requested_for": current["repair_requested_for"]}
           if current.get("repair_requested_for") else {}),
    })



def record_goal_contract(
    state: DecisionSupportStateV1, contract: Mapping[str, Any],
) -> DecisionSupportStateV1:
    """#69: fix what this run was asked to do, before it is dispatched.

    Written once. A contract that could be edited mid-run would let a run
    that answered a different question look like one that answered this one.
    """
    if state.stop_reason is not None or state.goal_contract:
        return state
    return _next(state, goal_contract=dict(contract))


def record_access_failure(
    state: DecisionSupportStateV1, *, provider: str, asked_for: str, reason: str,
    gap: Gap | str = Gap.PROVIDER_OR_CORPUS,
) -> DecisionSupportStateV1:
    """#70: a provider or corpus could not supply data this run asked for.

    Recorded rather than inferred from an empty result, because an empty
    result and a refused request look identical afterwards and mean opposite
    things: one is a finding about the science, the other is a finding about
    the product. §6.3 keeps them apart, and the stop reason below reads this.
    """
    if state.stop_reason is not None:
        return state
    entry = {"provider": provider, "asked_for": asked_for, "reason": reason,
             "gap": Gap(gap).value}
    if entry in [dict(f) for f in state.access_failures]:
        return state  # an idempotent repeat of the same refusal
    return _next(state, access_failures=state.access_failures + (entry,))


def record_decision_loop(
    state: DecisionSupportStateV1, ledger: Mapping[str, Any]
) -> DecisionSupportStateV1:
    """#70: the run's gap ledger after one plan_next_action step."""
    if state.stop_reason is not None:
        return state
    return _next(state, decision_loop=dict(ledger))


def record_sub_operations(
    state: DecisionSupportStateV1, *, count: int
) -> DecisionSupportStateV1:
    """§7.2: a procedure that did ten things internally is ten sub-operations
    in the run's usage, not one tool call."""
    if state.stop_reason is not None or count <= 0:
        return state
    usage = dict(state.usage)
    usage["procedure_sub_operations"] = usage.get("procedure_sub_operations", 0) + count
    return _next(state, usage=usage)


def request_repair(
    state: DecisionSupportStateV1, *, answer_id: str,
    blocking_local_refs: Sequence[str] | None = None,
) -> DecisionSupportStateV1:
    """#47: the review blocked this candidate and its one repair is open.
    The answer tools accept one more answer for the run while this names the
    run's current candidate.

    ``blocking_local_refs`` is the repair's scope: the claims the reviewer blocked, by the
    label the model gave them. A claim-scoped repair (``submit_answer_repair``) may edit
    those and what is computed from them, and nothing else."""
    if state.stop_reason is not None:
        return state
    claim_review = {**state.claim_review, "repair_requested_for": answer_id}
    if blocking_local_refs is not None:
        claim_review["repair_scope"] = {
            "answer_id": answer_id, "blocking_local_refs": list(blocking_local_refs),
        }
    return _next(state, claim_review=claim_review)


def scope_review(
    state: DecisionSupportStateV1, *, answer_id: str, claim_ids: Sequence[str],
) -> DecisionSupportStateV1:
    """The claims of ``answer_id`` the next reviewer turn is to judge.

    After a claim-scoped repair, the claims it left alone keep the verdict the reviewer
    already gave them; only what changed, and what is computed from it, is judged again.
    The reviewer's tool reads this to know which claims it owes a verdict for."""
    if state.stop_reason is not None:
        return state
    return _next(state, claim_review={
        **state.claim_review,
        "review_scope": {"answer_id": answer_id, "claim_ids": list(claim_ids)},
    })


def model_limit_reached(state: DecisionSupportStateV1) -> DecisionSupportStateV1:
    """The provider or gateway reached the investigation's request/time cap."""
    return _next(state, usage={**state.usage, "model_limit_reached": 1})


def _budget_reached(state: DecisionSupportStateV1) -> bool:
    usage, budget = state.usage, state.budget_snapshot
    # An identical search, a privacy refusal or a no-progress stop is not
    # exhaustion. Historical snapshots did not separate these denials.
    denials = "budget_denials" if budget.get("effort_policy") else "denied_calls"
    if usage.get(denials, 0) > 0 or usage.get("model_limit_reached"):
        return True
    # The two read ceilings are separate in the tool plane. Keep old states
    # (which recorded only the combined count) readable.
    record_key = "record_reads" if "record_reads" in usage or "full_text_reads" in usage else "evidence_reads"
    for used, limit in (("searches", "max_searches"), (record_key, "max_evidence_reads"),
                        ("full_text_reads", "max_full_text_reads")):
        ceiling = budget.get(limit)
        if ceiling is not None and usage.get(used, 0) >= ceiling:
            return True
    ceiling = budget.get("max_tool_calls")
    return ceiling is not None and usage.get("tool_calls", 0) >= ceiling


def finalize(
    state: DecisionSupportStateV1, *, run_status: str,
) -> DecisionSupportStateV1:
    """Fix ``stop_reason`` from the state and how the run ended. Idempotent."""
    if state.stop_reason is not None:
        return state
    if run_status == "cancelled":
        reason = StopReason.CANCELLED
    elif (run_status == "completed" and state.answer_outcome == "fallback"
          and state.budget_snapshot.get("literature_only")):
        if state.usage.get("model_limit_reached"):
            reason = StopReason.BUDGET_EXHAUSTED
        elif (state.access_failures or any("unavailable" in v for v in state.evidence_access.values())) \
                and not any("record" in v or "passage" in v for v in state.evidence_access.values()):
            reason = StopReason.PROVIDER_FAILURE
        elif _budget_reached(state):
            reason = StopReason.BUDGET_EXHAUSTED
        else:
            reason = StopReason.INSUFFICIENT_EVIDENCE
    elif run_status != "completed" or state.answer_outcome in (None, "fallback"):
        reason = StopReason.BLOCKED
    elif state.declared_stop.get("reason") == "needs_user_input" \
            and state.declared_stop.get("needed_inputs"):
        # Only the answer can know it is waiting on the researcher; it named
        # what for, and that is the stop.
        reason = StopReason.NEEDS_USER_INPUT
    elif (state.answer_basis.get("uncorroborated")
          or (state.budget_snapshot.get("literature_only")
              and state.declared_stop.get("reason") == "sources_do_not_resolve")):
        # One verified finding may be publishable without settling the
        # synthesis. Never mark a second attempt as corroboration.
        reason = StopReason.INSUFFICIENT_EVIDENCE
    elif not state.unresolved:
        # No plan at all and an accepted answer with no relations is not
        # "sufficient" — nothing was established. If it read only what the
        # run already had and cited no evidence, it was a lookup, recorded as
        # one; otherwise nothing it cited was set against a question.
        if state.propositions:
            reason = StopReason.SUFFICIENT
        elif state.answer_basis.get("observations", 0) and not state.answer_basis.get("evidence", 0):
            reason = StopReason.ANSWERED_FROM_ARTIFACTS
        else:
            reason = StopReason.INSUFFICIENT_EVIDENCE
    elif _budget_reached(state):
        reason = StopReason.BUDGET_EXHAUSTED
    elif state.access_failures:
        # §6.3: the run could not look, which is not the same finding as
        # having looked and found the question unsettled. Budget comes first:
        # a run that also ran out of budget stopped for that.
        reason = StopReason.PROVIDER_FAILURE
    elif state.decision_loop and state.usage.get("evidence_reads", 0):
        # Under the gap loop (#70) a run that read what it found and still
        # has an open question says so, apart from one that found nothing.
        reason = StopReason.SOURCES_UNRESOLVED
    else:
        reason = StopReason.INSUFFICIENT_EVIDENCE
    detail: tuple[Mapping[str, Any], ...] = ()
    if state.decision_loop and reason in {
        StopReason.INSUFFICIENT_EVIDENCE, StopReason.SOURCES_UNRESOLVED,
        StopReason.PROVIDER_FAILURE, StopReason.BUDGET_EXHAUSTED,
    }:
        from .investigation_gap import insufficiency

        detail = tuple(insufficiency(state.decision_loop))
    return _next(state, stop_reason=reason.value, stop_detail=detail)


def checkpoint_summary(state: DecisionSupportStateV1, *, limit: int = 4) -> str:
    """A compact, ref-bearing summary for the next turn's checkpoint."""
    lines = [f"Previous decision-support goal: {state.goal[:300]}"]
    if state.stop_reason:
        lines.append(f"It stopped: {state.stop_reason} (coverage {state.coverage['resolved']}/"
                     f"{state.coverage['required']}).")
    for proposition in state.propositions[:limit]:
        refs = ", ".join(proposition.artifact_refs[:3]) or "no refs"
        lines.append(f"- [{proposition.status}] {proposition.question[:200]} ({refs})")
    unresolved = [p for p in state.unresolved][:limit]
    if unresolved:
        lines.append("Still open: " + "; ".join(p.question[:120] for p in unresolved))
    return "\n".join(lines)
