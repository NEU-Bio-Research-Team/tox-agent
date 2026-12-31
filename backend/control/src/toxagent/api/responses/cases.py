"""Scientific cases (ADR 0012): the case, its claims, actions, proposals and dossiers.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import _Open, _Response


class CaseCoverage(_Response):
    hypotheses: int
    with_any_source: int
    with_independent_direct_evidence: int
    with_counterevidence_considered: int
    open_uncertainties: int
    blocking_uncertainties: int


class CaseDataScope(_Response):
    external_search: bool
    reason: str
    run_id: str | None


Actor = Literal["user", "model", "server"]


class CaseContextItem(_Open):
    id: str
    key: str
    value: str
    note: str
    actor: Actor
    run_id: str | None
    unit: str | None = None
    source: str | None = None
    scope: dict[str, str] | None = None


class CaseHypothesis(_Open):
    id: str
    statement: str
    kind: str
    refutation_condition: str
    status: Literal["open", "supported", "weakened", "refuted", "unresolvable"]
    status_reason: str
    actor: str
    run_id: str | None


class CaseEvidenceEntry(_Open):
    id: str
    claim: str
    source_class: str
    source_ref: str
    stance: Literal["supports", "contradicts", "contextual", "insufficient"]
    directness: str
    hypothesis_ids: list[str]
    locator: str | None
    scope: dict[str, str]
    actor: str
    run_id: str | None


class CaseUncertainty(_Open):
    id: str
    kind: str
    description: str
    severity: Literal["low", "medium", "high", "blocking"]
    hypothesis_ids: list[str]
    status: Literal["open", "resolved"]
    resolution: str
    resolving_refs: list[str]
    actor: str
    run_id: str | None


class CaseNextTest(_Open):
    id: str
    test: str
    rationale: str
    discriminates: list[str]
    expected_readouts: list[str]
    actor: str
    run_id: str | None


class CaseAction(_Open):
    id: str
    action: str
    purpose: str
    decision: str
    outcome: str
    run_id: str | None


class CanSay(_Open):
    text: str
    evidence_ids: list[str]


class TrustedCanSay(_Open):
    text: str
    evidence_ids: list[str] = []
    sources: list[str] | None = None


class TrustedConclusion(_Open):
    """What the case may be said to conclude: the published conclusion, the
    last published one when the newest is only a proposal, or nothing. One
    selector (``domain/scientific_case/trust.py``) serves every reader."""

    basis: Literal["released", "earlier_release", "none"]
    can_say: list[TrustedCanSay]
    cannot_say: list[str]
    what_would_change: list[str]
    unpublished_proposal_present: bool


class CaseConclusion(_Open):
    can_say: list[CanSay]
    cannot_say: list[str]
    what_would_change: list[str]
    approver: str
    run_id: str | None


class CaseRun(_Open):
    run_id: str
    goal: str
    stop_reason: str | None
    answer_id: str | None


class ScientificCase(_Open):
    """The case as ``ScientificCaseV1.to_dict`` writes it."""

    schema_version: str
    case_id: str
    session_id: str
    subject_key: str
    question: str
    decision_context: str
    subject_refs: list[str]
    requester: str
    data_scope: CaseDataScope
    status: Literal["open", "closed"]
    context: list[CaseContextItem]
    hypotheses: list[CaseHypothesis]
    evidence: list[CaseEvidenceEntry]
    uncertainties: list[CaseUncertainty]
    actions: list[CaseAction]
    next_tests: list[CaseNextTest]
    conclusion: CaseConclusion
    trusted_conclusion: TrustedConclusion
    runs: list[CaseRun]
    coverage: CaseCoverage
    revision: int
    created_at: str
    updated_at: str


class ScientificCaseSummary(_Response):
    case_id: str
    question: str
    subject_key: str
    subject_refs: list[str]
    status: Literal["open", "closed"]
    revision: int
    hypotheses: int
    evidence: int
    open_uncertainties: int
    runs: int
    coverage: CaseCoverage
    updated_at: str
    requester: str
    external_search: bool


class ScientificCaseListResponse(_Response):
    cases: list[ScientificCaseSummary]


class ScientificCaseEvent(_Response):
    op: str
    payload: dict[str, Any]
    actor: Literal["user", "model", "server"]
    at: str
    run_id: str | None
    revision: int


class ScientificCaseEventsResponse(_Response):
    case_id: str
    events: list[ScientificCaseEvent]


class CaseSectionChanges(_Response):
    """One section of a case before and after a turn, by entry id."""

    added: list[dict[str, Any]]
    #: Each with ``changes``: [{field, before, after}].
    changed: list[dict[str, Any]]
    kept: list[str]
    #: Always empty for an append-only case; reported if it ever is not.
    removed: list[str]


class CaseArtifactChanges(_Response):
    """The frozen artifacts the run was given against the previous run's, by
    kind and origin id, compared by content hash."""

    compared: bool
    reason: str | None
    added: list[dict[str, Any]]
    changed: list[dict[str, Any]]
    kept: list[dict[str, Any]]
    removed: list[dict[str, Any]]


class CaseRunChanges(_Response):
    """What one turn changed in the case, and what it kept (AG-UI, US4). The
    before and after are the case's own log replayed to two revisions."""

    schema_version: Literal["case-changes-v1"]
    case_id: str
    run_id: str
    previous_run_id: str | None
    from_revision: int
    to_revision: int
    subject: dict[str, Any]
    updates_by_actor: dict[str, int]
    operations: list[dict[str, Any]]
    context: CaseSectionChanges
    hypotheses: CaseSectionChanges
    evidence: CaseSectionChanges
    uncertainties: CaseSectionChanges
    next_tests: CaseSectionChanges
    conclusion: dict[str, Any]
    data_scope: dict[str, Any]
    run: dict[str, Any]
    artifacts: CaseArtifactChanges


class DossierHypothesis(CaseHypothesis):
    evidence_for: list[CaseEvidenceEntry]
    evidence_against: list[CaseEvidenceEntry]


class DossierCanSay(CanSay):
    sources: list[str]


class DossierConclusion(CaseConclusion):
    can_say: list[DossierCanSay]


class DecisionDossier(_Open):
    """``DecisionDossierV1``: what one run concluded over its case."""

    schema_version: str
    case_id: str
    case_revision: int
    run_id: str
    answer_id: str | None
    question: str
    data_scope: CaseDataScope
    hypotheses: list[DossierHypothesis]
    open_uncertainties: list[CaseUncertainty]
    next_tests: list[CaseNextTest]
    conclusion: DossierConclusion
    trusted_conclusion: TrustedConclusion
    coverage: CaseCoverage
    stop_reason: str | None
