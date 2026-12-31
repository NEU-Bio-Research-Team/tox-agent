"""Runs: the run itself, its decision state, evidence relations and the queue.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any, Literal

from .common import _Open, _Response
from .sessions import RunProjection


class ToolCallView(_Response):
    call_id: str
    tool_name: str
    status: str
    error_code: str | None
    duration_ms: int | None
    arguments_sha256: str | None
    observation_ids: list[str]
    started_at: str | None
    ended_at: str | None
    #: #46/#53: which phase of the run made the call; None before 0029.
    phase: str | None = None


class RuntimeManifest(_Response):
    runtime_binding_id: str
    runtime_kind: str
    runtime_version: str
    provider_id: str
    model_id: str
    auth_mode: str
    profile_hash: str
    tool_schema_hash: str
    system_prompt_hash: str


class UsageTokens(_Response):
    input: int | None
    output: int | None
    reasoning: int | None
    cache_read: int | None
    cache_write: int | None
    total: int | None


class UsageCost(_Response):
    amount: str | None
    currency: str | None


class RuntimeUsageEvent(_Open):
    """One immutable provider report; absent fields stay null, never zero or summed."""

    usage_event_id: str
    runtime_binding_id: str
    provider_id: str
    model_id: str
    reported_at: str
    tokens: UsageTokens
    cost: UsageCost


class RuntimeUsage(_Response):
    status: Literal["unknown", "reported"]
    events: list[RuntimeUsageEvent]


class RunDetail(RunProjection):
    runtime: RuntimeManifest | None
    usage: RuntimeUsage
    tool_calls: list[ToolCallView]
    #: #46/#53: usage and calls per phase (phase-usage-v1), every dispatch.
    phase_usage: dict[str, Any] | None = None


class DecisionState(_Open):
    """``DecisionSupportStateV1`` for one run (``domain/decision_state.py``)."""

    schema_version: str
    session_id: str
    run_id: str
    goal: str
    subject_refs: list[str]
    propositions: list[dict[str, Any]]
    coverage: dict[str, Any]
    budget_snapshot: dict[str, Any]
    usage: dict[str, Any]
    available_refs: list[str]
    found_refs: list[str]
    stop_reason: str | None
    answer_outcome: str | None = None
    #: #46: claims citing an observation / evidence in the accepted answer.
    answer_basis: dict[str, int] = {}
    #: #46 (typed_stop_v1): the stop the answer declared.
    declared_stop: dict[str, Any] = {}
    revision: int


class EvidenceRelationAssessment(_Open):
    id: str
    proposition_id: str
    source_ref: dict[str, Any]
    relation: str
    directness: str
    applicability: str
    strength: str
    reason_codes: list[str]
    scope: dict[str, Any]
    input_refs: list[Any]
    assessor: str
    method_version: str
    created_at: str


class EvidenceRelationList(_Response):
    evidence_relations: list[EvidenceRelationAssessment]


class RunQueueStatus(_Response):
    run_id: str
    status: str
    state: Literal["not_queued", "claimed", "deferred", "waiting"]
    queue_name: str | None = None
    position_estimate: int | None = None
    retry_after_s: int | None = None
    waiting_on: str | None = None
    attempts: int | None = None
