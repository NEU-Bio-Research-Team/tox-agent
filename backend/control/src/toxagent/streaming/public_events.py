"""The one projection every reader of a session's events goes through.

The outbox keeps what happened, in full, forever: the audit trail needs the
reasoning, the rejected draft's violations and the raw arguments of each call.
A *reader* needs milestones. This module is the single place that turns the
first into the second, and the SSE feed and the ``events:list`` read both call
it, so a client that reconnects and a client that never disconnected see the
same thing -- including for events written before the rule existed.

Rules, by event type:

``tool.started``
    The arguments preview survives only for a tool that reads, and only
    through selector arguments (``domain/public_progress.py``).
``answer.rejected``, ``report.validation_failed``
    A rejection says *which rule* failed and *where*; the rule's message,
    ``expected`` and ``actual`` quote the draft and are dropped.
``agent.reasoning``
    The model's unverified thinking is never part of the feed. The event is
    kept as a marker so a client still knows a thought happened.

Every other event is passed through unchanged. This is deliberately a filter
on three known leaks, not an allow-list of the whole protocol: a new event type
that carries prose must be added here, and a test enumerates the types so that
forgetting is a failing test rather than a silent leak.
"""
from __future__ import annotations

from typing import Any

from ..domain.events import Event, EventType
from ..domain.public_progress import project_stored_preview

#: Event types this module has decided on. Anything outside the set below is
#: ``passes_through`` -- a fact about state, not about the model's prose.
PROJECTED_TYPES: frozenset[EventType] = frozenset({
    EventType.TOOL_STARTED, EventType.ANSWER_REJECTED, EventType.AGENT_REASONING,
    EventType.REPORT_VALIDATION_FAILED,
})


def _violation(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {"code": "unknown"}
    out: dict[str, Any] = {"code": str(raw.get("code", "unknown"))}
    if raw.get("path"):
        out["path"] = str(raw["path"])
    # A human-readable label that is a function of the code alone, so it can
    # never carry text from the draft.
    out["message"] = out["code"].replace("_", " ")
    return out


def public_payload(event_type: EventType, payload: dict[str, Any]) -> dict[str, Any]:
    if event_type is EventType.TOOL_STARTED:
        tool_name = str(payload.get("tool_name", ""))
        return {**{k: v for k, v in payload.items() if k != "arguments_preview"},
                "arguments_preview": project_stored_preview(
                    tool_name, payload.get("arguments_preview"))}
    if event_type in (EventType.ANSWER_REJECTED, EventType.REPORT_VALIDATION_FAILED):
        violations = payload.get("violations")
        return {**{k: v for k, v in payload.items() if k != "violations"},
                "violations": [_violation(v) for v in violations]
                if isinstance(violations, list) else []}
    if event_type is EventType.AGENT_REASONING:
        return {"part_id": payload.get("part_id"), "done": bool(payload.get("done")),
                "redacted": True}
    return payload


def public_event_dict(event: Event) -> dict[str, Any]:
    """``Event.to_dict()`` with the payload a reader may see."""
    body = event.to_dict()
    if event.type in PROJECTED_TYPES:
        body["payload"] = public_payload(event.type, event.payload)
    return body
