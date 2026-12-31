"""The event stream.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Any

from .common import _Response


class ToxAgentEvent(_Response):
    event_id: str
    session_id: str
    sequence: int
    type: str
    entity_type: str
    entity_id: str
    entity_version: int
    run_id: str | None
    occurred_at: str
    payload: dict[str, Any]


class EventListResponse(_Response):
    events: list[ToxAgentEvent]
    count: int
    latest_sequence: int
