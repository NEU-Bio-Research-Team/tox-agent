"""Sessions: the list, one session, its runs in brief and its settings.

Split out of the single ``api/responses.py``; see ``api/responses/__init__.py``."""
from __future__ import annotations

from typing import Literal

from .common import Lane, PreferredLanguage, RunStatus, _Open, _Response


class RunSummary(_Response):
    run_id: str
    status: RunStatus
    intent: str


class SessionListRow(_Response):
    session_id: str
    title: str | None
    status: str
    preferred_language: PreferredLanguage
    created_at: str
    updated_at: str
    active_run: RunSummary | None
    run_count: int
    last_message_preview: str | None
    title_source: Literal["deterministic", "model", "manual"] | None = None


class SessionListResponse(_Response):
    sessions: list[SessionListRow]
    next_offset: int | None


class ConfigurationSnapshot(_Open):
    ai_model_id: str | None = None
    predictor_bindings: dict[str, str]
    created_at: str


class RunProjection(_Response):
    run_id: str
    status: RunStatus
    lane: Lane
    intent: str
    trigger_message_id: str
    runtime_binding_id: str | None
    recovery_of_run_id: str | None
    failure_code: str | None
    potentially_billed: bool
    deadline_at: str
    created_at: str
    started_at: str | None
    ended_at: str | None
    configuration_snapshot: ConfigurationSnapshot | None = None


class SessionSettings(_Response):
    ai_model_id: str | None = None
    predictor_bindings: dict[str, str]
