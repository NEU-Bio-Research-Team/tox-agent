"""The runtime provider contract (plan section 10.1).

Every adapter — ``in_process``, which runs the model's tool loop (ADR 0015), and
the deterministic ``scripted`` one — implements this and nothing else. The gateway (``harness.gateway``)
never reaches past it into an adapter's internals, which is what lets the
scripted adapter stand in for a real one in every test above this layer.

Capability is reported, never assumed from an adapter's name (plan section
10.1): ``capabilities()`` is what a caller trusts, and an adapter that cannot
actually cancel a turn says so rather than accepting a cancel it will ignore.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from ..application.tool_context import ToolContext
from ..domain.runtime import RuntimeCapabilities


class RuntimeEventType(str, Enum):
    """Plan section 10.2. An adapter maps whatever its own transport emits onto
    exactly these; anything it cannot map is logged and never presented as one
    of these, because guessing here is how a failed turn gets read as idle."""

    SESSION_CREATED = "runtime.session.created"
    TURN_ACCEPTED = "runtime.turn.accepted"
    TURN_STARTED = "runtime.turn.started"
    MESSAGE_DELTA = "runtime.message.delta"
    #: A reasoning part's text so far (cumulative), and whether it is done.
    REASONING_DELTA = "runtime.reasoning.delta"
    TOOL_REQUESTED = "runtime.tool.requested"
    TOOL_COMPLETED = "runtime.tool.completed"
    USAGE_REPORTED = "runtime.usage.reported"
    TURN_IDLE = "runtime.turn.idle"
    TURN_FAILED = "runtime.turn.failed"
    SESSION_LOST = "runtime.session.lost"


@dataclass(frozen=True)
class RuntimeHealth:
    healthy: bool
    detail: str = ""


@dataclass(frozen=True)
class RuntimeSessionSpec:
    """What a turn needs from the product side to start a runtime session."""

    session_id: str
    run_id: str
    provider_id: str
    model_id: str
    profile: str
    system_prompt: str
    #: The most model requests the turn may make.
    max_steps: int
    deadline_at: datetime
    #: The server's authority for this turn's tool calls: which run, whose, under
    #: which profile and about which subject. The model never supplies any of it.
    tool_context: ToolContext


@dataclass(frozen=True)
class RuntimeSession:
    runtime_session_id: str
    provider_id: str
    model_id: str


@dataclass(frozen=True)
class RuntimeTurn:
    turn_id: str
    user_message: str
    deadline_at: datetime


@dataclass(frozen=True)
class RuntimeReceipt:
    """Plan section 12.2: a receipt confirms enqueue, not a final result. The
    gateway learns the outcome from the normalized event stream, and — for
    what actually matters — from the product's own database, never from the
    runtime's self-report alone."""

    turn_id: str
    accepted: bool
    detail: str = ""


@dataclass(frozen=True)
class RuntimeEvent:
    type: RuntimeEventType
    occurred_at: datetime
    payload: dict[str, Any] = field(default_factory=dict)
    raw: Any = None


@dataclass(frozen=True)
class CancelOutcome:
    requested: bool
    runtime_cancel_supported: bool
    action: str


@dataclass(frozen=True)
class CloseOutcome:
    closed: bool


@runtime_checkable
class AgentRuntimeProvider(Protocol):
    kind: str

    async def health(self) -> RuntimeHealth: ...
    async def capabilities(self) -> RuntimeCapabilities: ...
    async def create_session(self, spec: RuntimeSessionSpec) -> RuntimeSession: ...
    async def send(self, session: RuntimeSession, turn: RuntimeTurn) -> RuntimeReceipt: ...
    def events(
        self, session: RuntimeSession, after: str | None
    ) -> AsyncIterator[RuntimeEvent]: ...
    async def cancel(self, session: RuntimeSession, receipt: RuntimeReceipt) -> CancelOutcome: ...
    async def close(self, session: RuntimeSession) -> CloseOutcome: ...
