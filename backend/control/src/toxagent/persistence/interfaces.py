"""Store interfaces the application depends on.

The application layer imports these Protocols and never a driver. Two rules are
expressed in the signatures rather than in prose:

* **Ownership is a query parameter, not a filter applied afterwards.** Reads
  take ``owner_id`` and return ``None`` for a session belonging to someone else,
  so a handler cannot forget to check and cannot leak the difference between
  "not yours" and "does not exist" (plan section 14.1).
* **Immutable records have no update method.** ``AnalysisStore``,
  ``ObservationStore`` and ``AnswerStore`` can add and read. There is nothing to
  call to rewrite a snapshot.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol, Sequence, runtime_checkable

from ..domain.analysis import AnalysisSnapshot
from ..domain.answer import Claim, GroundedAnswer
from ..domain.attachment import Attachment
from ..domain.events import Event, EventType
from ..domain.evidence import EvidenceRecord, EvidenceStatus
from ..domain.evidence_text import EvidenceFullText
from ..domain.message import Message
from ..domain.observation import Observation
from ..domain.run import Run
from ..domain.runtime import RuntimeBinding
from ..domain.session import Session
from ..domain.usage import RuntimeUsageEvent


@runtime_checkable
class SessionStore(Protocol):
    async def add(self, session: Session, *, client_session_id: str | None = None) -> None: ...
    async def get(self, session_id: str, *, owner_id: str) -> Session | None: ...
    async def get_unscoped(self, session_id: str) -> Session | None:
        """For internal callers that already hold an authorised capability."""
    async def get_for_admission(
        self, session_id: str, *, owner_id: str, lock_timeout_ms: int
    ) -> Session | None:
        """Read an owned session while serializing message admissions for it.

        Holds the session until the transaction ends, so a second process
        re-checks idempotency and the active-run cap only after the first has
        made its decision durable. Raises ``AdmissionBusy`` (retryable) when the
        session stays held past ``lock_timeout_ms``; how the database reports
        that is the store's business, never the caller's.
        """
    async def find_by_client_id(self, owner_id: str, client_session_id: str) -> Session | None: ...
    async def update(self, session: Session, *, expected_version: int) -> None:
        """Optimistic update. Raises ``Conflict`` if the version moved."""
    async def list_for_owner(self, owner_id: str, *, limit: int, offset: int) -> Sequence[Session]: ...


@runtime_checkable
class MessageStore(Protocol):
    async def add(self, message: Message) -> None: ...
    async def get(self, message_id: str) -> Message | None: ...
    async def find_by_client_id(self, session_id: str, client_message_id: str) -> Message | None: ...
    async def list_for_session(
        self, session_id: str, *, after_sequence: int = 0, limit: int = 100
    ) -> Sequence[Message]: ...
    async def list_before(
        self, session_id: str, *, before_sequence: int, limit: int
    ) -> Sequence[Message]:
        """The ``limit`` messages immediately before ``before_sequence``, oldest first."""
    async def next_sequence(self, session_id: str) -> int: ...
    async def append_part(
        self, message_id: str, index: int, part_type: str, content: dict[str, Any]
    ) -> str:
        """Append one bounded assistant chunk. Returns the part id."""


@runtime_checkable
class RunStore(Protocol):
    async def add(self, run: Run) -> None: ...
    async def get(self, run_id: str) -> Run | None: ...
    async def update(self, run: Run, *, expected_version: int) -> None: ...
    async def list_for_session(self, session_id: str, *, limit: int = 50) -> Sequence[Run]: ...
    async def find_admitted_for_message(
        self, session_id: str, trigger_message_id: str
    ) -> Run | None:
        """The run a message was admitted as (not a recovery of it), by key."""
    async def list_non_terminal(self, *, limit: int = 1000) -> Sequence[Run]: ...
    async def request_cancel(self, run_id: str) -> bool: ...
    async def cancel_requested(self, run_id: str) -> bool: ...


@runtime_checkable
class AnalysisStore(Protocol):
    async def add(self, snapshot: AnalysisSnapshot) -> None: ...
    async def get(self, analysis_id: str, *, session_id: str) -> AnalysisSnapshot | None: ...
    async def find_by_idempotency_key(
        self, session_id: str, idempotency_key: str
    ) -> AnalysisSnapshot | None: ...
    async def list_for_session(self, session_id: str, *, limit: int = 50) -> Sequence[AnalysisSnapshot]: ...


@runtime_checkable
class ObservationStore(Protocol):
    async def add(self, observation: Observation, *, analysis_id: str | None = None) -> None: ...
    async def get(self, observation_id: str, *, session_id: str) -> Observation | None: ...
    async def list_for_run(self, run_id: str) -> Sequence[Observation]: ...
    async def list_for_analysis(self, analysis_id: str) -> Sequence[Observation]: ...


@runtime_checkable
class EvidenceTextStore(Protocol):
    async def get(self, evidence_id: str, *, session_id: str) -> EvidenceFullText | None: ...
    async def add_if_absent(self, full_text: EvidenceFullText) -> EvidenceFullText: ...


@runtime_checkable
class EvidenceStore(Protocol):
    async def add(self, record: EvidenceRecord) -> None: ...
    async def add_if_absent(self, record: EvidenceRecord) -> EvidenceRecord: ...
    async def get(self, evidence_id: str, *, session_id: str) -> EvidenceRecord | None: ...
    async def find_by_dedupe_key(self, session_id: str, dedupe_key: str) -> EvidenceRecord | None: ...
    async def set_status(
        self, evidence_id: str, status: EvidenceStatus, *, reason: str | None = None
    ) -> None: ...
    async def list_for_session(
        self, session_id: str, *, status: EvidenceStatus | None = None, limit: int = 50, offset: int = 0
    ) -> Sequence[EvidenceRecord]: ...


@runtime_checkable
class AnswerStore(Protocol):
    async def add(self, answer: GroundedAnswer) -> None: ...
    async def get(self, answer_id: str, *, session_id: str) -> GroundedAnswer | None: ...
    async def get_for_run(self, run_id: str) -> GroundedAnswer | None: ...
    async def candidate_generations(self, run_id: str) -> int: ...
    async def claims_for(self, answer_id: str) -> Sequence[Claim]: ...
    async def claim_id_exists(self, claim_id: str) -> bool: ...


@runtime_checkable
class RuntimeBindingStore(Protocol):
    async def add(self, binding: RuntimeBinding) -> None: ...
    async def get(self, binding_id: str) -> RuntimeBinding | None: ...
    async def active_for_session(self, session_id: str) -> RuntimeBinding | None: ...
    async def set_status(self, binding_id: str, status: str, *, now: datetime) -> None: ...


@runtime_checkable
class RuntimeUsageStore(Protocol):
    async def add(self, event: RuntimeUsageEvent) -> None: ...
    async def list_for_run(self, run_id: str) -> Sequence[RuntimeUsageEvent]: ...


@runtime_checkable
class ToolCallStore(Protocol):
    async def finish(
        self, call_id: str, *, status: str, error_code: str | None,
        observation_ids: list[str], duration_ms: int, now: datetime,
    ) -> None: ...
    async def count_for_run(self, run_id: str) -> int: ...
    async def duplicate_count(self, run_id: str, tool_name: str, arguments_sha256: str) -> int: ...
    async def list_for_run(self, run_id: str) -> Sequence[dict[str, Any]]: ...
    async def try_reserve(
        self, *, call_id: str, session_id: str, run_id: str, tool_name: str,
        arguments_sha256: str, now: datetime, max_calls: int | None, max_identical: int,
    ) -> bool: ...
    async def record_denied(
        self, *, call_id: str, session_id: str, run_id: str, tool_name: str,
        arguments_sha256: str, error_code: str, now: datetime,
    ) -> None: ...


@runtime_checkable
class AttachmentStore(Protocol):
    async def add(self, attachment: Attachment) -> None: ...
    async def get(self, attachment_id: str, *, owner_id: str) -> Attachment | None: ...


@runtime_checkable
class OutboxReader(Protocol):
    """Read side of the outbox, used by the SSE dispatcher (plan section 13.3)."""

    async def read_after(
        self, session_id: str, after_sequence: int, *, limit: int = 200
    ) -> Sequence[Event]: ...
    async def mark_dispatched(self, event_ids: Sequence[str], *, now: datetime) -> None: ...
    async def latest_sequence(self, session_id: str) -> int: ...


@runtime_checkable
class UnitOfWork(Protocol):
    """One transaction. State changes and their events commit together.

    ``emit`` queues an event; sequences are assigned from the session counter at
    flush time, inside the same transaction, which is what makes the feed's
    ordering an actual guarantee rather than a hope about wall-clock time.
    """

    sessions: SessionStore
    messages: MessageStore
    runs: RunStore
    analyses: AnalysisStore
    observations: ObservationStore
    evidence: EvidenceStore
    #: What was read of a record's full text, and its passages (#43).
    evidence_text: EvidenceTextStore
    #: Frozen activity screenings attached to sessions (#44).
    screenings: Any
    answers: AnswerStore
    #: Every draft a run submitted, with what the server made of it (#47).
    answer_drafts: Any
    #: The figures drawn beside an answer, as specs (0035).
    answer_figures: Any
    #: How an answer was released, under release_gate_v1 (#47).
    answer_releases: Any
    #: What a run ended with, under a declared release policy (#47).
    run_results: Any
    runtime_bindings: RuntimeBindingStore
    runtime_usage: RuntimeUsageStore
    tool_calls: ToolCallStore
    #: What the workspace's model key has spent today (ADR 0015).
    spend: Any
    attachments: AttachmentStore
    reports: Any
    investigations: Any
    #: ScientificCaseV1 snapshots, their event log and run dossiers (ADR 0012).
    scientific_cases: Any
    #: Skill drafts awaiting expert review (W9-11).
    skill_drafts: Any
    session_settings: Any
    run_configuration_snapshots: Any

    def emit(
        self, *, session_id: str, type: EventType, entity_type: str, entity_id: str,
        run_id: str | None = None, entity_version: int = 1, payload: dict[str, Any] | None = None,
    ) -> None: ...

    async def commit(self) -> None: ...
    async def rollback(self) -> None: ...


@runtime_checkable
class Database(Protocol):
    def unit_of_work(self) -> Any:
        """Async context manager yielding a :class:`UnitOfWork`."""

    def outbox(self) -> OutboxReader: ...
    async def create_schema(self) -> None: ...
    async def dispose(self) -> None: ...
