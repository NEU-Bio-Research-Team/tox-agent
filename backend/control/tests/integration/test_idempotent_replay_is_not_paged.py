"""A repeated client_message_id finds its run by key, not by page (model-council review 2026-12-30).

``SubmitMessage._replay`` used to look for the original run inside the 50 most
recent runs of the session. A client that retried after 50 newer runs had been
created got ``Conflict`` (HTTP 409) although the run was still on record. The
lookup is by session and trigger message; how many runs came after it is not
part of the question.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest
from toxagent.application.conversation.submit_message import MessageSubmission, SubmitMessage
from toxagent.application.policy import Actor
from toxagent.application.runs.scheduler import RunContext
from toxagent.domain.message import Message, Role
from toxagent.domain.run import Intent, Lane, Run
from toxagent.domain.session import Session
from toxagent.platform.config import PolicySettings

pytestmark = pytest.mark.anyio

ACTOR = Actor(subject_id="user-1")
NOW = datetime(2026, 12, 30, 9, 0, tzinfo=timezone.utc)
CLIENT_ID = "retry-after-a-dropped-response"


@dataclass
class _RecordingScheduler:
    submitted: list[RunContext] = field(default_factory=list)

    def submit(self, context: RunContext, epoch: int | None = None) -> None:
        self.submitted.append(context)


async def _session(db) -> Session:
    session = Session.create(ACTOR.subject_id, now=NOW)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.commit()
    return session


async def _newer_runs(db, session: Session, after: Run, count: int) -> None:
    """``count`` runs created after ``after``, each with its own trigger message."""
    async with db.unit_of_work() as uow:
        for offset in range(count):
            moment = after.created_at + timedelta(minutes=1 + offset)
            sequence = await uow.messages.next_sequence(session.id)
            message = Message.create(session.id, Role.USER, sequence, now=moment)
            await uow.messages.add(message)
            await uow.runs.add(
                Run.create(session.id, message.id, Lane.AGENTIC, Intent.DECISION_SUPPORT, now=moment)
            )
        await uow.commit()


def _service(db) -> SubmitMessage:
    return SubmitMessage(db, PolicySettings(), _RecordingScheduler())


def _submission() -> MessageSubmission:
    return MessageSubmission(client_message_id=CLIENT_ID, smiles="CCO")


async def test_a_replay_after_more_than_fifty_newer_runs_still_returns_the_original(db):
    session = await _session(db)
    service = _service(db)
    first = await service.execute(actor=ACTOR, session_id=session.id, submission=_submission())
    async with db.unit_of_work() as uow:
        original = await uow.runs.get(first.run_id)
    await _newer_runs(db, session, original, 55)

    again = await service.execute(actor=ACTOR, session_id=session.id, submission=_submission())

    assert again.duplicate_of == first.message_id
    assert again.run_id == first.run_id
    assert again.message_id == first.message_id


async def test_a_replay_reports_the_original_run_even_when_a_recovery_run_exists(db):
    session = await _session(db)
    service = _service(db)
    first = await service.execute(actor=ACTOR, session_id=session.id, submission=_submission())
    async with db.unit_of_work() as uow:
        original = await uow.runs.get(first.run_id)
        await uow.runs.add(
            Run.create(
                session.id, original.trigger_message_id, original.lane, original.intent,
                now=original.created_at + timedelta(minutes=1), recovery_of_run_id=original.id,
            )
        )
        await uow.commit()

    again = await service.execute(actor=ACTOR, session_id=session.id, submission=_submission())

    # Idempotency means the retry sees what the first call saw. The recovery
    # run is reachable through `recovery_of_run_id`; it is not a second answer
    # to the same request.
    assert again.run_id == first.run_id


async def test_a_replay_with_no_run_on_record_is_still_a_conflict(db):
    session = await _session(db)
    async with db.unit_of_work() as uow:
        message = Message.create(
            session.id, Role.USER, await uow.messages.next_sequence(session.id),
            now=NOW, client_message_id=CLIENT_ID,
        )
        await uow.messages.add(message)
        await uow.commit()

    from toxagent.domain.errors import Conflict

    with pytest.raises(Conflict, match="original run"):
        await _service(db).execute(actor=ACTOR, session_id=session.id, submission=_submission())
