"""Admission's two ordering promises (model-council review 2026-12-30).

``SubmitMessage.execute`` is one long method, and splitting it into steps must not move
either of these:

* a run is handed to the scheduler only after the transaction that created it has
  committed, so a worker that starts at once finds the run, the message and the job;
* a request answered at admission (a clarification, a refusal, a lookup) never reaches
  the scheduler at all, because there is nothing for a worker to do.

The first is observed from a second database connection inside ``submit``: it sees only
committed rows.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import pytest
from toxagent.application.conversation.submit_message import MessageSubmission, SubmitMessage
from toxagent.application.policy import Actor
from toxagent.application.runs.scheduler import RunContext
from toxagent.domain.run import Intent
from toxagent.domain.session import Session
from toxagent.platform.config import PolicySettings

from datetime import datetime, timezone

pytestmark = pytest.mark.anyio

ACTOR = Actor(subject_id="user-1")


@dataclass
class _ObservingScheduler:
    """Records what a second connection could see at the instant ``submit`` was called."""

    database_file: str
    seen: list[dict] = field(default_factory=list)

    def submit(self, context: RunContext, epoch: int | None = None) -> None:
        with sqlite3.connect(self.database_file) as other:
            visible = {
                "run": other.execute(
                    "select count(*) from runs where id = ?", (context.run_id,)
                ).fetchone()[0],
                "message": other.execute(
                    "select count(*) from messages where id = (select trigger_message_id from runs where id = ?)",
                    (context.run_id,),
                ).fetchone()[0],
                "queued_event": other.execute(
                    "select count(*) from event_outbox where run_id = ? and type = 'run.queued'",
                    (context.run_id,),
                ).fetchone()[0],
            }
        self.seen.append({"context": context, **visible})


async def _session(db) -> Session:
    session = Session.create(ACTOR.subject_id, now=datetime.now(timezone.utc))
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.commit()
    return session


async def test_the_scheduler_is_given_a_run_that_is_already_committed(db):
    session = await _session(db)
    scheduler = _ObservingScheduler(database_file=db.engine.url.database)
    service = SubmitMessage(db, PolicySettings(), scheduler)

    accepted = await service.execute(
        actor=ACTOR, session_id=session.id, submission=MessageSubmission(smiles="CCO"),
    )

    (handed,) = scheduler.seen
    assert handed["context"].run_id == accepted.run_id
    assert handed["context"].intent is Intent.ANALYSIS
    assert (handed["run"], handed["message"], handed["queued_event"]) == (1, 1, 1), (
        "the scheduler was handed the run before its transaction committed"
    )


async def test_a_request_answered_at_admission_never_reaches_the_scheduler(db):
    session = await _session(db)
    scheduler = _ObservingScheduler(database_file=db.engine.url.database)
    service = SubmitMessage(db, PolicySettings(), scheduler)

    accepted = await service.execute(
        actor=ACTOR, session_id=session.id, submission=MessageSubmission(text="hello"),
    )

    assert accepted.run_status.value == "completed"
    assert scheduler.seen == []
