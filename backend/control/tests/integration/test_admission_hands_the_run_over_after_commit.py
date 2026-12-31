"""Admission's two ordering promises (model-council review 2026-12-30).

``SubmitMessage.execute`` is one long method, and splitting it into steps must not move
either of these:

* a run is handed to the scheduler only after the transaction that created it has
  committed, so a worker that starts at once finds the run, the message and the job;
* a request answered at admission (a clarification, a refusal, a lookup) never reaches
  the scheduler at all, because there is nothing for a worker to do.

The first is observed on the engine: ``submit`` records how many transactions had committed
when it was called. (A second connection would see only committed rows, but opening one
means naming the database, and this suite runs on SQLite locally and on PostgreSQL in CI.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from sqlalchemy import event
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
    """Records how many transactions had committed at the instant ``submit`` was called."""

    commits: list[int]
    seen: list[dict] = field(default_factory=list)

    def submit(self, context: RunContext, epoch: int | None = None) -> None:
        self.seen.append({"context": context, "commits": len(self.commits)})


def _count_commits(db) -> list[int]:
    commits: list[int] = []
    event.listen(db.engine.sync_engine, "commit", lambda connection: commits.append(1))
    return commits


async def _session(db) -> Session:
    session = Session.create(ACTOR.subject_id, now=datetime.now(timezone.utc))
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.commit()
    return session


async def test_the_scheduler_is_given_a_run_that_is_already_committed(db):
    session = await _session(db)
    commits = _count_commits(db)
    scheduler = _ObservingScheduler(commits)
    service = SubmitMessage(db, PolicySettings(), scheduler)

    accepted = await service.execute(
        actor=ACTOR, session_id=session.id, submission=MessageSubmission(smiles="CCO"),
    )

    (handed,) = scheduler.seen
    assert handed["context"].run_id == accepted.run_id
    assert handed["context"].intent is Intent.ANALYSIS
    # One admission transaction, and it had committed when the scheduler was called.
    assert handed["commits"] == 1, "the scheduler was handed the run before its transaction committed"
    # What it committed is the run and the message that triggered it.
    async with db.unit_of_work() as uow:
        run = await uow.runs.get(accepted.run_id)
        assert run is not None
        assert await uow.messages.get(run.trigger_message_id) is not None


async def test_a_request_answered_at_admission_never_reaches_the_scheduler(db):
    session = await _session(db)
    scheduler = _ObservingScheduler(_count_commits(db))
    service = SubmitMessage(db, PolicySettings(), scheduler)

    accepted = await service.execute(
        actor=ACTOR, session_id=session.id, submission=MessageSubmission(text="hello"),
    )

    assert accepted.run_status.value == "completed"
    assert scheduler.seen == []
