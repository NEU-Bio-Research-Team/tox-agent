"""A queued run keeps the subject it was bound to (#44).

The binding is written into the run's durable envelope when the run is
accepted. The worker that claims it later executes it with that binding --
not with whatever the session selects by then -- and a worker that predates
bindings leaves the run for one that understands it rather than running it
against the wrong subject.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from toxagent.application.policy import Actor
from toxagent.application.runs import envelope
from toxagent.application.runs.scheduler import RunContext, RunScheduler
from toxagent.application.runs.transitions import advance
from toxagent.domain.activity import TargetIdentity
from toxagent.domain.ids import SCREENING, new_id
from toxagent.domain.message import Message, Role
from toxagent.domain.run import Intent, Lane, Run, RunStatus
from toxagent.domain.session import Session
from toxagent.domain.subject import RunSubjectBinding, SubjectIdentity, SubjectKind


pytestmark = pytest.mark.anyio

NOW = datetime(2026, 9, 13, tzinfo=timezone.utc)
ACTOR = Actor(subject_id="user-1")


async def _seed(db, intent: Intent) -> RunContext:
    session = Session.create(ACTOR.subject_id, now=NOW)
    message = Message.create(session.id, Role.USER, 1, now=NOW)
    run = Run.create(session.id, message.id, Lane.AGENTIC, intent, now=NOW)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.messages.add(message)
        await uow.runs.add(run)
        await uow.commit()
    return RunContext(actor=ACTOR, session_id=session.id, run_id=run.id, intent=intent, text="q")


async def _abandon(db, context: RunContext) -> None:
    """A run its accepting replica wrote down and then died on: the job is on record and its
    lease has run out, so another replica may adopt it."""
    scheduler = RunScheduler(db)
    async with db.unit_of_work() as uow:
        await scheduler.enqueue(uow, context, now=datetime.now(timezone.utc) - timedelta(minutes=5))
        await uow.commit()


async def _status(db, run_id: str) -> RunStatus:
    async with db.unit_of_work() as uow:
        return (await uow.runs.get(run_id)).status


async def _until(predicate, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition never became true")


def _binding(target_id: str) -> RunSubjectBinding:
    return RunSubjectBinding(
        kind=SubjectKind.ACTIVITY_SCREENING, subject_ref={"screening_id": new_id(SCREENING)},
        identity=SubjectIdentity(canonical_smiles="CCO", target=TargetIdentity(target_id=target_id),
                                 assay_context="IC50|wild_type"),
    )


def _recording(db, seen: list[RunContext]):
    async def handler(context: RunContext) -> None:
        seen.append(context)
        async with db.unit_of_work() as uow:
            run = await uow.runs.get(context.run_id)
            await advance(uow, run, RunStatus.COMPLETED)
            await uow.commit()

    return handler


async def test_the_claiming_worker_runs_the_subject_bound_at_admission(db):
    seen: list[RunContext] = []
    bound = _binding("EGFR")
    context = replace(await _seed(db, Intent.DECISION_SUPPORT), subject=bound.to_dict())
    await _abandon(db, context)

    async with db.unit_of_work() as uow:
        job = await uow.run_jobs.get(context.run_id)
    assert job["envelope"]["v"] == 2
    assert job["envelope"]["subject"]["binding_sha256"] == bound.binding_sha256

    worker = RunScheduler(db)
    worker.register(Intent.DECISION_SUPPORT, _recording(db, seen))
    assert await worker.adopt() == 1
    await _until(lambda: _done(db, context.run_id))
    (executed,) = seen
    assert RunSubjectBinding.from_dict(executed.subject) == bound


async def test_a_worker_that_cannot_read_bindings_leaves_the_run(db, monkeypatch):
    seen: list[RunContext] = []
    context = replace(await _seed(db, Intent.DECISION_SUPPORT), subject=_binding("KCNH2").to_dict())
    await _abandon(db, context)

    old = RunScheduler(db)
    old.register(Intent.DECISION_SUPPORT, _recording(db, seen))
    monkeypatch.setattr(envelope, "ENVELOPE_VERSION", 1)
    assert await old.adopt() == 0
    await asyncio.sleep(0.05)
    assert seen == [] and await _status(db, context.run_id) is RunStatus.QUEUED

    monkeypatch.setattr(envelope, "ENVELOPE_VERSION", 2)
    current = RunScheduler(db)
    current.register(Intent.DECISION_SUPPORT, _recording(db, seen))
    assert await current.adopt() == 1
    await _until(lambda: _done(db, context.run_id))
    assert seen[0].subject["identity"]["target"]["target_id"] == "KCNH2"


async def _done(db, run_id: str) -> bool:
    return await _status(db, run_id) is RunStatus.COMPLETED
