"""A recovery run inherits what its original settled, read from the database (model-council review 2026-12-30).

The scheduler used to build the recovery's context by copying the context the
original run was *admitted* with. Both handlers settle things after admission
and keep the result in a local copy (``dataclasses.replace``) or in the
database, never on the scheduler's object:

* a report build's id (the handler created the build, the scheduler's context
  still says ``report_build_id=None``), so the recovery created a second build;
* a new molecule's subject (the snapshot resolved the pending subject to an
  analysis, the scheduler's context still says "pending, no analysis"), so the
  recovery asked about a subject that no longer matches what was stored.

The recovery must take both from the original run's durable records, inside the
transaction that creates it.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest
from toxagent.application.policy import Actor
from toxagent.application.prediction.create_analysis import CreateAnalysis
from toxagent.application.runs.scheduler import RunContext, RunScheduler
from toxagent.application.runs.transitions import advance
from toxagent.domain.message import Message, PartType, Role
from toxagent.domain.run import Intent, Lane, Run, RunStatus
from toxagent.domain.runtime import RuntimeBinding, RuntimeCapabilities, RuntimeKind
from toxagent.domain.session import Session
from toxagent.domain.subject import RunSubjectBinding, SubjectKind, pending_analysis_binding
from toxagent.harness.gateway import AgentRuntimeGateway
from toxagent.platform.config import PolicySettings, RuntimeSettings
from toxagent.tools.registry import ToolRegistry

from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio

ACTOR = Actor(subject_id="user-1")


async def _bound_run(db, *, intent: Intent, lane: Lane) -> tuple[Session, Run]:
    """A run the runtime has already bound to, which is what makes it recoverable."""
    now = datetime.now(timezone.utc)
    session = Session.create(ACTOR.subject_id, now=now)
    message = Message.create(
        session.id, Role.USER, 1, now=now, parts=((PartType.TEXT, {"text": "analyse"}),),
    )
    run = Run.create(session.id, message.id, lane, intent, now=now)
    # A real row: PostgreSQL enforces runs.runtime_binding_id -> runtime_bindings.id,
    # SQLite does not, and CI runs this suite on PostgreSQL.
    binding = RuntimeBinding.create(
        session_id=session.id, runtime_kind=RuntimeKind.SCRIPTED, runtime_version="test",
        runtime_session_id="rts_recovery_test", provider_id="scripted", model_id="scripted",
        profile_hash="test-profile", tool_schema_hash="test-tools",
        system_prompt_hash="test-prompt", capabilities=RuntimeCapabilities(), now=now,
    )
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.messages.add(message)
        await uow.runs.add(run)
        await uow.runtime_bindings.add(binding)
        run = await advance(
            uow, run, RunStatus.RUNNING, runtime_binding_id=binding.id, emit=False,
        )
        await uow.commit()
    return session, run


def _gateway(db, predictor) -> AgentRuntimeGateway:
    return AgentRuntimeGateway(
        db, registry=ToolRegistry(), provider=None, settings=RuntimeSettings(),
        create_analysis=CreateAnalysis(db, predictor.client(), PolicySettings()),
    )


async def _lose_the_runtime(db, original_context: RunContext) -> RunContext:
    """Settle the original as the scheduler does when the runtime is lost."""
    outcome = await RunScheduler(db)._terminate(
        original_context, RunStatus.FAILED, "runtime_unavailable", "the runtime was lost",
    )
    assert outcome is not None, "the original run was not recoverable"
    recovery_context, _epoch = outcome
    return recovery_context


async def test_a_recovered_report_build_continues_the_build_the_first_attempt_made(db):
    predictor = StubPredictor()
    session, run = await _bound_run(db, intent=Intent.BUILD_REPORT, lane=Lane.AGENTIC)
    gateway = _gateway(db, predictor)
    analysis = await CreateAnalysis(db, predictor.client(), PolicySettings()).execute(
        actor=ACTOR, session_id=session.id, run_id=run.id, smiles=ASPIRIN, owns_run=False,
    )
    # The scheduler holds the context the run was admitted with. The handler
    # creates the build and keeps its id in a local copy only.
    admitted = RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.BUILD_REPORT,
        analysis_id=analysis.snapshot.id,
    )
    first_build_id = await gateway.ensure_report_build(admitted)

    recovery_context = await _lose_the_runtime(db, admitted)

    assert recovery_context.report_build_id == first_build_id
    assert await gateway.ensure_report_build(recovery_context) == first_build_id
    async with db.unit_of_work() as uow:
        builds = await uow.reports.list_builds_for_session(session.id)
    assert [b.id for b in builds] == [first_build_id]
    assert builds[0].run_id == recovery_context.run_id, (
        "the build must belong to the run that is now carrying it"
    )


async def test_a_recovered_new_molecule_run_keeps_the_subject_its_snapshot_resolved(db):
    predictor = StubPredictor()
    session, run = await _bound_run(db, intent=Intent.DECISION_SUPPORT, lane=Lane.MIXED)
    pending = pending_analysis_binding(ASPIRIN)
    async with db.unit_of_work() as uow:
        await uow.run_configuration_snapshots.add(
            run.id, predictor_bindings={}, now=datetime.now(timezone.utc),
            subject_binding=pending.to_dict(),
        )
        await uow.commit()
    gateway = _gateway(db, predictor)
    admitted = RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.DECISION_SUPPORT,
        text="Is aspirin a hERG blocker?", smiles=ASPIRIN, needs_snapshot_first=True,
        subject=pending.to_dict(),
    )
    # What `AgentRuntimeGateway.execute` does before it reaches the runtime.
    await gateway.snapshot_before_runtime(admitted)
    settled = await gateway._resolve_pending_subject(admitted)
    resolved = RunSubjectBinding.from_dict(settled.subject)
    assert resolved.kind is SubjectKind.ANALYSIS and not resolved.pending_snapshot

    recovery_context = await _lose_the_runtime(db, admitted)

    assert recovery_context.needs_snapshot_first is False
    assert recovery_context.analysis_id == settled.analysis_id
    assert RunSubjectBinding.from_dict(recovery_context.subject) == resolved
    async with db.unit_of_work() as uow:
        stored = await uow.run_configuration_snapshots.get(recovery_context.run_id)
    assert stored is not None, "the recovery run has no configuration record"
    assert RunSubjectBinding.from_dict(stored["subject_binding"]) == resolved


async def test_a_recovery_of_a_run_that_settled_nothing_is_unchanged(db):
    """No build, no resolved subject: the recovery is the original's context, as before."""
    session, run = await _bound_run(db, intent=Intent.DECISION_SUPPORT, lane=Lane.AGENTIC)
    admitted = RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.DECISION_SUPPORT,
        text="What is hERG?",
    )

    recovery_context = await _lose_the_runtime(db, admitted)

    assert replace(recovery_context, run_id=run.id) == replace(admitted, needs_snapshot_first=False)


async def test_a_build_is_found_by_its_run_however_many_later_builds_the_session_has(db):
    """The lookups that recovery relies on are by key, not by the newest page of builds."""
    from datetime import timedelta

    from tests.support.reports import seed_report_build

    predictor = StubPredictor()
    session, run = await _bound_run(db, intent=Intent.BUILD_REPORT, lane=Lane.AGENTIC)
    analysis = await CreateAnalysis(db, predictor.client(), PolicySettings()).execute(
        actor=ACTOR, session_id=session.id, run_id=run.id, smiles=ASPIRIN, owns_run=False,
    )
    first_moment = datetime.now(timezone.utc)
    first = await seed_report_build(
        db, session_id=session.id, run_id=run.id, analysis_id=analysis.snapshot.id,
        now=first_moment,
    )
    for offset in range(1, 56):
        _, later_run = await _bound_run(db, intent=Intent.BUILD_REPORT, lane=Lane.AGENTIC)
        # Builds of other sessions are irrelevant; later builds of this one are what matter.
        async with db.unit_of_work() as uow:
            await uow.runs.update(
                replace(later_run, session_id=session.id, trigger_message_id=run.trigger_message_id),
                expected_version=later_run.version,
            )
            await uow.commit()
        await seed_report_build(
            db, session_id=session.id, run_id=later_run.id, analysis_id=analysis.snapshot.id,
            now=first_moment + timedelta(minutes=offset),
        )

    gateway = _gateway(db, predictor)
    context = RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.BUILD_REPORT,
        analysis_id=analysis.snapshot.id,
    )
    assert await gateway.ensure_report_build(context) == first.id
