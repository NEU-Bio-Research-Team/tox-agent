"""A turn that fails while it is being prepared leaves nothing behind (model-council review 2026-12-30).

Preparing a turn used to stash the run's contract, route decision and repair pins in
three dicts on the gateway, keyed by run id, for later phases to read. The clean-up sat
in a ``finally`` that only began *after* preparation, so a run refused there (its
deadline had passed) left three entries in a long-lived object: three expired runs left
three entries in each table.

The fix that was made first (clean up on every path) was replaced by removing the
tables: preparation now returns a ``PreparedTurn`` and the phases are handed it, so there
is nothing to forget. This test states the property rather than either mechanism: after
runs that were refused during preparation, no attribute of the gateway holds anything
keyed by a run id.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from toxagent.application.policy import Actor
from toxagent.application.runs.scheduler import RunContext
from toxagent.domain.errors import DeadlineExceeded
from toxagent.domain.message import Message, PartType, Role
from toxagent.domain.run import Intent, Lane, Run
from toxagent.domain.session import Session
from toxagent.harness.gateway import AgentRuntimeGateway
from toxagent.platform.config import RuntimeSettings
from toxagent.tools.registry import ToolRegistry

pytestmark = pytest.mark.anyio

ACTOR = Actor(subject_id="user-1")


async def _expired_run(db) -> RunContext:
    created = datetime.now(timezone.utc) - timedelta(days=2)
    session = Session.create(ACTOR.subject_id, now=created)
    message = Message.create(
        session.id, Role.USER, 1, now=created,
        parts=((PartType.TEXT, {"text": "Is this a hERG blocker? Cite studies."}),),
    )
    run = Run.create(session.id, message.id, Lane.AGENTIC, Intent.DECISION_SUPPORT, now=created)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.messages.add(message)
        await uow.runs.add(run)
        await uow.commit()
    return RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.DECISION_SUPPORT,
        text="Is this a hERG blocker? Cite studies.",
    )


def _state_keyed_by(gateway: AgentRuntimeGateway, run_ids: set[str]) -> dict[str, list[str]]:
    """Every attribute of the gateway that is a mapping with one of these run ids as a key."""
    return {
        name: sorted(set(value) & run_ids)
        for name, value in vars(gateway).items()
        if isinstance(value, dict) and set(value) & run_ids
    }


async def test_runs_refused_during_preparation_leave_no_per_run_state(db):
    gateway = AgentRuntimeGateway(
        db, registry=ToolRegistry(), provider=None, settings=RuntimeSettings(),
    )
    run_ids: set[str] = set()
    for _ in range(3):
        context = await _expired_run(db)
        run_ids.add(context.run_id)
        with pytest.raises(DeadlineExceeded):
            await gateway.execute(context)

    assert _state_keyed_by(gateway, run_ids) == {}
