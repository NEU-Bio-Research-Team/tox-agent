"""The prompt's "recent messages" are the latest ones, however long the session (model-council review 2026-12-30).

The gateway used to read the first page of 100 messages in ascending order and
the prompt renderer then kept the last 12 of that page. In a session of 125
messages the model was shown messages 89-100 instead of 113-124.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from toxagent.application.policy import Actor
from toxagent.application.runs.scheduler import RunContext
from toxagent.domain.message import Message, PartType, Role
from toxagent.domain.run import Intent, Lane, Run
from toxagent.domain.session import Session
from toxagent.harness.gateway import AgentRuntimeGateway
from toxagent.platform.config import RuntimeSettings
from toxagent.tools.registry import ToolRegistry

pytestmark = pytest.mark.anyio

ACTOR = Actor(subject_id="user-1")


async def _long_session(db, *, messages: int):
    """``messages`` user messages, the last of which triggers the run."""
    now = datetime.now(timezone.utc)
    session = Session.create(ACTOR.subject_id, now=now)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        trigger = None
        for sequence in range(1, messages + 1):
            message = Message.create(
                session.id, Role.USER, sequence, now=now,
                parts=((PartType.TEXT, {"text": f"turn-{sequence:03d}"}),),
            )
            await uow.messages.add(message)
            trigger = message
        run = Run.create(session.id, trigger.id, Lane.AGENTIC, Intent.DECISION_SUPPORT, now=now)
        await uow.runs.add(run)
        await uow.commit()
    return session, run


async def _prompt(db, session, run) -> str:
    gateway = AgentRuntimeGateway(
        db, registry=ToolRegistry(), provider=None, settings=RuntimeSettings(),
    )
    context = RunContext(
        actor=ACTOR, session_id=session.id, run_id=run.id, intent=Intent.DECISION_SUPPORT,
    )
    return (await gateway._prepare_context(context)).system_prompt


async def test_a_125_message_session_shows_the_twelve_messages_before_the_trigger(db):
    session, run = await _long_session(db, messages=125)

    prompt = await _prompt(db, session, run)

    shown = [n for n in range(1, 126) if f"turn-{n:03d}" in prompt]
    # The trigger (125) is the turn itself, not history; the twelve before it are.
    assert shown == list(range(113, 125))


async def test_a_short_session_still_shows_everything_before_the_trigger(db):
    session, run = await _long_session(db, messages=5)

    prompt = await _prompt(db, session, run)

    assert [n for n in range(1, 6) if f"turn-{n:03d}" in prompt] == [1, 2, 3, 4]
