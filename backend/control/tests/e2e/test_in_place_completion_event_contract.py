"""A run answered at admission completes with one consistent event record (model-council review 2026-12-30).

Three admission-time answers (a clarification or refusal, a stored-field lookup
and a figure command) wrote the run's two state changes themselves and emitted
``run.completed`` by hand. The run row had moved to version 3 (queued, running,
completed) while the event said ``entity_version = 1``, because the hand-written
``emit`` carried no version. Every other terminal path goes through
``application/runs/transitions.advance``, which stamps the version it wrote.

The contract all three share: ``message.created`` first, then ``run.completed``
carrying the version the run row holds, and no ``run.started`` (these runs never
reached a worker).
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


async def _events_of(client, session_id: str, run_id: str) -> list[dict]:
    listing = (await client.get(
        f"/v1/sessions/{session_id}/events:list", params={"limit": 500}, headers=AUTH,
    )).json()["events"]
    return [event for event in listing if event.get("run_id") == run_id]


async def _assert_contract(db, client, session_id: str, run: dict) -> None:
    assert run["status"] == "completed", run
    events = await _events_of(client, session_id, run["run_id"])
    types = [event["type"] for event in events]
    assert "run.started" not in types, types
    assert types.index("message.created") < types.index("run.completed"), types
    completed = next(event for event in events if event["type"] == "run.completed")
    async with db.unit_of_work() as uow:
        stored = await uow.runs.get(run["run_id"])
    assert completed["entity_version"] == stored.version, (
        f"the event says version {completed['entity_version']}, the run row holds {stored.version}"
    )
    assert completed["payload"].get("intent") == stored.intent.value


async def test_a_clarification_completes_with_the_runs_own_version(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        run = await _post(client, session_id, "hello")
        await _assert_contract(db, client, session_id, run)


async def test_a_stored_field_lookup_completes_with_the_runs_own_version(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        run = await _post(client, session_id, "What is the hERG score?")
        await _assert_contract(db, client, session_id, run)


async def test_a_figure_command_completes_with_the_runs_own_version(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "What is the hERG score?")
        run = await _post(client, session_id, "Đổi sang dạng bảng")
        await _assert_contract(db, client, session_id, run)
