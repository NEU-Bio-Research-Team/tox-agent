"""Daily caps on the workspace's model key (ADR 0015)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from toxagent.application.runs.spend import day_of, reserve_agent_run
from toxagent.domain.errors import SpendCapReached
from toxagent.platform.config import SpendSettings

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 23, 23, 30, tzinfo=timezone.utc)


def _caps(**overrides) -> SpendSettings:
    values = dict(daily_runs_per_user=0, daily_tokens_per_user=0,
                  daily_runs_workspace=0, daily_tokens_workspace=0)
    return SpendSettings(**{**values, **overrides})


async def _reserve(db, owner: str, caps: SpendSettings, now: datetime = NOW) -> None:
    async with db.unit_of_work() as uow:
        await reserve_agent_run(uow, owner_id=owner, caps=caps, now=now)
        await uow.commit()


async def _used(db, owner: str) -> tuple[int, int]:
    async with db.unit_of_work() as uow:
        return await uow.spend.used(owner, day_of(NOW))


async def test_the_users_run_cap_stops_that_user_only(db):
    caps = _caps(daily_runs_per_user=2)
    await _reserve(db, "a", caps)
    await _reserve(db, "a", caps)
    with pytest.raises(SpendCapReached) as refused:
        await _reserve(db, "a", caps)
    assert refused.value.detail["scope"] == "user" and refused.value.detail["limit"] == "runs"
    assert refused.value.detail["resets_at"] == "2026-12-24T00:00:00+00:00"
    await _reserve(db, "b", caps)
    assert await _used(db, "a") == (2, 0)


async def test_the_workspace_cap_rolls_back_the_users_reservation_too(db):
    caps = _caps(daily_runs_workspace=1)
    await _reserve(db, "a", caps)
    with pytest.raises(SpendCapReached) as refused:
        await _reserve(db, "b", caps)
    assert refused.value.detail["scope"] == "workspace"
    assert await _used(db, "b") == (0, 0)
    assert await _used(db, "*") == (1, 0)


async def test_reported_tokens_close_the_day_for_the_next_run(db):
    caps = _caps(daily_tokens_per_user=100)
    await _reserve(db, "a", caps)
    async with db.unit_of_work() as uow:
        await uow.spend.add_tokens("a", day_of(NOW), 150)
        await uow.commit()
    with pytest.raises(SpendCapReached) as refused:
        await _reserve(db, "a", caps)
    assert refused.value.detail["limit"] == "tokens"
    assert await _used(db, "*") == (1, 150)


async def test_a_new_day_starts_empty(db):
    caps = _caps(daily_runs_per_user=1)
    await _reserve(db, "a", caps)
    await _reserve(db, "a", caps, datetime(2026, 12, 24, 0, 1, tzinfo=timezone.utc))


async def test_zero_is_no_limit(db):
    for _ in range(3):
        await _reserve(db, "a", _caps())
