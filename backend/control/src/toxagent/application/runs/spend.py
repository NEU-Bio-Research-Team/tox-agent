"""Daily caps on the workspace's model key (ADR 0015).

The key is the operator's and every user's run spends it, so an agent run is
refused at admission once the user's or the workspace's day is used up. Tokens
are counted as the provider reports them, so the runs already admitted when a
token cap is reached still finish: the overshoot is at most what those runs use.
A spending limit set at the provider is the backstop behind this one.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ...domain.errors import SpendCapReached
from ...persistence.sql.repositories.spend import WORKSPACE
from ...platform.config import SpendSettings


def day_of(moment: datetime) -> str:
    """The ledger day: the UTC calendar date."""
    return moment.astimezone(timezone.utc).date().isoformat()


def _resets_at(moment: datetime) -> str:
    tomorrow = moment.astimezone(timezone.utc).date() + timedelta(days=1)
    return f"{tomorrow.isoformat()}T00:00:00+00:00"


async def reserve_agent_run(uow, *, owner_id: str, caps: SpendSettings, now: datetime) -> None:
    """Count one agent run, or raise ``SpendCapReached``.

    Called inside the admission transaction: a refusal rolls back both rows and
    everything else the request had written.
    """
    day = day_of(now)
    limits = (
        ("user", owner_id, caps.daily_runs_per_user, caps.daily_tokens_per_user),
        ("workspace", WORKSPACE, caps.daily_runs_workspace, caps.daily_tokens_workspace),
    )
    for scope, row, max_runs, max_tokens in limits:
        used_up = await uow.spend.reserve_run(
            row, day, max_runs=max_runs, max_tokens=max_tokens
        )
        if used_up is None:
            continue
        whose = "your" if scope == "user" else "the workspace's"
        raise SpendCapReached(
            f"{whose} daily limit of {used_up} for the assistant is used up; "
            "it resets at 00:00 UTC. Predictions are not affected.",
            scope=scope, limit=used_up, resets_at=_resets_at(now),
        )
