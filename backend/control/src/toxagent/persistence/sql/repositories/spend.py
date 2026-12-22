"""The daily ledger of what the workspace's model key has spent (ADR 0015).

One row per user per UTC day, and one for the workspace as a whole. A run is
reserved by a conditional ``UPDATE``, so two requests cannot both take the last
place: PostgreSQL re-reads the condition after waiting on the row lock, and
SQLite serialises writers. The ledger does not reference sessions or runs, so
deleting a session gives nothing back.
"""
from __future__ import annotations

from sqlalchemy import and_, select, update
from sqlalchemy.ext.asyncio import AsyncConnection

from ...schema import ai_usage_daily

#: The workspace's own row. ``*`` cannot be a user's subject id: an identity
#: provider's subject and a static token's name are never this.
WORKSPACE = "*"


class SqlSpendLedger:
    def __init__(self, conn: AsyncConnection) -> None:
        self._conn = conn

    async def reserve_run(
        self, owner_id: str, day: str, *, max_runs: int, max_tokens: int,
    ) -> str | None:
        """Count one run against ``owner_id``'s day.

        Returns ``None`` when reserved, else the limit that is used up:
        ``"runs"`` or ``"tokens"``. A limit of 0 is no limit.
        """
        await self._ensure(owner_id, day)
        conditions = [ai_usage_daily.c.owner_id == owner_id, ai_usage_daily.c.day == day]
        if max_runs:
            conditions.append(ai_usage_daily.c.runs < max_runs)
        if max_tokens:
            conditions.append(ai_usage_daily.c.tokens < max_tokens)
        result = await self._conn.execute(
            update(ai_usage_daily)
            .where(and_(*conditions))
            .values(runs=ai_usage_daily.c.runs + 1)
        )
        if result.rowcount:
            return None
        used = await self.used(owner_id, day)
        return "runs" if max_runs and used[0] >= max_runs else "tokens"

    async def add_tokens(self, owner_id: str, day: str, tokens: int) -> None:
        """Count tokens a provider reported, for the user and for the workspace.

        The user's row first and the workspace's second, the order admission
        takes them in, so the two cannot deadlock.
        """
        for row in (owner_id, WORKSPACE):
            await self._ensure(row, day)
            await self._conn.execute(
                update(ai_usage_daily)
                .where(and_(ai_usage_daily.c.owner_id == row, ai_usage_daily.c.day == day))
                .values(tokens=ai_usage_daily.c.tokens + tokens)
            )

    async def used(self, owner_id: str, day: str) -> tuple[int, int]:
        """``(runs, tokens)`` counted for one row on one day."""
        row = (await self._conn.execute(
            select(ai_usage_daily.c.runs, ai_usage_daily.c.tokens)
            .where(and_(ai_usage_daily.c.owner_id == owner_id, ai_usage_daily.c.day == day))
        )).first()
        return (row.runs, row.tokens) if row else (0, 0)

    async def _ensure(self, owner_id: str, day: str) -> None:
        if self._conn.dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as dialect_insert
        else:
            from sqlalchemy.dialects.sqlite import insert as dialect_insert
        await self._conn.execute(
            dialect_insert(ai_usage_daily)
            .values(owner_id=owner_id, day=day, runs=0, tokens=0)
            .on_conflict_do_nothing(index_elements=["owner_id", "day"])
        )
