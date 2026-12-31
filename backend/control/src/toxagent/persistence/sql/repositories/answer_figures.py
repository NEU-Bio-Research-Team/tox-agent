"""The figures drawn beside an answer, as specs (0035)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncConnection

from ...schema import answer_figures
from .. import mapping as m


class SqlAnswerFigureStore:
    """A figure is never edited. Changing one adds a revision that supersedes
    the old (``replace``); removing one marks it (``remove``). Both leave the
    earlier rows, so what a reader was shown can still be told."""

    def __init__(self, conn: AsyncConnection) -> None:
        self._conn = conn

    async def add(
        self, *, figure_id: str, session_id: str, answer_id: str, kind: str,
        spec: dict[str, Any], created_by: str, now: datetime, revision: int = 1,
        supersedes_id: str | None = None,
    ) -> None:
        await self._conn.execute(insert(answer_figures).values(
            id=figure_id, session_id=session_id, answer_id=answer_id, kind=kind, spec=spec,
            status="active", revision=revision, supersedes_id=supersedes_id,
            created_by=created_by, created_at=now,
        ))

    async def get(self, figure_id: str, *, answer_id: str) -> dict[str, Any] | None:
        row = (await self._conn.execute(
            select(answer_figures).where(answer_figures.c.id == figure_id,
                                         answer_figures.c.answer_id == answer_id)
        )).mappings().first()
        return self._row(row) if row else None

    async def list_for_answer(self, answer_id: str, *, include_history: bool = False
                              ) -> Sequence[dict[str, Any]]:
        query = select(answer_figures).where(answer_figures.c.answer_id == answer_id)
        if not include_history:
            query = query.where(answer_figures.c.status == "active")
        rows = (await self._conn.execute(
            query.order_by(answer_figures.c.created_at, answer_figures.c.id))).mappings().all()
        return [self._row(row) for row in rows]

    async def set_status(self, figure_id: str, status: str) -> None:
        await self._conn.execute(
            update(answer_figures).where(answer_figures.c.id == figure_id).values(status=status))

    @staticmethod
    def _row(row) -> dict[str, Any]:
        return {**dict(row), "created_at": m.utc(row["created_at"]).isoformat()}
