"""The guard that makes SQLite refuse a string longer than its column."""
from __future__ import annotations

import pytest
from sqlalchemy import Column, MetaData, String, Table, insert, select
from sqlalchemy.ext.asyncio import create_async_engine

pytestmark = pytest.mark.anyio

table = Table("t", MetaData(), Column("name", String(8)), Column("note", String))


async def test_a_value_longer_than_its_column_is_refused_on_sqlite(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'x.db'}")
    async with engine.begin() as connection:
        await connection.run_sync(table.metadata.create_all)
        await connection.execute(insert(table).values(name="12345678", note="x" * 500))
        with pytest.raises(Exception, match="value too long for type character varying\\(8\\)"):
            await connection.execute(insert(table).values(name="123456789"))
        assert (await connection.execute(select(table.c.name))).scalars().all() == ["12345678"]
    await engine.dispose()
