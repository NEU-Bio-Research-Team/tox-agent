"""0031 drops the six tables nothing uses, and can be undone structurally.

Run against a real SQLite file through Alembic, not against the metadata: the
point is what the migration does to a database that already holds those tables
and rows, which is exactly the deployment the revision exists for.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

SERVICE_ROOT = Path(__file__).resolve().parents[2]

REVISION = "0031_drop_unused_kernel_tables"
BEFORE = "0030_session_ai_model"

DROPPED = {
    "cases",
    "case_revisions",
    "investigation_plans",
    "investigation_steps",
    "kernel_transitions",
    "concurrency_slots",
}


@pytest.fixture
def alembic_config(tmp_path, monkeypatch) -> tuple[Config, Path]:
    database = tmp_path / "migration.db"
    monkeypatch.setenv("TOXAGENT_ALEMBIC_URL", f"sqlite:///{database}")
    monkeypatch.delenv("TOXAGENT_DATABASE_URL", raising=False)
    config = Config(str(SERVICE_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(SERVICE_ROOT / "migrations"))
    return config, database


def _tables(database: Path) -> set[str]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {name for (name,) in rows}


def test_the_tables_and_their_rows_are_gone_after_upgrade(alembic_config):
    config, database = alembic_config
    command.upgrade(config, BEFORE)
    assert DROPPED <= _tables(database)  # 0004 and 0015 created them
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO concurrency_slots VALUES "
            "('global', 'x', 0, 'run_1', 'w1', '2026-01-01', '2026-01-01')"
        )

    command.upgrade(config, REVISION)

    assert not DROPPED & _tables(database)


def test_a_database_that_never_had_them_upgrades_cleanly(alembic_config):
    config, database = alembic_config
    command.upgrade(config, "head")
    assert not DROPPED & _tables(database)


def test_downgrade_restores_the_empty_structure_so_older_downgrades_still_run(alembic_config):
    config, database = alembic_config
    command.upgrade(config, REVISION)

    command.downgrade(config, BEFORE)

    assert DROPPED <= _tables(database)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM cases").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM concurrency_slots").fetchone() == (0,)
