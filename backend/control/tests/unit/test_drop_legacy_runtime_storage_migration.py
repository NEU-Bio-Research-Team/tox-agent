"""0033 drops what only the retired runtimes used, and can be undone structurally.

Run against a real SQLite file through Alembic: the point is what the migration
does to a database that already holds the tables, columns and rows.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

SERVICE_ROOT = Path(__file__).resolve().parents[2]

REVISION = "0033_drop_legacy_runtime_storage"
BEFORE = "0032_ai_usage_daily"

TABLES = {"model_connections", "capability_tokens"}
COLUMNS = (
    ("session_settings", "ai_profile_id"),
    ("run_configuration_snapshots", "ai_profile_id"),
    ("runtime_bindings", "connection_id"),
)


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


def _columns(database: Path, table: str) -> set[str]:
    with sqlite3.connect(database) as connection:
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def test_a_database_that_never_had_them_upgrades_cleanly(alembic_config):
    config, database = alembic_config
    command.upgrade(config, "head")
    assert not TABLES & _tables(database)
    for table, column in COLUMNS:
        assert column not in _columns(database, table)


def test_a_database_that_has_them_loses_them(alembic_config):
    config, database = alembic_config
    command.upgrade(config, BEFORE)
    # 0001 builds from the current metadata, so a database created after the
    # tables left it has neither; put an old deployment's back by hand.
    with sqlite3.connect(database) as connection:
        if "capability_tokens" not in _tables(database):
            connection.execute("CREATE TABLE capability_tokens (jti TEXT PRIMARY KEY)")
        for table, column in COLUMNS:
            if column not in _columns(database, table):
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
        connection.execute(
            "INSERT INTO model_connections (id, owner_id, provider_id, model_id, auth_mode, "
            "capabilities, status, created_at, updated_at) VALUES "
            "('con_1', 'user-1', 'p', 'm', 'api_key', '{}', 'ready', '2026-01-01', '2026-01-01')"
        )

    command.upgrade(config, REVISION)

    assert not TABLES & _tables(database)
    for table, column in COLUMNS:
        assert column not in _columns(database, table)


def test_downgrade_restores_the_empty_structure_so_older_downgrades_still_run(alembic_config):
    config, database = alembic_config
    command.upgrade(config, REVISION)

    command.downgrade(config, BEFORE)

    assert TABLES <= _tables(database)
    for table, column in COLUMNS:
        assert column in _columns(database, table)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM model_connections").fetchone() == (0,)
