"""Running a migration must not silence the loggers of the process it runs in.

``migrations/env.py`` called ``fileConfig(alembic.ini)``, whose default is
``disable_existing_loggers=True``: every logger that already existed (``httpx``, the
product's own) was switched off for the rest of the process. In production the migration
is its own process and nothing notices; in the test suite the migration tests run inside
the process that every later test shares, so two tests (``test_request_correlation`` and
a dozen in ``test_observability``) failed or passed depending only on the order the files
ran in, which is how this was found (2026-12-28).
"""
from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

SERVICE_ROOT = Path(__file__).resolve().parents[2]


def test_a_migration_leaves_existing_loggers_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("TOXAGENT_ALEMBIC_URL", f"sqlite:///{tmp_path / 'm.db'}")
    monkeypatch.delenv("TOXAGENT_DATABASE_URL", raising=False)
    config = Config(str(SERVICE_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(SERVICE_ROOT / "migrations"))
    existing = [logging.getLogger(name) for name in ("httpx", "toxagent.test", "toxagent.tools")]
    assert not any(logger.disabled for logger in existing)

    command.upgrade(config, "head")

    assert [logger.name for logger in existing if logger.disabled] == []
