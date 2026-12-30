"""The session store, not the use case, turns a lock timeout into "busy" (model-council review 2026-12-30).

``SubmitMessage`` called ``sessions.get_for_admission`` -- a method the ``SessionStore``
protocol did not declare -- and then read PostgreSQL's SQLSTATE ``55P03`` off the
exception to decide the caller should retry. Knowing that a SQL driver reports a lock
timeout that way is the repository's job. The PostgreSQL gate
(``tests/integration/test_postgres_multi_instance.py``) proves the behaviour against a
real database; this proves the translation without one.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.exc import DBAPIError
from toxagent.domain.errors import AdmissionBusy
from toxagent.persistence.interfaces import SessionStore
from toxagent.persistence.sql.repositories.conversation import SqlSessionStore

pytestmark = pytest.mark.anyio


class _Driver(Exception):
    def __init__(self, sqlstate: str | None) -> None:
        super().__init__(f"driver error {sqlstate}")
        self.sqlstate = sqlstate


class _PostgresConnection:
    """Accepts the ``set_config`` statement, then fails the locking ``SELECT``."""

    dialect = SimpleNamespace(name="postgresql")

    def __init__(self, sqlstate: str | None) -> None:
        self._sqlstate = sqlstate
        self.statements = 0

    async def execute(self, statement):
        self.statements += 1
        if self.statements == 1:
            return SimpleNamespace()
        raise DBAPIError("SELECT ... FOR NO KEY UPDATE", {}, _Driver(self._sqlstate))


def test_the_protocol_declares_the_admission_read():
    assert "get_for_admission" in dir(SessionStore)


async def test_a_lock_timeout_is_reported_as_admission_busy_with_the_retry_hint():
    store = SqlSessionStore(_PostgresConnection("55P03"))

    with pytest.raises(AdmissionBusy) as caught:
        await store.get_for_admission("ses_x", owner_id="user-1", lock_timeout_ms=750)

    assert caught.value.retryable
    assert caught.value.detail["retry_after_ms"] == 750


async def test_any_other_database_error_is_not_swallowed():
    store = SqlSessionStore(_PostgresConnection("40001"))

    with pytest.raises(DBAPIError):
        await store.get_for_admission("ses_x", owner_id="user-1", lock_timeout_ms=750)
