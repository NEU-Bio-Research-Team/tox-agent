"""Make SQLite refuse what PostgreSQL refuses: a string longer than its column.

PostgreSQL enforces ``VARCHAR(n)``; SQLite accepts any length. The suite runs on
SQLite, so a value that did not fit its column passed every test and failed only
on the first real deployment: ``assess_prediction_standing`` crashed on Postgres
(2026-12-28) because an openFDA passage id was 70 characters in a ``VARCHAR(64)``
column. Nothing here changes what is stored; it checks each string bound to a
``String(n)`` column, on SQLite only, and raises the way PostgreSQL would.

Installed once by ``tests/conftest.py``.
"""
from __future__ import annotations

from sqlalchemy import String

_original_bind_processor = String.bind_processor
_installed = False


class ValueTooLong(ValueError):
    """The SQLite counterpart of PostgreSQL's ``value too long for type character varying``."""


def _bind_processor(self, dialect):
    inner = _original_bind_processor(self, dialect)
    limit = self.length
    if dialect.name != "sqlite" or not limit:
        return inner

    def process(value):
        if isinstance(value, str) and len(value) > limit:
            raise ValueTooLong(
                f"value too long for type character varying({limit}): "
                f"{len(value)} characters, starting {value[:48]!r}"
            )
        return inner(value) if inner is not None else value

    return process


def install() -> None:
    global _installed
    if not _installed:
        String.bind_processor = _bind_processor  # type: ignore[method-assign]
        _installed = True
