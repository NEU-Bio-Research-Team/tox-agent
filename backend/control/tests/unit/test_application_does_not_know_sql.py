"""The application layer talks to storage through the unit of work, not through its SQL (model-council review 2026-12-30).

``application/runs/spend.py`` imported ``WORKSPACE`` from ``persistence.sql.repositories.spend``.
The layer-order test allows ``application -> persistence``, so it stayed green while a
policy module learned the name of a SQL repository's private convention. Object-store
imports are a different matter (that is an abstraction the application is meant to use);
what is refused here is reaching into ``persistence.sql``.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import toxagent

PACKAGE = Path(toxagent.__file__).resolve().parent
APPLICATION = sorted((PACKAGE / "application").rglob("*.py"))


def _imports_sql(path: Path) -> list[str]:
    offenders: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.ImportFrom):
            target = ("." * node.level) + (node.module or "")
            if "persistence.sql" in target:
                offenders.append(target)
        elif isinstance(node, ast.Import):
            offenders.extend(alias.name for alias in node.names if "persistence.sql" in alias.name)
    return offenders


@pytest.mark.parametrize("path", APPLICATION, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_no_application_module_imports_persistence_sql(path: Path):
    offenders = _imports_sql(path)
    assert not offenders, (
        f"{path.relative_to(PACKAGE)} imports {offenders}: ask the unit of work for what is "
        "needed, or move the shared name to domain/"
    )


def test_the_spend_ledger_and_the_spend_policy_share_one_name():
    from toxagent.application.runs import spend as policy
    from toxagent.domain import spend as shared
    from toxagent.persistence.sql.repositories import spend as ledger

    assert policy.WORKSPACE is shared.WORKSPACE is ledger.WORKSPACE
