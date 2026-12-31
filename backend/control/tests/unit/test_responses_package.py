"""``api/responses`` is a package of resource groups behind the old import path (model-council review 2026-12-30).

It was one file of 1,718 lines and 150 classes. The groups are what a reader looks for
(sessions, analysis, answers, runs, reports, cases ...); ``from toxagent.api.responses
import X`` keeps working for every model, so no route or test had to change, and the
OpenAPI document the frontend generates its types from is byte-for-byte what it was.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest
import toxagent
import toxagent.api.responses as responses
from pydantic import BaseModel

PACKAGE = Path(responses.__file__).parent
GROUPS = sorted(m.name for m in pkgutil.iter_modules([str(PACKAGE)]))


def _models_defined_in(group: str) -> list[str]:
    module = importlib.import_module(f"toxagent.api.responses.{group}")
    return sorted(
        name for name, obj in vars(module).items()
        if inspect.isclass(obj) and issubclass(obj, BaseModel)
        and obj.__module__ == module.__name__ and not name.startswith("_")
    )


def test_there_is_a_group_per_resource_and_no_file_is_a_catch_all():
    assert {"sessions", "analysis", "answers", "runs", "reports", "cases"} <= set(GROUPS)
    assert all(len((PACKAGE / f"{g}.py").read_text().splitlines()) < 700 for g in GROUPS)


@pytest.mark.parametrize("group", [g for g in GROUPS if g != "common"])
def test_every_model_of_a_group_is_importable_from_the_package(group):
    missing = [n for n in _models_defined_in(group) if getattr(responses, n, None) is None]
    assert missing == [], f"{group}: not re-exported from toxagent.api.responses: {missing}"


def test_the_public_names_are_declared():
    declared = set(responses.__all__)
    models = {n for g in GROUPS for n in _models_defined_in(g)}
    assert models <= declared, sorted(models - declared)
    assert all(getattr(responses, n) is not None for n in declared)


@pytest.mark.parametrize("group", GROUPS)
def test_a_group_imports_on_its_own(group):
    """No import cycle between groups: each is importable first, in a clean interpreter."""
    src = Path(toxagent.__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import toxagent.api.responses.{group}"],
        capture_output=True, text=True, env={"PYTHONPATH": str(src)},
    )
    assert result.returncode == 0, result.stderr


def test_the_frontends_openapi_file_is_what_the_models_publish():
    """What CI runs as ``export_openapi.py --check``, here so a local run sees it too."""
    scripts = Path(toxagent.__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        import export_openapi
    finally:
        sys.path.remove(str(scripts))
    assert export_openapi.OUT.read_text() == export_openapi.document(), (
        "frontend/src/shared/api/openapi.json is stale: run backend/control/scripts/export_openapi.py"
    )
