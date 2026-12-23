"""CI installs the control plane under the lock the image installs, and declares what it needs.

Moving CI to Python 3.12 exposed two things at once. Unconstrained, `pip install -e backend/control`
resolved SQLAlchemy 2.1, which the image does not run (its lock says 2.0.x) and which no longer
installs greenlet by default, so the app could not be imported. CI had been testing a different
dependency set from the one that ships; and a fresh install by anyone on Python 3.11+ was broken.
"""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "unified-ci.yml"
LOCK = "-c backend/control/requirements.lock"


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def test_the_control_package_declares_the_asyncio_extra_of_sqlalchemy():
    text = (ROOT / "backend" / "control" / "pyproject.toml").read_text()
    assert re.search(r'^\s*"sqlalchemy\[asyncio\]', text, re.MULTILINE), (
        "SQLAlchemy 2.1 installs greenlet only with the asyncio extra, and the async engine needs it"
    )


def test_every_ci_install_of_the_control_package_is_constrained_to_its_lock():
    unconstrained = []
    for name, job in _jobs().items():
        for step in job.get("steps", []):
            run = step.get("run", "")
            if "pip install" in run and "backend/control[" in run and LOCK not in run:
                unconstrained.append(f"{name}: {run.strip()}")
    assert unconstrained == [], unconstrained


def test_the_matrix_lanes_that_install_the_control_package_pass_the_lock():
    # py310-baseline is the predictor's only: the control plane needs 3.11 (ADR 0015).
    for name in ("fast-pr",):
        include = _jobs()[name]["strategy"]["matrix"]["include"]
        (control,) = [lane for lane in include if lane["service"] == "control"]
        assert LOCK in control["constraints"], (name, control)
