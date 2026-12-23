"""Where the directory a deployment must persist actually is.

I16: the Compose stack gave PostgreSQL a volume and gave the attachment store
none, so recreating the control container destroyed every uploaded image while
the database kept the rows that reference them.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from toxagent.platform.config import Settings


def test_the_object_store_can_be_pointed_at_a_mounted_volume(monkeypatch):
    monkeypatch.setenv("TOXAGENT_OBJECT_STORE_DIR", "/var/lib/toxagent/attachments")
    assert Settings.from_env().object_store_dir == Path("/var/lib/toxagent/attachments")


def test_the_compose_stack_mounts_a_volume_over_the_object_store():
    """The bug was in the deployment, so the check has to be too.

    Reading the file rather than asserting against a parsed service graph
    keeps this honest about what a reviewer would see; a stack that sets the
    paths but forgets the volume is exactly the state this issue described.
    """
    yaml = pytest.importorskip("yaml")
    compose = (
        Path(__file__).resolve().parents[4] / "devops" / "compose" / "compose.yaml"
    )
    if not compose.exists():
        pytest.skip(f"the workspace compose stack is not at {compose}")
    stack = yaml.safe_load(compose.read_text(encoding="utf-8"))
    control = stack["services"]["toxagent-control"]

    mounts = [str(v).split(":") for v in control.get("volumes", [])]
    named = {parts[0]: parts[1] for parts in mounts if len(parts) >= 2}
    assert named, "the control service persists files and has no volume"

    configured = Path(control["environment"]["TOXAGENT_OBJECT_STORE_DIR"])
    assert any(
        configured == Path(target) or Path(target) in configured.parents
        for target in named.values()
    ), f"TOXAGENT_OBJECT_STORE_DIR is {configured}, which no volume covers"

    assert set(named) <= set(stack.get("volumes") or {}), "the mount names an undeclared volume"
