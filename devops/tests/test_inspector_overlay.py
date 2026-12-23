"""The run inspector has no sign-in, so what keeps it private is checked here."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = yaml.safe_load((ROOT / "devops/compose/inspector.yaml").read_text())
SERVICE = OVERLAY["services"]["toxagent-inspector"]


def test_the_port_is_published_on_loopback_only():
    assert SERVICE["ports"], "no port published"
    for mapping in SERVICE["ports"]:
        assert str(mapping).startswith("127.0.0.1:"), f"{mapping} is reachable from outside this machine"


def test_it_does_not_run_the_control_planes_entrypoint_or_restart_itself():
    assert SERVICE["entrypoint"][:3] == ["python", "-m", "toxagent.inspector"]   # not the migrating one
    assert "restart" not in SERVICE


def test_it_is_not_in_any_stack_the_cli_brings_up():
    cli = (ROOT / "bin/toxagent").read_text()
    assert "inspector" not in cli, "bin/toxagent names its compose files; the inspector is opt-in by hand"
    for name in ("compose.yaml", "agent.yaml", "public-local.yaml"):
        assert "toxagent-inspector" not in (ROOT / "devops/compose" / name).read_text()
