"""A frontend is not shipped to a back end that is down, and the deploy tool is pinned."""
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "frontend-hosting.yml"


def _step(name):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy"]["steps"]
    (step,) = [s for s in steps if s.get("name") == name]
    return step["run"]


def test_the_readiness_step_fails_when_the_api_does_not_answer(tmp_path):
    """Run the step's own script the way Actions does (`bash -e`), with curl failing."""
    fake = tmp_path / "curl"
    fake.write_text("#!/bin/sh\nexit 22\n")
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", "-e", "-c", _step("The API the build points at is up")],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path),
             "API_ORIGIN": "https://api.invalid"},
        capture_output=True, timeout=30,
    )
    assert result.returncode != 0


def test_the_deploy_tool_is_not_whatever_is_latest():
    assert "firebase-tools@latest" not in _step("Deploy to Firebase Hosting")
