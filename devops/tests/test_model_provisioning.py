"""The weekly scientific job fails, out loud, when it cannot get the model weights (H2)."""
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "backend" / "predictor" / "deploy" / "download_model_artifacts.py"
WORKFLOW = ROOT / ".github" / "workflows" / "unified-ci.yml"


def _run(tmp_path, *args, uri=""):
    env = {**os.environ, "MODELS_ROOT": str(tmp_path / "models"), "MODEL_ARTIFACTS_URI": uri}
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=env, capture_output=True,
                          text=True, timeout=60)


def test_require_fails_without_a_source_and_says_why(tmp_path):
    result = _run(tmp_path, "--require")
    assert result.returncode == 1 and "MODEL_ARTIFACTS_URI is not set" in result.stdout


def test_require_fails_on_a_source_it_cannot_read(tmp_path):
    result = _run(tmp_path, "--require", uri="ftp://nowhere/models")
    assert result.returncode == 1 and "unsupported URI scheme" in result.stdout


def test_without_require_a_failed_sync_still_lets_the_service_start(tmp_path):
    assert _run(tmp_path).returncode == 0
    assert _run(tmp_path, uri="ftp://nowhere/models").returncode == 0


def test_the_scientific_job_requires_the_artifacts_and_holds_only_a_read_identity():
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["scientific-regression"]
    assert job["permissions"] == {"contents": "read", "id-token": "write"}
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert "download_model_artifacts.py --require" in runs
    (auth,) = [s for s in job["steps"] if s.get("uses", "").startswith("google-github-actions/auth@")]
    assert auth["with"]["service_account"] == "ci-model-reader@tox-agent.iam.gserviceaccount.com"
    assert "credentials_json" not in auth["with"]
