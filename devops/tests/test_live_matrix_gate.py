"""The live matrix fails when it did not run; the weekly job no longer claims to run it.

H1 (docs/internal/recovery/decisions.md): the credentialed OpenCode matrix is a
separate manual job. These pin the status record the job writes, that a missing
credential or runtime is a failure on every path, and the workflow's shape: the
schedule cannot reach the live job, and the weekly job cannot be read as a live pass.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "devops" / "ops" / "live_matrix_gate.py"
WORKFLOW = ROOT / ".github" / "workflows" / "unified-ci.yml"
TOKEN = "tok-do-not-print-me"
FULL = {"TOXAGENT_LIVE_RUNTIME": "1", "TOXAGENT_LIVE_BASE_URL": "http://runtime.invalid",
        "TOXAGENT_LIVE_TOKEN": TOKEN}


def _load():
    spec = importlib.util.spec_from_file_location("live_matrix_gate_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(tmp_path, argv, env, probe=lambda url: True):
    return _load().main([*argv, "--out", str(tmp_path)], env=env, probe=probe)


def _status(tmp_path):
    return json.loads((tmp_path / "status.json").read_text())


@pytest.mark.parametrize("missing", ["TOXAGENT_LIVE_RUNTIME", "TOXAGENT_LIVE_BASE_URL",
                                     "TOXAGENT_LIVE_TOKEN"])
def test_a_missing_credential_is_not_evaluated_and_fails(tmp_path, missing, capsys):
    env = {k: v for k, v in FULL.items() if k != missing}
    assert _run(tmp_path, ["preflight"], env) == 1
    record = _status(tmp_path)
    assert record["status"] == "not_evaluated"
    assert record["missing"] == [missing]
    assert TOKEN not in capsys.readouterr().out + json.dumps(record)


def test_an_empty_or_blank_credential_counts_as_missing(tmp_path):
    env = {**FULL, "TOXAGENT_LIVE_TOKEN": "   "}
    assert _run(tmp_path, ["preflight"], env) == 1
    assert _status(tmp_path)["missing"] == ["TOXAGENT_LIVE_TOKEN"]


def test_the_live_flag_must_be_exactly_one(tmp_path):
    assert _run(tmp_path, ["preflight"], {**FULL, "TOXAGENT_LIVE_RUNTIME": "0"}) == 1
    assert _status(tmp_path)["status"] == "not_evaluated"


def test_a_runtime_that_does_not_answer_is_not_evaluated(tmp_path):
    assert _run(tmp_path, ["preflight"], FULL, probe=lambda url: False) == 1
    assert _status(tmp_path) == {"missing": [], "reason": "runtime did not answer",
                                 "status": "not_evaluated"}


def test_a_credential_and_an_answering_runtime_is_ready(tmp_path, capsys):
    seen = []
    assert _run(tmp_path, ["preflight"], FULL, probe=lambda url: seen.append(url) or True) == 0
    assert _status(tmp_path)["status"] == "ready"
    assert seen == ["http://runtime.invalid"]
    assert TOKEN not in capsys.readouterr().out  # the probe is sent no credential either


def test_the_probe_treats_any_http_answer_as_reachable_and_nothing_as_not(monkeypatch):
    import urllib.error
    import urllib.request

    gate = _load()

    def answers(code):
        def fake(url, timeout):
            raise urllib.error.HTTPError(url, code, "x", {}, None)
        return fake

    monkeypatch.setattr(urllib.request, "urlopen", answers(401))
    assert gate.reachable("http://x") is True

    def refused(url, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    assert gate.reachable("http://x") is False
    assert gate.reachable("not a url") is False


def test_finalize_records_the_evaluations_own_exit_code(tmp_path):
    assert _run(tmp_path, ["finalize", "--exit-code", "0"], FULL) == 0
    assert _status(tmp_path) == {"exit_code": 0, "status": "passed"}
    assert _run(tmp_path, ["finalize", "--exit-code", "3"], FULL) == 1
    assert _status(tmp_path) == {"exit_code": 3, "status": "failed"}


def test_finalize_never_turns_a_not_evaluated_run_into_a_pass_or_a_failure(tmp_path):
    _run(tmp_path, ["preflight"], {})
    assert _run(tmp_path, ["finalize", "--exit-code", "0"], FULL) == 1
    assert _status(tmp_path)["status"] == "not_evaluated"


# --- the workflow ------------------------------------------------------------------

def _jobs():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def _text(job):
    return json.dumps(job)


def test_the_live_job_cannot_run_on_the_schedule_or_without_the_input():
    condition = _jobs()["live-runtime-matrix"]["if"]
    assert "workflow_dispatch" in condition and "inputs.live_matrix" in condition
    assert "schedule" not in condition


def test_the_weekly_job_runs_no_live_matrix_and_holds_no_live_credential():
    weekly = _text(_jobs()["runtime-contracts"])
    assert "TOXAGENT_LIVE" not in weekly
    assert "evals.runner" not in weekly
    assert "deterministic" in _jobs()["runtime-contracts"]["name"]


def test_the_live_job_checks_before_it_runs_and_cannot_succeed_on_a_missing_credential():
    steps = _jobs()["live-runtime-matrix"]["steps"]
    names = [s.get("name", "") for s in steps]
    preflight = next(i for i, s in enumerate(steps) if "live_matrix_gate.py preflight" in s.get("run", ""))
    runner = next(i for i, s in enumerate(steps) if "evals.runner" in s.get("run", ""))
    assert preflight < runner, names
    assert "continue-on-error" not in _text(_jobs()["live-runtime-matrix"])
    assert "exit 0" not in _text(_jobs()["live-runtime-matrix"])


def test_a_manual_dispatch_declares_the_live_input_off_by_default():
    document = yaml.safe_load(WORKFLOW.read_text())
    inputs = document["on"]["workflow_dispatch"]["inputs"]["live_matrix"]
    assert inputs["type"] == "boolean" and inputs["default"] is False


# --- the flag lifecycle job (H6) -----------------------------------------------------

def test_the_flag_lifecycle_check_runs_on_every_event_including_the_schedule():
    job = _jobs()["flag-lifecycle"]
    assert "if" not in job, "a date passing is a change no commit announces; do not skip it"
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert "flag_report.py --check" in runs
    assert "continue-on-error" not in _text(job)


def test_a_passing_runner_whose_status_record_could_not_be_written_is_not_a_pass():
    """finalize's own exit code must reach the job when the runner passed, and the runner's
    failure must win when it did not."""
    runner = next(step["run"] for step in _jobs()["live-runtime-matrix"]["steps"]
                  if "evals.runner" in step.get("run", ""))
    assert 'final=$?' in runner and 'exit "$final"' in runner
    assert runner.index('if [ "$code" -ne 0 ]; then exit "$code"; fi') < runner.index('exit "$final"')
    assert runner.rstrip().endswith('exit "$final"')
