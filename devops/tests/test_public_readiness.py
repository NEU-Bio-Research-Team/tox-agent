"""The public-readiness check reads a rendered configuration, never the secrets in it.

The claim reviewer and the release gate can resolve to off for the public stack
because `.env` beats the compose default, and nothing showed it. These pin what the
check reports and, as important, what it refuses to print.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "ops" / "public_readiness.py"


def _load():
    spec = importlib.util.spec_from_file_location("public_readiness_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass looks its own module up by name
    spec.loader.exec_module(module)
    return module


def _config(*, reviewer="1", gate="1", draft="1", frontend_host=None,
            policy="strict-reviewed-v2", frontend=True, gateway=True):
    services = {
        "toxagent-control": {"environment": {
            "TOXAGENT_RELEASE_POLICY": policy,
            "TOXAGENT_FLAG_ANSWER_DRAFT_V2": draft,
            "TOXAGENT_FLAG_CLAIM_REVIEWER_V1": reviewer,
            "TOXAGENT_FLAG_RELEASE_GATE_V1": gate,
            "TOXAGENT_RUN_DEADLINE_S": "1800",
            "TOXAGENT_TURN_DEADLINE_S": "1500",
            "TOXAGENT_SOME_API_KEY": "sk-do-not-print-me",
            "DATABASE_PASSWORD": "hunter2",
        }},
    }
    if gateway:
        services["api-gateway"] = {
            "ports": [{"host_ip": "127.0.0.1", "published": "18080", "target": 8080}]}
    if frontend:
        services["frontend"] = {
            "ports": [{"host_ip": frontend_host, "published": "8088", "target": 8080}]}
    return {"services": services}


def test_flag_states_follow_the_control_planes_own_reading():
    check = _load().flag_state
    assert [check(v) for v in ("1", "TRUE", " on ", "0", "No", "", None, "maybe")] == [
        "on", "on", "on", "off", "off", "unset", "unset", "invalid",
    ]


def test_a_stack_with_the_reviewer_and_gate_on_and_only_loopback_ports_is_clean():
    report = _load().evaluate(_config(frontend_host="127.0.0.1"))
    assert report.findings == []


def test_the_gateway_alone_published_on_loopback_is_clean():
    assert _load().evaluate(_config(frontend=False)).findings == []


@pytest.mark.parametrize("policy", ["legacy", "strict-reviewed-v1", "hard-only-v1", "", None])
def test_any_policy_but_the_v2_one_is_a_finding(policy):
    findings = _load().evaluate(_config(policy=policy, frontend=False)).findings
    assert any("TOXAGENT_RELEASE_POLICY" in f and "strict-reviewed-v2" in f for f in findings)


def test_a_missing_gateway_is_a_finding():
    findings = _load().evaluate(_config(gateway=False, frontend=False)).findings
    assert any("api-gateway" in f for f in findings)


def test_the_reviewer_and_the_gate_off_are_each_a_finding():
    findings = _load().evaluate(_config(reviewer="0", gate="0", frontend_host="127.0.0.1")).findings
    assert any("CLAIM_REVIEWER_V1 is off" in f for f in findings)
    assert any("RELEASE_GATE_V1 is off" in f for f in findings)


def test_an_unreadable_value_is_a_finding_not_a_pass():
    findings = _load().evaluate(_config(gate="maybe", frontend_host="127.0.0.1")).findings
    assert any("RELEASE_GATE_V1 is invalid" in f for f in findings)


def test_a_port_published_on_every_interface_is_a_finding():
    """The base compose file publishes the frontend with no host_ip, which binds all
    interfaces, and the frontend proxies /v1/ to the control plane."""
    report = _load().evaluate(_config())  # frontend_host=None: no host_ip
    assert any("frontend publishes host port 8088 on 0.0.0.0" in f for f in report.findings)
    assert any("ALL INTERFACES" in line and "8088" in line for line in report.lines)
    assert not any("ALL INTERFACES" in line and "18080" in line for line in report.lines)


def test_nothing_outside_the_approved_fields_is_ever_printed():
    report = _load().evaluate(_config(reviewer="0", frontend_host="127.0.0.1"))
    text = "\n".join(report.lines + report.findings)
    for secret in ("sk-do-not-print-me", "hunter2", "SOME_API_KEY", "DATABASE_PASSWORD"):
        assert secret not in text


def test_a_missing_control_service_is_reported_rather_than_read_as_ready():
    assert _load().evaluate({"services": {}}).findings


@pytest.mark.parametrize("stderr, shown", [
    ("required variable TOXAGENT_OIDC_ISSUER is missing a value: set it in .env\n", True),
    ("required variable X_1 is missing a value\n", True),
    ("invalid interpolation format for services.control.environment.KEY: sk-do-not-print-me\n", False),
    ("services.control.environment.PASSWORD must be a string, got hunter2\n", False),
    ("required variable lower is missing a value\n", False),
    ("", False),
])
def test_compose_stderr_is_repeated_only_in_the_one_shape_that_cannot_hold_a_value(stderr, shown):
    said = _load().safe_error(stderr)
    assert (said == stderr.strip()) is shown
    for secret in ("sk-do-not-print-me", "hunter2"):
        assert secret not in said
