#!/usr/bin/env python3
"""What `./bin/toxagent up --public` would run with, before anyone runs it.

The public stack takes its settings from three places that disagree on purpose
(code defaults, `devops/compose/user-ai.yaml`, and whatever `.env` sets), and a value
in `.env` silently beats a compose default: a `.env` that turns the claim reviewer or
the release gate off wins over a compose default of on, and nothing printed the
resolved value. This prints it.

Read-only. It asks Docker Compose to render the configuration (the same way
`bin/toxagent` does, so `.env` is applied by Compose and never read here), keeps a
short list of approved fields and prints only those: the rendered configuration holds
credentials and is never echoed. Nothing is started and nothing is published.

    python devops/ops/public_readiness.py

Exit 0 when nothing needs attention, 1 when something does. It is a check to run, not
a gate: `up --public` does not call it, and whether it should is a decision for the
owner.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILES = ("compose.yaml", "user-ai.yaml", "public-local.yaml")
PROJECT = "toxagent-public"
CONTROL_SERVICE = "toxagent-control"

#: The only environment values this prints. Everything else in the rendered
#: configuration is never shown.
REQUIRED_ON = (
    ("TOXAGENT_FLAG_ANSWER_DRAFT_V2", "the release gate needs it"),
    ("TOXAGENT_FLAG_CLAIM_REVIEWER_V1", "without it no answer gets a semantic review"),
    ("TOXAGENT_FLAG_RELEASE_GATE_V1", "without it the reviewer only observes"),
)
INFORMATION = ("TOXAGENT_RUN_DEADLINE_S", "TOXAGENT_TURN_DEADLINE_S")
LOOPBACK = {"127.0.0.1", "::1", "localhost"}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def flag_state(raw: object) -> str:
    """`on`, `off`, `unset` or `invalid`, the way the control plane's `_bool` reads it."""
    value = ("" if raw is None else str(raw)).strip().lower()
    if not value:
        return "unset"
    if value in _TRUE:
        return "on"
    if value in _FALSE:
        return "off"
    return "invalid"


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)


def evaluate(config: Mapping[str, object]) -> Report:
    """Turn a rendered Compose configuration into the approved fields and findings."""
    report = Report()
    services = config.get("services") or {}
    control = services.get(CONTROL_SERVICE) or {}
    environment = control.get("environment") or {}
    if not control:
        report.findings.append(f"service {CONTROL_SERVICE!r} is not in the rendered configuration")

    report.lines.append(f"resolved settings of the public stack ({PROJECT}), service {CONTROL_SERVICE}:")
    for name, why in REQUIRED_ON:
        state = flag_state(environment.get(name))
        report.lines.append(f"  {name:34} {state}")
        if state != "on":
            report.findings.append(f"{name} is {state}: {why}")
    for name in INFORMATION:
        shown = environment.get(name)
        report.lines.append(f"  {name:34} {'(unset)' if shown in (None, '') else shown}")

    report.lines.append("published ports:")
    any_port = False
    for service in sorted(services):
        for port in (services[service] or {}).get("ports") or []:
            if not isinstance(port, Mapping):
                continue
            any_port = True
            host = port.get("host_ip") or "0.0.0.0"
            exposed = host not in LOOPBACK
            report.lines.append(
                f"  {service:20} {host}:{port.get('published')} -> {port.get('target')}"
                + ("   ALL INTERFACES" if exposed else "")
            )
            if exposed:
                report.findings.append(
                    f"{service} publishes host port {port.get('published')} on {host}, "
                    "not on loopback only"
                )
    if not any_port:
        report.lines.append("  (none)")
    return report


def render_config() -> Mapping[str, object]:
    """Ask Compose for the interpolated configuration; the caller prints none of it."""
    env = dict(os.environ)
    # Only so the configuration renders without the OpenCode binary: `bin/toxagent`
    # resolves the real path itself, and nothing here starts a container.
    env.setdefault("OPENCODE_BINARY_HOST_PATH", "/nonexistent/opencode")
    command = ["docker", "compose", "--project-directory", str(ROOT), "--project-name", PROJECT]
    for name in COMPOSE_FILES:
        command += ["-f", str(ROOT / "devops" / "compose" / name)]
    command += ["config", "--format", "json"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        first = (done.stderr.strip().splitlines() or ["docker compose config failed"])[0]
        raise RuntimeError(first[:200])
    return json.loads(done.stdout)


def main() -> int:
    try:
        report = evaluate(render_config())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"cannot render the public stack's configuration: {exc}", file=sys.stderr)
        return 2
    print("\n".join(report.lines))
    if report.findings:
        print(f"\nNEEDS ATTENTION ({len(report.findings)}):")
        for finding in report.findings:
            print(f"  - {finding}")
        return 1
    print("\nnothing needs attention")
    return 0


if __name__ == "__main__":
    sys.exit(main())
