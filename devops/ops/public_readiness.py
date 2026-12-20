#!/usr/bin/env python3
"""What `./bin/toxagent up --public` would run with, and the check that gates it.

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
    python devops/ops/public_readiness.py --compose docker compose --project-directory ...

Exit 0 when nothing needs attention, 1 when something does, 2 when the configuration
cannot be rendered at all. Anything but 0 is a refusal.

`./bin/toxagent up --public` runs it, with its own Compose arguments, before it starts
a container, and does not start one unless it exits 0 (H4). That guards the wrapper
only: a direct `docker compose up` does not pass through it. It is also a
configuration check, not proof that the release policy, the gateway or the identity
boundary behave: those have their own tests.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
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
#: The release policy a public answer is published under (H3): partly supported claims
#: block. Resolved from the rendered configuration, never assumed from the overlay.
REQUIRED_POLICY = ("TOXAGENT_RELEASE_POLICY", "strict-reviewed-v2")
GATEWAY_SERVICE = "api-gateway"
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
    policy_name, policy_required = REQUIRED_POLICY
    policy = str(environment.get(policy_name) or "").strip()
    report.lines.append(f"  {policy_name:34} {policy or '(unset)'}")
    if policy != policy_required:
        report.findings.append(
            f"{policy_name} is {policy or 'unset'}, not {policy_required}: public answers "
            "must be released under the policy that blocks partly supported claims"
        )
    if services and GATEWAY_SERVICE not in services:
        report.findings.append(f"service {GATEWAY_SERVICE!r} is not in the rendered configuration")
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


def default_compose() -> list[str]:
    """The Compose command for the public stack when no caller supplies one."""
    command = ["docker", "compose", "--project-directory", str(ROOT), "--project-name", PROJECT]
    for name in COMPOSE_FILES:
        command += ["-f", str(ROOT / "devops" / "compose" / name)]
    return command


#: The one Compose error worth echoing: a `${VAR:?message}` in the overlay that has no value.
#: The message is written in the Compose files, not read from the environment. Anything else
#: Compose says may quote an interpolated value, so it is not repeated (run the same command
#: by hand to read it).
_SAFE_COMPOSE_ERROR = re.compile(r"^required variable [A-Z][A-Z0-9_]* is missing a value(: [^\n]{0,160})?$")


def safe_error(stderr: str) -> str:
    lines = [line.strip() for line in (stderr or "").strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    if _SAFE_COMPOSE_ERROR.match(first):
        return first
    return "docker compose config failed (its message is not repeated here: it can quote a value)"


def render_config(compose: Sequence[str] | None = None) -> Mapping[str, object]:
    """Ask Compose for the interpolated configuration; the caller prints none of it.

    ``compose`` is the exact command the caller will start the stack with (so the files,
    project and directory cannot drift from what ``up`` would use); without one, the
    public stack's own."""
    env = dict(os.environ)
    # Only so the configuration renders without the OpenCode binary: `bin/toxagent`
    # resolves the real path itself, and nothing here starts a container.
    env.setdefault("OPENCODE_BINARY_HOST_PATH", "/nonexistent/opencode")
    command = [*(compose or default_compose()), "config", "--format", "json"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(safe_error(done.stderr))
    return json.loads(done.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compose", nargs=argparse.REMAINDER, default=None,
                        help="the Compose command to render with, e.g. the one up --public uses")
    args = parser.parse_args(argv)
    try:
        report = evaluate(render_config(args.compose or None))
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
