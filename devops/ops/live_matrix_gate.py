#!/usr/bin/env python3
"""The manual live-runtime matrix does not get to pass by not running.

The weekly `runtime-contracts` job runs deterministic tests only. The credentialed
matrix against a real OpenCode runtime is a separate, manually dispatched job
(`live-runtime-matrix`), because a hosted runner has neither the credential nor a
reachable runtime. That job calls this script around the evaluation:

    python devops/ops/live_matrix_gate.py preflight --out DIR
    ... the evaluation, whose own exit code is kept ...
    python devops/ops/live_matrix_gate.py finalize  --out DIR --exit-code N

`preflight` writes ``DIR/status.json`` and exits 1 with ``status: not_evaluated``
when the live-runtime flag, the base URL or the token is missing, or when the runtime
does not answer. A missing credential used to be a successful exit on a manual
dispatch; it is a failure now, so no green run can be read as "the live suite passed".
`finalize` records ``passed`` or ``failed`` from the evaluation's exit code.

The token is read from the environment and is never printed or written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

#: The three values the matrix needs, in the order they are reported.
REQUIRED = ("TOXAGENT_LIVE_RUNTIME", "TOXAGENT_LIVE_BASE_URL", "TOXAGENT_LIVE_TOKEN")
PROBE_TIMEOUT_S = 10.0


def reachable(url: str, *, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """True if something answers HTTP at ``url``. Any status counts; a refused or
    timed-out connection does not. No credential is sent."""
    try:
        urllib.request.urlopen(url, timeout=timeout).close()
        return True
    except urllib.error.HTTPError:
        return True  # it answered, even if with 401 or 404
    except (urllib.error.URLError, OSError, ValueError):
        return False


def preflight(env: Mapping[str, str], *, probe: Callable[[str], bool] = reachable) -> dict:
    """The status record for this environment: ``ready`` or ``not_evaluated``."""
    missing = [name for name in REQUIRED if not (env.get(name) or "").strip()]
    if missing:
        return {"status": "not_evaluated", "reason": "credential absent", "missing": missing}
    if env["TOXAGENT_LIVE_RUNTIME"].strip() != "1":
        return {"status": "not_evaluated", "reason": "TOXAGENT_LIVE_RUNTIME is not 1",
                "missing": []}
    if not probe(env["TOXAGENT_LIVE_BASE_URL"].strip()):
        return {"status": "not_evaluated", "reason": "runtime did not answer", "missing": []}
    return {"status": "ready", "reason": "credential present and runtime answered", "missing": []}


def finalize(exit_code: int) -> dict:
    """The record once the evaluation has run: ``passed`` only for exit code 0."""
    return {"status": "passed" if exit_code == 0 else "failed", "exit_code": exit_code}


def _write(out: Path, record: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _read(out: Path) -> dict:
    try:
        return json.loads((out / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None,
         probe: Callable[[str], bool] = reachable) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight")
    pre.add_argument("--out", type=Path, required=True)
    fin = sub.add_parser("finalize")
    fin.add_argument("--out", type=Path, required=True)
    fin.add_argument("--exit-code", type=int, required=True)
    args = parser.parse_args(argv)

    if args.command == "preflight":
        record = preflight(os.environ if env is None else env, probe=probe)
        _write(args.out, record)
        print(json.dumps(record, sort_keys=True))
        if record["status"] != "ready":
            print(f"::error::live runtime matrix not evaluated: {record['reason']}")
            return 1
        return 0
    existing = _read(args.out)
    if existing.get("status") == "not_evaluated":
        # The evaluation never ran; do not relabel that as a failed evaluation, and
        # never as a pass.
        print(json.dumps(existing, sort_keys=True))
        return 1
    record = finalize(args.exit_code)
    _write(args.out, record)
    print(json.dumps(record, sort_keys=True))
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
