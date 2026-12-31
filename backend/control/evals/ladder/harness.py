"""Shared plumbing: the product as an in-process app, and where records go.

The product runs from source in this process, against the real predictor over the
docker bridge and the real public services. A *scripted* turn drives a tool without a
model (Study 1); a *live* turn runs the operator's backbone (Study 2). Neither is a
mock: the registry, the runner, the validator and the release gate are the product's.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

REPO = Path(__file__).resolve().parents[4]
#: Round 1 is the default; a later round names its own directory so it cannot touch round 1's records
#: (``LADDER_ROUND=ladder-2026-12-25-round2``).
OUT_ROOT = REPO / ".data" / "benchmarks" / os.environ.get("LADDER_ROUND", "ladder-2026-12-24")
LLM_ENV = ("TOXAGENT_PROVIDER_ID", "TOXAGENT_MODEL_ID", "TOXAGENT_LLM_API_KEY", "TOXAGENT_LLM_BASE_URL")
TOKEN = "benchmark-token"
AUTH = {"authorization": f"Bearer {TOKEN}"}


def out_dir(name: str) -> Path:
    path = OUT_ROOT / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def predictor_url() -> str:
    """The served predictor's address on the docker bridge (it changes when the container is recreated)."""
    if os.environ.get("LADDER_PREDICTOR_URL"):
        return os.environ["LADDER_PREDICTOR_URL"]
    ip = subprocess.run(
        ["docker", "inspect", "toxagent-public-toxpred-1", "--format",
         "{{range $k,$v := .NetworkSettings.Networks}}{{$v.IPAddress}}{{end}}"],
        capture_output=True, text=True, check=True).stdout.strip()
    return f"http://{ip}:8080"


def load_llm_env() -> None:
    """The operator's model settings from .env. The key is read into the environment and never printed."""
    for line in (REPO / ".env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key in LLM_ENV and value:
            os.environ[key] = value


def configure(db: Path, *, runtime: str, independent: bool, deadline_s: int = 900, fresh: bool = True) -> None:
    """``fresh`` starts the deployment's database from nothing. A resumed arm passes ``fresh=False``: round 1
    deleted the database on every resume, so the rows (drafts, reviews, tool calls) of the runs that had
    already finished were gone and only their records.jsonl line remained (protocol, Deviations)."""
    if fresh:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)
    os.environ.update({
        "TOXAGENT_DATABASE_URL": f"sqlite+aiosqlite:///{db}",
        "TOXAGENT_PREDICTOR_URL": predictor_url(),
        "TOXAGENT_STATIC_TOKENS": f"{TOKEN}:bench-user",
        "TOXAGENT_RUNTIME_KIND": runtime,
        "TOXAGENT_RELEASE_POLICY": "strict-reviewed-v2",
        "TOXAGENT_RESEARCH_PROVIDER": "europepmc",
        "TOXAGENT_INDEPENDENT_EVIDENCE": "on" if independent else "off",
        "TOXAGENT_RUN_DEADLINE_S": str(deadline_s),
        "TOXAGENT_TURN_DEADLINE_S": str(max(deadline_s - 200, 120)),
        "TOXAGENT_OBJECT_STORE_DIR": str(db.parent / "objects"),
        # The daily caps bound a public site; a benchmark is one operator's. 0 is "no limit".
        # (A first attempt named these wrongly, the caps stayed on, and 41 of 50 SciFact runs
        # were refused with spend_cap_reached after about three million tokens: protocol, Deviations.)
        "TOXAGENT_DAILY_RUNS_PER_USER": "0", "TOXAGENT_DAILY_TOKENS_PER_USER": "0",
        "TOXAGENT_DAILY_RUNS_WORKSPACE": "0", "TOXAGENT_DAILY_TOKENS_WORKSPACE": "0",
    })
    if runtime == "in_process":
        load_llm_env()


def build_app():
    from toxagent.api.app import create_app
    from toxagent.platform.config import Settings

    return create_app(Settings.from_env(), create_schema=True)


def install_scripted(app, script) -> None:
    """The scripted runtime at the same composition seam a real one uses (tests/e2e/test_scripted_runtime.py)."""
    from toxagent.domain.run import Intent
    from toxagent.harness.adapters.scripted import ScriptedRuntimeProvider
    from toxagent.harness.gateway import AgentRuntimeGateway

    provider = ScriptedRuntimeProvider(app.state.tool_registry, app.state.tool_runner, script)
    gateway = AgentRuntimeGateway(
        app.state.database, app.state.tool_registry, provider, app.state.settings.runtime,
        create_analysis=app.state.create_analysis)

    async def run_agentic(context) -> None:
        await gateway.execute(context)

    app.state.scheduler.register(Intent.DECISION_SUPPORT, run_agentic)
    app.state.runtime_gateway = gateway


async def wait_run(client, session_id: str, run_id: str, *, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        body = (await client.get(f"/v1/sessions/{session_id}/runs/{run_id}", headers=AUTH)).json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        if time.monotonic() > deadline:
            raise TimeoutError(f"{run_id} did not finish in {timeout:g}s")
        await asyncio.sleep(1.5)


async def post(client, session_id: str, payload: dict[str, Any], *, timeout: float) -> tuple[str, dict[str, Any]]:
    response = await client.post(f"/v1/sessions/{session_id}/messages", json=payload, headers=AUTH)
    if response.status_code != 202:
        raise RuntimeError(f"message refused: {response.status_code} {response.text[:300]}")
    run_id = response.json()["run_id"]
    return run_id, await wait_run(client, session_id, run_id, timeout=timeout)


async def new_session(client) -> str:
    return (await client.post("/v1/sessions", json={}, headers=AUTH)).json()["session_id"]


def append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


Step = Callable[[Any], Awaitable[None]]
