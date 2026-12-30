"""The inspector against a real run: it draws it, and it cannot change anything."""

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from toxagent.domain.run import Intent
from toxagent.harness.adapters.scripted import ScriptedRuntimeProvider
from toxagent.harness.gateway import AgentRuntimeGateway
from toxagent.inspector.app import create_inspector_app
from toxagent.inspector.store import read_only_engine

from tests.support.api import AUTH, api_client, wait_for_run
from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio


async def _install(client, script) -> None:
    app = client.app
    provider = ScriptedRuntimeProvider(app.state.tool_registry, app.state.tool_runner, script)
    gateway = AgentRuntimeGateway(
        app.state.database, app.state.tool_registry, provider, app.state.settings.runtime,
        create_analysis=app.state.create_analysis,
    )

    async def run_agentic(context) -> None:
        await gateway.execute(context)

    app.state.scheduler.register(Intent.DECISION_SUPPORT, run_agentic)
    app.state.runtime_gateway = gateway


async def test_a_finished_run_is_drawn_and_the_database_stays_untouchable(db):
    if db._engine.dialect.name != "sqlite":
        pytest.skip("the read-only check opens the SQLite file directly")
    analysis_id = ""

    async def script(turn) -> None:
        sliced = await turn.call_tool("get_analysis_slice", {
            "analysis_id": analysis_id, "section": "herg", "fields": ["probability_blocker"]})
        value = sliced["model_view"]["values"]["probability_blocker"]
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2",
            "answer_markdown": "The predicted hERG blocker probability is 0.731.",
            "claims": [{"local_ref": "claim_1", "kind": "numeric",
                        "text": "The predicted hERG blocker probability is 0.731.",
                        "observation_id": value["observation_id"], "field_path": value["field_path"],
                        "transform": "round:3"}],
            "limitations": [{"code": "uncalibrated_probability", "text": ""}],
            "recommended_next_steps": []})

    async with api_client(db, StubPredictor()) as client:
        await _install(client, script)
        sid = (await client.post("/v1/sessions", json={}, headers=AUTH)).json()["session_id"]
        first = await client.post(f"/v1/sessions/{sid}/messages", json={"molecule": {"smiles": ASPIRIN}}, headers=AUTH)
        await wait_for_run(client, sid, first.json()["run_id"])
        analysis_id = (await client.get(f"/v1/sessions/{sid}", headers=AUTH)).json()["active_analysis"]["analysis_id"]
        sent = await client.post(f"/v1/sessions/{sid}/messages", headers=AUTH, json={
            "intent_hint": "ask_report", "content": [{"type": "text", "text": "What does the predictor say about the applicability status?"}]})
        run_id = sent.json()["run_id"]
        assert (await wait_for_run(client, sid, run_id))["status"] == "completed"

    url = f"sqlite+aiosqlite:///{db._engine.url.database}"
    engine = read_only_engine(url)
    app = create_inspector_app(engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8099") as viewer:
        listed = (await viewer.get("/api/runs")).json()["runs"]
        assert run_id in [r["run_id"] for r in listed]
        question = next(r for r in listed if r["run_id"] == run_id)["question"]
        assert question == "What does the predictor say about the applicability status?"
        assert any(ASPIRIN in r["question"] for r in listed), "a run with no text is titled by its molecule"
        row = next(r for r in listed if r["run_id"] == run_id)
        assert row["duration_ms"] is not None and "tokens" in row and "model_calls" in row

        flow = (await viewer.get(f"/api/runs/{run_id}/flow")).json()
        titles = [n["title"] for n in flow["nodes"]]
        assert titles[0] == "Question" and titles[-1] == "Result"
        assert "get_analysis_slice" in titles and "submit_grounded_answer" in titles and "Answer" in titles
        assert flow["summary"]["tool_calls"] == 2
        assert flow["io"]["input"] == "What does the predictor say about the applicability status?" and flow["io"]["output"]["kind"] == "answer"
        assert all(s["tab"] in ("input", "output", "meta") for n in flow["nodes"] for s in n["sections"])
        call = next(n for n in flow["nodes"] if n["title"] == "get_analysis_slice")
        assert {s["tab"] for s in call["sections"]} >= {"input", "meta"}

        assert (await viewer.get("/api/runs/run_nope/flow")).status_code == 404

        # what keeps a page open in another tab from reading this, and what keeps it from writing
        assert (await viewer.get("/api/runs", headers={"host": "attacker.example"})).status_code == 403
        assert (await viewer.post("/api/runs")).status_code == 405
        page = await viewer.get("/")
        assert "script-src 'self'" in page.headers["content-security-policy"]
        assert (await viewer.get("/static/inspector.js")).status_code == 200
        assert (await viewer.get("/static/../app.py")).status_code == 404

    async with engine.connect() as conn:
        with pytest.raises(OperationalError):
            await conn.execute(text("DELETE FROM runs"))
    await engine.dispose()


async def test_a_database_from_before_the_last_migrations_is_named_not_a_500(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE runs (id TEXT)")      # the other tables are missing
    engine = read_only_engine(f"sqlite+aiosqlite:///{path}")
    app = create_inspector_app(engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as viewer:
        reply = await viewer.get("/api/runs/run_x/flow")
        assert reply.status_code == 409 and "migrations" in reply.json()["detail"]
    await engine.dispose()
