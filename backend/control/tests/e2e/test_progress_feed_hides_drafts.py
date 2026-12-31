"""The feed a reader loads while a run works shows milestones, not the draft.

Through the product on the scripted runtime: the model searches, reads and
submits a draft. Everything the session's event list serves -- which is also
what a reconnecting stream replays -- must be free of the draft's words, and
must still say what happened (which tool, in what order).
"""
from __future__ import annotations

import json

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor
from tests.support.research import ACCEPTED_HIT, StubResearchProvider

pytestmark = pytest.mark.anyio

DRAFT_SENTENCE = "A retrieved study reports hERG channel blockade in a screened series."


async def test_a_submitted_draft_never_reaches_the_event_feed(db):
    state: dict = {}

    async def script(turn) -> None:
        found = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "query": "hERG blockade", "limit": 3})
        evidence_id = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2",
            "answer_markdown": DRAFT_SENTENCE,
            "claims": [{"local_ref": "lit", "kind": "scientific", "text": DRAFT_SENTENCE,
                        "citation_ids": [evidence_id]}],
            "limitations": [{"code": "evidence_scope_limited", "text": ""},
                            {"code": "evidence_full_text_not_read", "text": ""}],
        })

    provider = StubResearchProvider(hits=[ACCEPTED_HIT])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Should hERG stop us developing this compound?")
        events = (await client.get(f"/v1/sessions/{session_id}/events:list",
                                   params={"limit": 500}, headers=AUTH)).json()["events"]

    started = [e for e in events if e["type"] == "tool.started"]
    assert {e["payload"]["tool_name"] for e in started} >= {
        "search_toxicology_evidence", "get_evidence_record", "submit_grounded_answer"}
    assert DRAFT_SENTENCE not in json.dumps(events, ensure_ascii=False)
    submit = next(e for e in started if e["payload"]["tool_name"] == "submit_grounded_answer")
    assert submit["payload"]["arguments_preview"] is None
    search = next(e for e in started if e["payload"]["tool_name"] == "search_toxicology_evidence")
    assert "hERG blockade" in search["payload"]["arguments_preview"]
