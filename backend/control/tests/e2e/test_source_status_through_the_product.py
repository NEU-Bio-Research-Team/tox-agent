"""A retraction takes a source out of use and lists what rested on it (M3, U22)."""
from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor
from tests.support.research import ACCEPTED_HIT, StubResearchProvider
from toxagent.research.providers.crossref_status import CrossrefStatusProvider

pytestmark = pytest.mark.anyio
CLAIM = "A retrieved study reports hERG channel blockade in a screened series."


def _crossref(kind):
    def handler(request):
        items = [] if kind is None else [{"DOI": "10.1/notice", "update-to": [{
            "DOI": "10.1000/example.doi", "type": kind, "source": "retraction-watch",
            "updated": {"date-parts": [[2025, 1, 9]]}}]}]
        return httpx.Response(200, json={"message": {"items": items}})
    return CrossrefStatusProvider(transport=httpx.MockTransport(handler))


async def _cited_answer(db, status_provider):
    state: dict = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        found = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "query": "hERG blockade", "limit": 3})
        evidence_id = state["evidence_id"] = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2", "answer_markdown": CLAIM,
            "claims": [{"local_ref": "lit", "kind": "scientific", "text": CLAIM,
                        "citation_ids": [evidence_id]}],
            "limitations": [{"code": "evidence_scope_limited", "text": ""},
                            {"code": "evidence_full_text_not_read", "text": ""}]})

    client_cm = api_client(db, StubPredictor(), research_provider=StubResearchProvider(hits=[ACCEPTED_HIT]),
                           source_status_provider=status_provider)
    return state, script, client_cm


async def test_a_retraction_rejects_the_record_and_lists_the_claims_that_rested_on_it(db):
    state, script, client_cm = await _cited_answer(db, _crossref("retraction"))
    async with client_cm as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Should hERG stop us developing this compound?")
        checked = await client.post(
            f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}/status-check", headers=AUTH)
        record = (await client.get(f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}",
                                   headers=AUTH)).json()
    body = checked.json()
    assert checked.status_code == 200 and body["state"] == "retracted" and body["record_rejected"] is True
    assert body["label"] == "A retraction notice names this paper."
    assert [c["text"] for c in body["affected_claims"]] == [CLAIM]
    assert record["status"] == "rejected" and "retracted: Crossref notice 10.1/notice" in record["rejection_reason"]


async def test_a_correction_is_reported_and_changes_nothing(db):
    state, script, client_cm = await _cited_answer(db, _crossref("correction"))
    async with client_cm as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Should hERG stop us developing this compound?")
        body = (await client.post(
            f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}/status-check", headers=AUTH)).json()
        record = (await client.get(f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}",
                                   headers=AUTH)).json()
    assert body["state"] == "corrected" and body["record_rejected"] is False
    assert record["status"] == "accepted" and body["affected_claims"]


async def test_no_notice_is_not_reported_as_nothing_wrong_and_lists_no_claims(db):
    state, script, client_cm = await _cited_answer(db, _crossref(None))
    async with client_cm as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Should hERG stop us developing this compound?")
        body = (await client.post(
            f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}/status-check", headers=AUTH)).json()
    assert body["state"] == "no_notice_found" and body["affected_claims"] == []
    assert "does not show that nothing is wrong" in body["label"]


async def test_the_check_is_closed_until_a_person_opens_it(db):
    state, script, client_cm = await _cited_answer(db, None)
    async with client_cm as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Should hERG stop us developing this compound?")
        closed = await client.post(
            f"/v1/sessions/{session_id}/evidence/{state['evidence_id']}/status-check", headers=AUTH)
    assert closed.status_code == 409 and "TOXAGENT_SOURCE_STATUS_ENABLED" in closed.text
