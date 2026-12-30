"""An agency page collected into K5, found and read by the agent through the product (2026-12-30)."""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


async def test_the_agency_text_is_found_without_leaving_the_machine_and_read_with_its_rights(db):
    state: dict = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        found = await turn.call_tool("search_knowledge", {
            "purpose": "principle", "query": "best practice considerations for in vitro hERG studies"})
        state["found"] = found["model_view"]
        agency = next((r for r in found["model_view"]["results"] if r["passage_id"].startswith("K5:")), None)
        if agency:
            state["read"] = (await turn.call_tool("get_evidence_record", {"evidence_id": agency["evidence_id"]}))["model_view"]

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "How should an in vitro hERG assay be run?")   # reads, does not answer
    results = state["found"]["results"]
    assert any(r["passage_id"].startswith("K5:") for r in results), [r["passage_id"] for r in results]
    assert all(r["kind"] == "general_principle" for r in results)
    use = state["read"]["knowledge_use"]
    assert use["pack_approved"] is False and use["kind"] == "general_principle"
    assert "measured_on_subject" in use["forbidden_claims"] and "set_verdict" in use["forbidden_claims"]
    assert "describe_method" in use["allowed_claims"]
