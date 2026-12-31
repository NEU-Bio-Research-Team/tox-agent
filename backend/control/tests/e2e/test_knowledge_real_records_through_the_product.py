"""A compound the packs hold real records for, through the product (K1R, 2026-12-30).

Cisapride's hERG IC50 records come from ChEMBL (one passage per paper). When the session analyses
exactly that structure, the agent finds them by identity; the records say what each paper reported
and the pack says it is not approved. A different structure finds nothing, however similar.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

CISAPRIDE = "COc1cc(N)c(Cl)cc1C(=O)NC1CCN(CCCOc2ccc(F)cc2)CC1OC"
NEAR_MISS = "COc1cc(N)c(Cl)cc1C(=O)NC1CCN(CCCOc2ccc(F)cc2)CC1O"        # one methoxy fewer


async def _search_about(smiles: str) -> dict:
    state: dict = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        found = await turn.call_tool("search_knowledge", {"purpose": "about_subject", "query": "hERG IC50 reported"})
        state["found"] = found["model_view"]
        direct = next((r for r in found["model_view"]["results"] if r["kind"] == "direct_measurement"), None)
        if direct:
            read = await turn.call_tool("get_evidence_record", {"evidence_id": direct["evidence_id"]})
            state["read"] = read["model_view"]

    async with api_client(_DB[0], StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, smiles)
        await _post(client, session_id, "What has been reported about this compound's hERG block?")
    return state


_DB: list = []


@pytest.fixture(autouse=True)
def _bind_db(db):
    _DB[:] = [db]
    yield
    _DB.clear()


async def test_the_records_of_the_exact_structure_are_found_with_what_each_may_be_used_for():
    state = await _search_about(CISAPRIDE)
    results = state["found"]["results"]
    assert results, state["found"]
    assert {r["kind"] for r in results} <= {"direct_measurement", "same_subject_context"}
    assert all(r["passage_id"].startswith("K1R:CHEMBL1729:") for r in results)
    assert any(r["passage_id"].endswith(":summary") for r in results) or len(results) >= 3
    facts = state["read"]["knowledge_use"]
    assert facts["kind"] == "direct_measurement" and facts["pack_approved"] is False
    assert "measured_on_subject" in facts["allowed_claims"]
    assert "set_verdict" in facts["forbidden_claims"]          # a paper's value never sets the verdict


async def test_a_structure_that_differs_by_one_group_finds_none_of_them():
    state = await _search_about(NEAR_MISS)
    assert state["found"]["results"] == []
    assert state["found"]["empty_reason"] == "no pack holds a record about this subject"
