"""Try without a source, through the product (M1, U31).

X-17's story with the stubs the standing tests already use: the model predicts
a blocker; one direct measurement says the other way (D1); a second, from
another document, says the same as the model (D2). The reader sets D1 aside,
looks, sets D2 aside, looks, and asks again with nothing set aside. The stored
check, the prediction and the case never move.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime
from tests.e2e.test_standing_through_the_product import (
    LADDER,
    SMILES,
    StubChembl,
    StubCompound,
    StubFda,
    _activity,
    _say_nothing,
)
from tests.support.api import AUTH, api_client, settings
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


async def _with_client(db, chembl, scenario, *, language="en"):
    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={"preferred_language": language},
                                    headers=AUTH)
        session_id = created.json()["session_id"]
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(part["content"]["answer_id"] for message in reversed(messages["messages"])
                         for part in message["parts"] if part["type"] == "answer_ref")
        summary = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}/visuals",
                                    headers=AUTH)).json()["summary"]
        return await scenario(client, session_id, summary["observation_id"])


async def _ask(client, session_id, observation_id, exclude):
    response = await client.post(
        f"/v1/sessions/{session_id}/observations/{observation_id}/what-if",
        json={"exclude": exclude}, headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


async def test_two_sources_that_disagree_and_what_each_one_does_to_the_verdict(db):
    chembl = StubChembl(mine=[_activity(1, value="45000", document="CHEMBL_D1"),
                              _activity(2, value="3000", document="CHEMBL_D2")])

    async def scenario(client, session_id, observation_id):
        stored_before = (await client.get(
            f"/v1/sessions/{session_id}/observations/{observation_id}", headers=AUTH)).json()
        stored = await _ask(client, session_id, observation_id, [])
        d1 = next(s["ref"] for s in stored["sources"] if s["written"] == "45000")
        d2 = next(s["ref"] for s in stored["sources"] if s["written"] == "3000")
        no_d1 = await _ask(client, session_id, observation_id, [d1])
        no_d2 = await _ask(client, session_id, observation_id, [d2])
        both = await _ask(client, session_id, observation_id, [d1, d2])
        restored = await _ask(client, session_id, observation_id, [])
        stored_after = (await client.get(
            f"/v1/sessions/{session_id}/observations/{observation_id}", headers=AUTH)).json()
        return stored, no_d1, no_d2, both, restored, stored_before, stored_after

    stored, no_d1, no_d2, both, restored, before, after = await _with_client(db, chembl, scenario)

    assert stored["base"]["verdict"] == "undetermined"
    assert stored["base"]["why_undetermined"] == "direct_measurements_disagree"
    assert stored["changed"] == [] and stored["label"] == "hypothetical"
    assert (no_d1["scenario"]["verdict"], no_d1["base"]["verdict"]) == ("corroborated", "undetermined")
    assert no_d2["scenario"]["verdict"] == "defer"
    assert both["scenario"]["why_undetermined"] == "no_direct_measurement"
    assert both["scenario"]["mode"] != "direct"
    # Setting aside never edits anything: the original is what it was, and asking
    # again with nothing set aside is the restore.
    assert restored["scenario"] == restored["base"] == stored["base"]
    assert before == after
    assert no_d1["record_changed"] is False and "model_prediction" in no_d1["unchanged"]


async def test_two_rows_of_one_document_are_one_source(db):
    chembl = StubChembl(mine=[_activity(1, value="45000", document="CHEMBL_D1"),
                              _activity(2, value="50000", document="CHEMBL_D1")])

    async def scenario(client, session_id, observation_id):
        stored = await _ask(client, session_id, observation_id, [])
        return stored, await _ask(client, session_id, observation_id,
                                  [stored["sources"][0]["ref"]])

    stored, without_it = await _with_client(db, chembl, scenario)
    assert stored["base"]["independent_origins"] == 1
    assert without_it["scenario"]["independent_origins"] == 0


async def test_a_ref_the_check_does_not_hold_is_an_answer_not_an_error(db):
    async def scenario(client, session_id, observation_id):
        return await _ask(client, session_id, observation_id, ["evd_" + "0" * 32])

    result = await _with_client(db, StubChembl(mine=[_activity(1, value="45000")]), scenario)
    assert result["unknown_refs"] == ["evd_" + "0" * 32] and result["changed"] == []


async def test_only_an_independent_evidence_check_can_be_explored(db):
    async def scenario(client, session_id, observation_id):
        return await client.post(
            f"/v1/sessions/{session_id}/observations/obs_{'0' * 32}/what-if",
            json={"exclude": []}, headers=AUTH)

    response = await _with_client(db, StubChembl(mine=[_activity(1, value="45000")]), scenario)
    assert response.status_code == 404
