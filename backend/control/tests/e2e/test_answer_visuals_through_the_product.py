"""The figures of an answer, through the product: tool, observation, answer, route.

What these tests establish is that the figure is drawn from the observation the
answer rests on, that it is there when the narrative is not, and that the route
refuses what the answer route refuses. The drawing rules are in
``tests/unit/test_answer_visuals.py``.
"""
from __future__ import annotations

import pytest
from tests.e2e.test_fallback_keeps_the_subject import _UNGROUNDED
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
from toxagent.research.providers.chembl import ChemblMolecule, Neighbour
from toxagent.report.answer_visuals import KIND_LADDER, KIND_NEIGHBOURS, KIND_STRIP

pytestmark = pytest.mark.anyio


async def _answer_and_visuals(db, chembl, fda, ask=_say_nothing, *, tool=True, language="en"):
    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        if tool:
            await turn.call_tool("assess_prediction_standing", {})
        await ask(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, fda),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={"preferred_language": language},
                                    headers=AUTH)
        assert created.status_code == 201, created.text
        session_id = created.json()["session_id"]
        await _analyse(client, session_id, SMILES)
        run = await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(part["content"]["answer_id"]
                         for message in reversed(messages["messages"])
                         for part in message["parts"] if part["type"] == "answer_ref")
        visuals = await client.get(
            f"/v1/sessions/{session_id}/answers/{answer_id}/visuals", headers=AUTH)
        other = await client.get(
            f"/v1/sessions/{session_id}/answers/ans_nope/visuals", headers=AUTH)
    return run, visuals, other


async def test_a_run_that_checked_the_prediction_gets_its_figures(db):
    chembl = StubChembl(
        mine=[_activity(1, value="45000")],
        neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9", similarity=0.82)])
    run, response, _ = await _answer_and_visuals(db, chembl, StubFda())
    assert response.status_code == 200, response.text
    drawn = {v["kind"]: v for v in response.json()["visuals"]}
    assert set(drawn) == {KIND_LADDER, KIND_STRIP}
    assert "45 µM" in drawn[KIND_STRIP]["alt_text"] or "45000" in drawn[KIND_STRIP]["alt_text"]
    assert drawn[KIND_STRIP]["svg"].startswith("<svg") and "<script" not in drawn[KIND_STRIP]["svg"]
    assert drawn[KIND_LADDER]["observation_id"] == drawn[KIND_STRIP]["observation_id"]


async def test_a_source_that_was_down_shows_up_as_such_in_the_figure(db):
    _, response, _ = await _answer_and_visuals(db, StubChembl(down=True), StubFda())
    ladder = next(v for v in response.json()["visuals"] if v["kind"] == KIND_LADDER)
    assert "could not be asked" in ladder["alt_text"]


async def test_a_run_that_never_checked_has_an_empty_list_not_an_error(db):
    _, response, _ = await _answer_and_visuals(db, StubChembl(), StubFda(), tool=False)
    assert response.status_code == 200 and response.json()["visuals"] == []


async def test_an_unknown_answer_has_no_figures(db):
    _, _, other = await _answer_and_visuals(db, StubChembl(), StubFda())
    assert other.status_code == 404


async def test_the_figures_follow_the_sessions_language(db):
    chembl = StubChembl(mine=[_activity(1, value="45000")])
    _, response, _ = await _answer_and_visuals(db, chembl, StubFda(), language="vi")
    strip = next(v for v in response.json()["visuals"] if v["kind"] == KIND_STRIP)
    assert "Chính phân tử này" in strip["svg"] and "Chính phân tử này" not in strip["alt_text"]
    assert strip["alt_text"].startswith("Biểu đồ")


class ChemblWithStructures(StubChembl):
    """The neighbour search answers with the structure ChEMBL sends for each molecule."""

    async def neighbours(self, *, smiles, cutoff_percent, limit=100):
        return [Neighbour(ChemblMolecule("CHEMBL9", "CHEMBL9", "NEIGHBOUR", None, "CC(C)NCC(O)c1ccccc1"),
                          0.82)]


async def test_a_neighbours_structure_is_drawn_beside_the_molecule(db):
    chembl = ChemblWithStructures(
        mine=[_activity(1, value="45000")],
        neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9", similarity=0.82)])
    _, response, _ = await _answer_and_visuals(db, chembl, StubFda())
    drawn = {v["kind"]: v for v in response.json()["visuals"]}
    assert set(drawn) == {KIND_LADDER, KIND_STRIP, KIND_NEIGHBOURS}
    assert "CHEMBL9" in drawn[KIND_NEIGHBOURS]["alt_text"]
    assert "similarity 0.82" in drawn[KIND_NEIGHBOURS]["alt_text"]


async def test_a_neighbours_structure_is_never_shown_to_the_model(db):
    chembl = ChemblWithStructures(
        neighbours=[_activity(5, value="60000", same=False, parent="CHEMBL9", similarity=0.82)])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        seen["tool"] = await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={}, headers=AUTH)
        session_id = created.json()["session_id"]
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
    shown = seen["tool"]["model_view"]["rungs"]["measured_nearby"]["findings"][0]
    stored = seen["tool"]["canonical"]["rungs"]["measured_nearby"]["findings"][0]
    assert "smiles" not in shown and stored["smiles"] == "CC(C)NCC(O)c1ccccc1"


async def test_a_fallback_answer_keeps_the_ladders_verdict_and_its_figures(db):
    """Study 4: the ladder found 14 errors and none of the 14 fallbacks said so."""
    chembl = StubChembl(mine=[_activity(1, value="45000")])

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})
        for _ in range(4):
            if (await turn.call_tool("submit_grounded_answer", _UNGROUNDED))["status"] == "completed":
                return

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={}, headers=AUTH)
        session_id = created.json()["session_id"]
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(part["content"]["answer_id"] for message in reversed(messages["messages"])
                         for part in message["parts"] if part["type"] == "answer_ref")
        answer = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}", headers=AUTH)).json()
        visuals = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}/visuals",
                                    headers=AUTH)).json()

    assert answer["is_fallback"] is True
    said = {c["field_path"]: c["rendered_value"] for c in answer["claims"]}
    assert said["verdict"] == "defer" and said["mode"] == "direct"
    assert "defer" in answer["answer_markdown"]
    assert {v["kind"] for v in visuals["visuals"]} >= {KIND_LADDER, KIND_STRIP}
