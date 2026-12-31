"""Discussing a compound with no measurement of its own, through the product (M2, Y-04).

The Y-04 story, with the shipped packs: the model predicts activity for a
compound nobody has measured. The agent asks the packs about the compound
(nothing), then about the principle (an assay's known limits), reads one
passage and answers -- citing it as background, with its pack's approval state
on record. The passage becomes an ordinary evidence record, so everything that
already guards a citation applies to it.
"""
from __future__ import annotations

import json

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

LIMITS = [{"code": "evidence_scope_limited", "text": ""},
          {"code": "evidence_full_text_not_read", "text": ""},
          {"code": "background_not_measurement", "text": ""},
          {"code": "knowledge_pack_not_approved", "text": ""}]
CLAIM = "A review of Tox21 data analysis describes artefacts that can produce assay signals."


async def test_a_principle_is_found_read_and_cited_as_background_for_a_compound_with_no_data(db):
    state: dict = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return  # the independent review of the answer: not under test here
        about = await turn.call_tool("search_knowledge", {
            "purpose": "about_subject", "query": "androgen receptor assay result"})
        found = await turn.call_tool("search_knowledge", {
            "purpose": "principle", "query": "Can androgen receptor assay signals be artefacts?"})
        state["about"], state["found"] = about["model_view"], found["model_view"]
        wanted = next(r for r in found["model_view"]["results"]
                      if r["passage_id"] == "K2:PMID25904095:abstract")
        read = await turn.call_tool("get_evidence_record", {"evidence_id": wanted["evidence_id"]})
        state["read"] = read["model_view"]
        state["submitted"] = await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2", "answer_markdown": CLAIM,
            "claims": [{"local_ref": "artefacts", "kind": "scientific", "text": CLAIM,
                        "citation_ids": [wanted["evidence_id"]]}],
            "limitations": LIMITS})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        run = await _post(client, session_id, "Y-04 has only a predicted NR-AR signal. What can we say?")
        assert run["status"] == "completed", run
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(p["content"]["answer_id"] for m in reversed(messages["messages"])
                         for p in m["parts"] if p["type"] == "answer_ref")
        answer = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}", headers=AUTH)).json()
        evidence_id = answer["claims"][0]["citation_ids"][0]
        record = (await client.get(f"/v1/sessions/{session_id}/evidence/{evidence_id}", headers=AUTH)).json()

    # Nothing about the compound; the empty answer says why, and does not close the principle flow.
    assert state["about"]["results"] == []
    assert state["about"]["empty_reason"] == "no pack holds a record about this subject"
    # The principle flow found a paper that never names the compound.
    assert any(r["passage_id"] == "K2:PMID25904095:abstract" for r in state["found"]["results"])
    assert all(r["kind"] == "general_principle" for r in state["found"]["results"])
    assert state["found"]["searched"] and "pack_approved" in state["found"]["results"][0]
    # Each result says how much of its work the passage is, so "the paper shows" is never said of an abstract.
    assert all(r["source_access"] and r["unit_kind"] for r in state["found"]["results"])
    assert next(r for r in state["found"]["results"]
                if r["passage_id"] == "K2:PMID25904095:abstract")["source_access"] == "abstract_only"
    # The record the model read carries what the passage may and may not be used for.
    facts = state["read"]["knowledge_use"]
    assert facts["pack_approved"] is False and facts["kind"] == "general_principle"
    assert "measured_on_subject" in facts["forbidden_claims"]
    assert "explain_assay_limit" in facts["allowed_claims"]
    # And the answer was accepted, citing it.
    assert state["submitted"]["status"] == "completed", state["submitted"]
    assert answer["claims"][0]["citation_ids"] == [evidence_id]
    assert record["relevance_assessment"]["relevance"] == "contextual"
    assert record["relevance_assessment"]["reason_codes"][0] == "knowledge_pack"
    assert json.dumps(record["normalized_facts"]["knowledge"]["source_rights"])


async def test_a_passage_can_be_asked_for_twice_and_is_one_source(db):
    state: dict = {}

    async def script(turn) -> None:
        for key in ("first", "again"):
            found = await turn.call_tool("search_knowledge", {
                "purpose": "principle", "query": "hERG potassium channel arrhythmia", "limit": 3})
            state[key] = [r["evidence_id"] for r in found["model_view"]["results"]]
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2", "answer_markdown": "Noted.", "claims": [],
            "limitations": []})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Explain the hERG potassium channel in plain words.")
    assert state["first"] and state["first"] == state["again"]


async def test_leaning_on_a_background_passage_owes_the_reader_the_caveat(db):
    state: dict = {}

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        found = await turn.call_tool("search_knowledge", {
            "purpose": "principle", "query": "Tox21 artefacts in qHTS assays"})
        evidence_id = found["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        draft = {"schema_version": "grounded-answer-v2", "answer_markdown": CLAIM,
                 "claims": [{"local_ref": "artefacts", "kind": "scientific", "text": CLAIM,
                             "citation_ids": [evidence_id]}],
                 "limitations": [{"code": "evidence_scope_limited", "text": ""}]}
        state["refused"] = await turn.call_tool("submit_grounded_answer", draft)
        state["accepted"] = await turn.call_tool("submit_grounded_answer", {
            **draft, "limitations": LIMITS})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Explain the assay limits for NR-AR in plain words.")
    refused = state["refused"]
    assert refused["status"] == "error"
    assert "background_not_measurement" in json.dumps(refused)
    # Every packaged pack is still unapproved, so a preview owes its own label as well.
    assert "knowledge_pack_not_approved" in json.dumps(refused)
    assert state["accepted"]["status"] == "completed", state["accepted"]


# ---- the contract for a compound with no measurement of its own --------------------------------

HYPOTHESIS = {
    "statement": "The predicted NR-AR signal may reflect assay interference rather than receptor activity.",
    "bridge": ["This compound is autofluorescent or cytotoxic in the assay's cell line."],
    "decision_limit": "Whether this compound is active at the androgen receptor is not concluded.",
    "next_question": "Do you have a measurement of this exact compound, with a counter-screen for cytotoxicity?",
}


async def _brief_script(state, brief_edit):
    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        found = await turn.call_tool("search_knowledge", {
            "purpose": "principle", "query": "Tox21 artefacts in qHTS assays", "limit": 2})
        evidence_id = found["model_view"]["results"][0]["evidence_id"]
        if state.get("read_it", True):
            await turn.call_tool("get_evidence_record", {"evidence_id": evidence_id})
        brief = {"endpoint": "tox21", "task": "NR-AR", "hypotheses": [
            {**HYPOTHESIS, "principle_evidence_ids": [evidence_id]}]}
        brief_edit(brief, evidence_id)
        state["brief"] = await turn.call_tool("submit_theory_brief", brief)
    return script


async def _run_brief(db, state, brief_edit=lambda brief, evidence_id: None):
    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, await _brief_script(state, brief_edit))
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Y-04 has only a predicted NR-AR signal. What can we say?")
        return client, session_id


async def test_a_brief_that_meets_the_contract_is_stored_and_drawn(db):
    state: dict = {}
    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, await _brief_script(state, lambda b, e: None))
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Y-04 has only a predicted NR-AR signal. What can we say?")
        observation_id = state["brief"]["observation_ids"][0]
        observation = (await client.get(
            f"/v1/sessions/{session_id}/observations/{observation_id}", headers=AUTH)).json()
    assert state["brief"]["status"] == "completed", state["brief"]
    view = state["brief"]["model_view"]
    assert view["evidence_mode"] == "unchecked"
    gaps = view["hypotheses"][0]["gaps"]
    assert "no record of this compound supports or challenges this reading" in gaps[0]
    assert any("independent-evidence check was not run" in g for g in gaps)
    assert observation["schema_version"] == "theory-brief-v1"
    assert "background_not_measurement" in observation["required_limitations"]


async def test_the_brief_is_drawn_as_a_diagram_beside_the_answer(db):
    state: dict = {}

    async def answering(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        await (await _brief_script(state, lambda b, e: None))(turn)
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2",
            "answer_markdown": "There is a prediction and no measurement; the brief sets out how to read it.",
            "claims": [], "limitations": []})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, answering)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Y-04 has only a predicted NR-AR signal. What can we say?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(p["content"]["answer_id"] for m in reversed(messages["messages"])
                         for p in m["parts"] if p["type"] == "answer_ref")
        body = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}/visuals",
                                 headers=AUTH)).json()
    (figure,) = [v for v in body["visuals"] if v["kind"] == "hypothesis_map"]
    kinds = {n["kind"] for n in figure["data"]["nodes"]}
    assert kinds == {"fact", "principle", "hypothesis", "gap"}
    assert figure["svg"].startswith("<svg") and "<script" not in figure["svg"]
    dashed = [e for e in figure["data"]["edges"] if not e["grounded"]]
    assert dashed and all(e["kind"] in ("assumes", "alternative") for e in dashed)
    assert "NR-AR" in " ".join(n["text"] for n in figure["data"]["nodes"] if n["kind"] == "fact")
    assert "pack not yet approved" in figure["alt_text"] or "gói chưa được duyệt" in figure["alt_text"]


@pytest.mark.parametrize("edit, said", [
    (lambda b, e: b["hypotheses"][0].update(bridge=[]), "bridge"),
    (lambda b, e: b["hypotheses"][0].update(principle_evidence_ids=["evd_" + "0" * 32]),
     "not an accepted record"),
    (lambda b, e: b["hypotheses"][0].update(support=[e]), "principle passage"),
])
async def test_a_brief_that_skips_a_part_of_the_contract_is_refused_with_the_reason(db, edit, said):
    state: dict = {}
    await _run_brief(db, state, edit)
    refused = state["brief"]
    assert refused["status"] == "error", refused
    assert said in json.dumps(refused)


async def test_a_principle_the_run_never_read_is_refused(db):
    state: dict = {"read_it": False}
    await _run_brief(db, state)
    assert state["brief"]["status"] == "error"
    assert "was not read in this run" in json.dumps(state["brief"])


async def test_a_task_named_by_key_returns_the_assays_own_description_first_with_its_card(db):
    state: dict = {}

    async def script(turn) -> None:
        found = await turn.call_tool("search_knowledge", {
            "purpose": "principle", "query": "What are the limits of this assay?", "topics": ["NR-AR"]})
        state["results"] = found["model_view"]["results"]
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2", "answer_markdown": "Noted.", "claims": [],
            "limitations": []})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "What are the limits of the NR-AR assay?")
    results = state["results"]
    assert results and results[0]["passage_id"].endswith((":overview", ":protocol"))
    first = results[0]["task_cards"][0]
    assert (first["task_id"], first["challenge_aid"], first["assay_role"]) == ("NR-AR", "743040", "agonist")
    # The mapping to the project's own dataset was never checked by a person, and the result says so.
    assert first["mapping_status"] == "reference_only" and first["role_of_this_passage"] == "label_source"
    # A passage no card cites carries no card.
    assert all("task_cards" not in r for r in results if "misreading" in r["passage_id"])


async def test_figure_2_of_a_named_paper_is_looked_up_and_points_at_its_own_asset(db):
    state: dict = {}

    async def script(turn) -> None:
        for key, query in (("named", "Hình 2 của PMID 26811972"), ("bare", "Figure 1"),
                           ("absent", "Figure 9 of PMID 26811972"), ("panel", "Figure 2b of PMID 26811972")):
            state[key] = (await turn.call_tool("search_knowledge", {
                "purpose": "principle", "query": query}))["model_view"]
        await turn.call_tool("submit_grounded_answer", {
            "schema_version": "grounded-answer-v2", "answer_markdown": "Noted.", "claims": [],
            "limitations": []})

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Explain the assay limits for NR-AR in plain words.")
    (named,) = state["named"]["results"]
    assert named["passage_id"] == "K4:PMID26811972:f2:caption" and named["asset_ref"] == "K4:PMID26811972:f2"
    assert named["display"]["mode"] == "link_only"          # the pack holds no pixels of it
    assert state["named"]["lookup"]["status"] == "found" and state["named"]["ranking"] == "figure-reference-v1"
    # Two papers have a Figure 1: the lookup does not pick one (no figure-reference result, a note saying
    # to name the paper), and the question is still searched as an ordinary one.
    assert state["bare"]["ranking"] != "figure-reference-v1"
    assert state["bare"]["lookup"]["status"] == "ambiguous" and "name the paper" in state["bare"]["lookup"]["note"]
    assert len(state["bare"]["lookup"]["candidates"]) > 1
    # A figure the paper does not have is not replaced by a similar one.
    assert state["absent"]["results"] == [] and "no pack holds figure 9" in state["absent"]["empty_reason"]
    # The pack holds the whole figure, and the result says not to describe one panel.
    assert "panel_note" in state["panel"]["lookup"] and len(state["panel"]["results"]) == 1
