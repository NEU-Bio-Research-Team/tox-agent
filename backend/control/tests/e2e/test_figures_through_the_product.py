"""Asking for, changing and taking back a figure beside an answer (M3).

"Đổi sang dạng bảng", "bỏ phần chất gần giống", "mở hình 4 của bài báo": the
reader names what to show; the server draws it from what the answer rests on, or
says it cannot. Nothing is edited and nothing is lost: a change is a new row, and
taking a figure back marks it.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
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


@pytest.fixture(autouse=True)
def _the_figures_that_exist_only_to_be_refused(monkeypatch):
    """The refusal cases use figures written for tests (``K4:fixture-denied``), which a deployment in its
    default pilot mode does not serve (PR I of the K1-K5 plan); these tests serve them on purpose."""
    monkeypatch.setenv("TOXAGENT_KNOWLEDGE_MODE", "test")


async def _answer_id(client, session_id: str) -> str:
    messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    return next(p["content"]["answer_id"] for m in reversed(messages["messages"])
                for p in m["parts"] if p["type"] == "answer_ref")


async def _visuals(client, session_id, answer_id) -> dict:
    return (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}/visuals",
                             headers=AUTH)).json()


def _url(session_id, answer_id, *tail):
    return "/".join([f"/v1/sessions/{session_id}/answers/{answer_id}/figures", *tail])


async def _on_a_lookup(db, callback):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "What is the hERG score?")
        return await callback(client, session_id, await _answer_id(client, session_id))


async def _on_a_checked_answer(db, callback):
    chembl = StubChembl(mine=[_activity(1, value="45000", document="CHEMBL_D1"),
                              _activity(2, value="3000", document="CHEMBL_D2")],
                        neighbours=[])

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})
        await _say_nothing(turn, None)

    async with api_client(db, StubPredictor(), independent_evidence_providers=(chembl, StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
        return await callback(client, session_id, await _answer_id(client, session_id))


async def test_a_score_bar_can_be_asked_for_and_taken_back(db):
    async def go(client, session_id, answer_id):
        before = await _visuals(client, session_id, answer_id)
        created = await client.post(_url(session_id, answer_id), headers=AUTH, json={
            "kind": "score_bar", "spec": {"endpoint": "herg"}})
        again = await client.post(_url(session_id, answer_id), headers=AUTH, json={
            "kind": "score_bar", "spec": {"endpoint": "herg"}})
        shown = await _visuals(client, session_id, answer_id)
        removed = await client.delete(_url(session_id, answer_id, created.json()["figure_id"]),
                                      headers=AUTH)
        after = await _visuals(client, session_id, answer_id)
        return before, created, again, shown, removed, after

    before, created, again, shown, removed, after = await _on_a_lookup(db, go)
    assert before["visuals"] == []
    assert created.status_code == 200 and created.json()["created"] is True
    assert again.json() == {**created.json(), "created": False}     # the same figure is not added twice
    (bar,) = shown["visuals"]
    assert bar["kind"] == "score_bar" and bar["figure_created_by"] == "user"
    assert removed.status_code == 204 and after["visuals"] == []


async def test_a_figure_may_only_draw_what_the_answer_rests_on(db):
    async def go(client, session_id, answer_id):
        return [
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "score_bar", "spec": {"endpoint": "clintox"}}),
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "evidence_table", "spec": {"observation_id": "obs_x"}}),
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "score_bar", "spec": {"endpoint": "herg", "url": "http://x/y.png"}}),
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "hypothesis_map", "spec": {"brief_id": "obs_x"}}),
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "source_figure", "spec": {"asset_ref": "K4:nope"}}),
        ]

    no_clintox, no_check, smuggled, not_creatable, no_asset = await _on_a_lookup(db, go)
    assert no_clintox.status_code == 400 and "draws only what its answer rests on" in no_clintox.text
    assert no_check.status_code == 400 and "no independent-evidence check" in no_check.text
    assert smuggled.status_code == 400 and "takes" in smuggled.text
    assert not_creatable.status_code == 400 and "cannot be asked for" in not_creatable.text
    assert no_asset.status_code == 404


async def test_the_sources_of_a_check_can_be_asked_for_as_a_table(db):
    async def go(client, session_id, answer_id):
        await client.post(_url(session_id, answer_id), headers=AUTH,
                          json={"kind": "evidence_table", "spec": {"observation_id": "ignored"}})
        return await _visuals(client, session_id, answer_id)

    body = await _on_a_checked_answer(db, go)
    (table,) = [v for v in body["visuals"] if v["kind"] == "evidence_table"]
    assert table["media_type"] == "application/json" and table["svg"] == ""
    values = [row["cells"][2] for row in table["data"]["rows"]]
    assert sorted(values) == ["3000 nM", "45000 nM"]
    assert table["data"]["columns"][0] == "Source"


async def test_the_checks_own_figures_can_be_left_out_and_shown_again(db):
    async def go(client, session_id, answer_id):
        first = await _visuals(client, session_id, answer_id)
        hidden = await client.post(_url(session_id, answer_id), headers=AUTH,
                                   json={"kind": "hide_figure", "spec": {"target": "standing_strip"}})
        second = await _visuals(client, session_id, answer_id)
        await client.delete(_url(session_id, answer_id, hidden.json()["figure_id"]), headers=AUTH)
        third = await _visuals(client, session_id, answer_id)
        refused = await client.post(_url(session_id, answer_id), headers=AUTH,
                                    json={"kind": "hide_figure", "spec": {"target": "score_bar"}})
        return first, second, third, hidden.json()["figure_id"], refused

    first, second, third, figure_id, refused = await _on_a_checked_answer(db, go)
    def kinds(body):
        return {v["kind"] for v in body["visuals"]}

    assert "standing_strip" in kinds(first) and "standing_strip" not in kinds(second)
    assert second["hidden_figures"] == [{"figure_id": figure_id, "target": "standing_strip"}]
    assert kinds(third) == kinds(first) and "hidden_figures" not in third
    assert refused.status_code == 400
    # The summary above the answer is not a figure and is never hidden.
    assert second["summary"] is not None


async def test_a_figure_of_a_paper_is_shown_as_far_as_its_rights_go(db):
    async def go(client, session_id, answer_id):
        for ref in ("K4:commons-caffeine", "K4:PMID26811972:f4", "K4:fixture-denied"):
            await client.post(_url(session_id, answer_id), headers=AUTH,
                              json={"kind": "source_figure", "spec": {"asset_ref": ref}})
        shown = await _visuals(client, session_id, answer_id)
        return {v["data"]["asset_ref"]: v for v in shown["visuals"] if v["kind"] == "source_figure"}

    shown = await _on_a_lookup(db, go)
    held, link, denied = (shown[r] for r in ("K4:commons-caffeine", "K4:PMID26811972:f4", "K4:fixture-denied"))
    assert held["data"]["display"]["mode"] == "embed"
    assert held["data"]["file_url"] == "/v1/knowledge/assets/K4:commons-caffeine/file"
    assert link["data"]["display"]["mode"] == "link_only" and link["data"]["file_url"] is None
    assert "AUC-ROC" in link["caption"] and "CC BY 4.0" in link["data"]["display"]["attribution"]
    assert denied["data"]["display"]["mode"] == "link_only" and denied["data"]["file_url"] is None
    assert "deny showing" in denied["data"]["display"]["reason"]


async def test_changing_a_figure_adds_a_revision_and_keeps_the_old_one_on_record(db):
    async def go(client, session_id, answer_id):
        first = await client.post(_url(session_id, answer_id), headers=AUTH,
                                  json={"kind": "source_figure", "spec": {"asset_ref": "K4:fixture-denied"}})
        second = await client.post(_url(session_id, answer_id), headers=AUTH, json={
            "kind": "source_figure", "spec": {"asset_ref": "K4:PMID26811972:f1"},
            "replace_figure_id": first.json()["figure_id"]})
        shown = await _visuals(client, session_id, answer_id)
        async with client.app.state.database.unit_of_work() as uow:
            history = await uow.answer_figures.list_for_answer(answer_id, include_history=True)
        return first.json(), second.json(), shown, history

    first, second, shown, history = await _on_a_lookup(db, go)
    assert (first["revision"], second["revision"]) == (1, 2)
    assert [v["figure_revision"] for v in shown["visuals"]] == [2]
    assert {(h["id"], h["status"]) for h in history} == {
        (first["figure_id"], "superseded"), (second["figure_id"], "active")}
    assert next(h for h in history if h["id"] == second["figure_id"])["supersedes_id"] == first["figure_id"]


# ---- by saying so ----------------------------------------------------------------------------


async def _say(client, session_id, text):
    run = await _post(client, session_id, text)
    messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    reply = messages["messages"][-1]
    return run, reply


async def test_the_reader_can_change_the_last_answers_figures_by_saying_so_with_no_model(db):
    async def go(client, session_id, answer_id):
        out = {}
        out["table_run"], out["table_reply"] = await _say(client, session_id, "Đổi sang dạng bảng")
        out["table_visuals"] = await _visuals(client, session_id, answer_id)
        _, out["again_reply"] = await _say(client, session_id, "Show it as a table")
        out["hide_run"], out["hide_reply"] = await _say(client, session_id, "Bỏ phần chất gần giống")
        out["hidden_visuals"] = await _visuals(client, session_id, answer_id)
        _, out["show_reply"] = await _say(client, session_id, "Hiện lại")
        out["shown_visuals"] = await _visuals(client, session_id, answer_id)
        out["answer_id"] = answer_id
        return out

    out = await _on_a_checked_answer(db, go)
    assert out["table_run"]["status"] == "completed"
    edit = out["table_reply"]["parts"][0]["content"]
    assert edit["figure_edit"]["answer_id"] == out["answer_id"] and edit["figure_edit"]["figure_ids"]
    assert "table of the check's sources" in edit["text"]
    assert [v["kind"] for v in out["table_visuals"]["visuals"]].count("evidence_table") == 1
    assert "already shown" in out["again_reply"]["parts"][0]["content"]["text"]
    assert out["hidden_visuals"]["hidden_figures"][0]["target"] == "neighbour_panel"
    assert "not deleted" in out["hide_reply"]["parts"][0]["content"]["text"]
    assert "hidden_figures" not in out["shown_visuals"]
    assert "shown again" in out["show_reply"]["parts"][0]["content"]["text"]


async def test_a_question_that_only_mentions_a_figure_is_still_a_question(db):
    async def go(client, session_id, answer_id):
        run = await _post(client, session_id, "What does the table show about trust?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        edited = any("figure_edit" in p["content"] for m in messages["messages"] for p in m["parts"])
        return run, edited

    _, edited = await _on_a_lookup(db, go)
    assert edited is False


async def test_with_no_answer_yet_there_is_nothing_to_change_and_no_figure_is_invented(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Hiện lại")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    assert not any("figure_edit" in p["content"] for m in messages["messages"] for p in m["parts"])
