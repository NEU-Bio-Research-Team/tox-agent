"""A question that only asks for a stored field is answered with no model (M0).

U01 / U02 / U43: "what is the hERG score?" is read from the snapshot, the
number is the stored one and not a restatement, the answer says where each
value stands, and nothing about it needs a model -- so it works when none is
installed, and it does not count against the day's agent runs.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


async def _answer(client, session_id: str) -> dict:
    messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    answer_id = next(part["content"]["answer_id"]
                     for message in reversed(messages["messages"])
                     for part in message["parts"] if part["type"] == "answer_ref")
    return (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}", headers=AUTH)).json()


def _slice(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2:end * 2].decode("utf-16-le")


async def test_a_plain_score_question_is_answered_from_the_snapshot_without_a_model(db):
    # No runtime is installed: a model turn here would fail the run.
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        run = await _post(client, session_id, "What is the hERG score?")
        assert run["status"] == "completed", run
        answer = await _answer(client, session_id)
        events = (await client.get(f"/v1/sessions/{session_id}/events:list",
                                   params={"limit": 500}, headers=AUTH)).json()["events"]
    score = next(c for c in answer["claims"] if c["field_path"].endswith("probability_blocker"))
    assert score["rendered_value"] == "0.731"
    (start, end), = score["marks"]
    assert _slice(answer["answer_markdown"], start, end) == "0.731"
    assert "hERG score: 0.731" in answer["answer_markdown"]
    # Nothing but the score: no label or threshold the question did not ask for.
    assert [c["field_path"] for c in answer["claims"]] == ["predictions.herg.probability_blocker"]
    assert not [e for e in events if e["type"] == "tool.started"]
    assert any(e["type"] == "answer.accepted" and e["payload"].get("source") == "stored_field_lookup"
               for e in events)


async def test_asking_to_draw_the_score_against_its_threshold_returns_both_values(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Vẽ cho tôi xem điểm hERG nằm đâu so với ngưỡng")
        answer = await _answer(client, session_id)
    paths = {c["field_path"] for c in answer["claims"]}
    assert paths == {"predictions.herg.probability_blocker", "predictions.herg.threshold"}


async def test_a_question_that_asks_for_more_than_a_field_still_goes_to_the_investigator(db):
    # Not a lookup: it asks for a judgement. With no runtime installed the run
    # fails or is refused, which is what shows it was not answered in code.
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        run = await _post(client, session_id, "Should we trust the hERG score?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    answered_in_code = any(part["type"] == "answer_ref" for message in messages["messages"]
                           for part in message["parts"] if message["role"] == "assistant")
    assert not answered_in_code, run


async def _visuals(client, session_id: str) -> dict:
    messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    answer_id = next(part["content"]["answer_id"] for message in reversed(messages["messages"])
                     for part in message["parts"] if part["type"] == "answer_ref")
    response = await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}/visuals", headers=AUTH)
    assert response.status_code == 200, response.text
    return response.json()


async def test_asking_to_draw_gives_a_score_bar_drawn_from_the_stored_numbers(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "Vẽ cho tôi xem điểm hERG nằm đâu so với ngưỡng")
        body = await _visuals(client, session_id)
    (bar,) = body["visuals"]
    assert bar["kind"] == "score_bar" and bar["figure_created_by"] == "server"
    assert bar["svg"].startswith("<svg") and "<script" not in bar["svg"]
    assert "0.731" in bar["alt_text"] and "0.500" in bar["alt_text"]
    rows = {row["ref"]["field_path"]: row["value"] for row in bar["data"]["rows"]}
    assert rows == {"predictions.herg.probability_blocker": "0.731",
                    "predictions.herg.threshold": "0.500",
                    "predictions.herg.label": "blocker"}
    assert bar["data"]["score"] == pytest.approx(0.73064) and bar["data"]["threshold"] == 0.5


async def test_a_question_that_did_not_ask_to_draw_gets_no_figure(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "What is the hERG score?")
        body = await _visuals(client, session_id)
    assert body["visuals"] == []


async def test_an_answer_that_rests_on_a_prediction_and_no_check_says_it_was_not_checked(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        await _post(client, session_id, "What is the hERG score?")
        body = await _visuals(client, session_id)
    assert body["summary"]["verdict"] == "not_checked"
    assert body["summary"]["sentence"] == (
        "This is the model's prediction. It has not been checked against outside sources.")


# --- a compound named in the question must be one the user already named -----------------------

async def _lookup_events(client, session_id: str) -> list[dict]:
    events = (await client.get(f"/v1/sessions/{session_id}/events:list",
                               params={"limit": 500}, headers=AUTH)).json()["events"]
    return [e for e in events
            if e["type"] == "answer.accepted" and e["payload"].get("source") == "stored_field_lookup"]


async def _analyse_named(client, session_id: str, name: str, smiles: str) -> None:
    from tests.support.api import wait_for_run

    submitted = await client.post(
        f"/v1/sessions/{session_id}/messages",
        json={"molecule": {"smiles": smiles}, "content": [{"type": "text", "text": f"Analyse {name}"}]},
        headers=AUTH)
    assert submitted.status_code == 202, submitted.text
    await wait_for_run(client, session_id, submitted.json()["run_id"])


async def test_a_name_the_user_already_used_is_answered_and_quoted_back(db):
    from tests.e2e.test_scripted_runtime import ASPIRIN

    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse_named(client, session_id, "X-17", ASPIRIN)
        run = await _post(client, session_id, "Điểm hERG của X-17?")
        assert run["status"] == "completed", run
        answer = await _answer(client, session_id)
        served = await _lookup_events(client, session_id)
    assert len(served) == 1
    assert "x-17" in answer["answer_markdown"]
    # The reply follows the session's language (English here), not the question's.
    assert "this is the analysis the session holds" in answer["answer_markdown"]


async def test_a_compound_the_user_never_named_is_not_answered_with_the_sessions_analysis(db):
    from tests.e2e.test_scripted_runtime import ASPIRIN

    # No runtime is installed, so what the lookup declines to answer cannot be answered at all:
    # what matters is that the stored score of X-17 was not given for "caffeine".
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse_named(client, session_id, "X-17", ASPIRIN)
        await _post(client, session_id, "What is the hERG score for caffeine?")
        served = await _lookup_events(client, session_id)
    assert served == []
