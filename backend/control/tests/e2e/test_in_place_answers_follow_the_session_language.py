"""A deterministic answer is written in the language the session was opened in.

Live, 2026-12-30: a Vietnamese session received "Provide a SMILES string to
analyse." because the clarification texts were English literals in the router.
The out-of-scope refusal and the "this deployment cannot" notice had the same
fault. The stored message part is what the UI renders, so it is checked there.
"""
from __future__ import annotations

import pytest

from tests.support.api import AUTH, api_client, wait_for_run
from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio

_VIETNAMESE_LETTERS = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def _is_vietnamese(text: str) -> bool:
    return any(ch in _VIETNAMESE_LETTERS for ch in text.lower())


async def _session(client, language: str) -> str:
    response = await client.post(
        "/v1/sessions", json={"preferred_language": language}, headers=AUTH,
    )
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


async def _say(client, session_id: str, text: str, **body) -> dict:
    response = await client.post(
        f"/v1/sessions/{session_id}/messages",
        json={"content": [{"type": "text", "text": text}], **body}, headers=AUTH,
    )
    assert response.status_code in (200, 201, 202), response.text
    return response.json()


async def _assistant_text_part(client, session_id: str) -> dict:
    messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
    assistant = [m for m in messages["messages"] if m["role"] == "assistant"][-1]
    return next(p["content"] for p in assistant["parts"] if p["type"] == "text")


async def test_a_vietnamese_session_is_asked_for_a_structure_in_vietnamese(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _session(client, "vi")
        body = await _say(client, session_id, "thế phân tích xyanua phát")
        assert body["selected_intent"] == "clarification_required"
        assert body["clarification"]["code"] == "molecule_missing"
        assert _is_vietnamese(body["clarification"]["question"]), body["clarification"]

        stored = await _assistant_text_part(client, session_id)
        assert stored["code"] == "molecule_missing"
        assert stored["question"] == body["clarification"]["question"]
        assert stored["options"] == ["submit_smiles"]


async def test_an_english_session_is_still_asked_in_english(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _session(client, "en")
        body = await _say(client, session_id, "then analyse cyanide")
        assert body["clarification"]["code"] == "molecule_missing"
        assert not _is_vietnamese(body["clarification"]["question"])


async def test_a_vietnamese_session_is_refused_out_of_scope_in_vietnamese(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _session(client, "vi")
        body = await _say(client, session_id, "prescribe a dose for my patient")
        assert body["selected_intent"] == "out_of_scope"
        stored = await _assistant_text_part(client, session_id)
        assert stored["code"] == "out_of_scope"
        assert _is_vietnamese(stored["message"]), stored["message"]


async def test_an_english_session_is_refused_out_of_scope_in_english(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _session(client, "en")
        await _say(client, session_id, "prescribe a dose for my patient")
        stored = await _assistant_text_part(client, session_id)
        assert stored["code"] == "out_of_scope"
        assert not _is_vietnamese(stored["message"])


async def _ask_what_this_deployment_cannot_answer(client, language: str) -> dict:
    """A predictor-only stack has no agent: a question is refused, deterministically."""
    session_id = await _session(client, language)
    first = await client.post(
        f"/v1/sessions/{session_id}/messages",
        json={"molecule": {"smiles": ASPIRIN}}, headers=AUTH,
    )
    assert first.status_code == 202, first.text
    await wait_for_run(client, session_id, first.json()["run_id"])
    asked = await client.post(
        f"/v1/sessions/{session_id}/messages",
        json={"intent_hint": "ask_report",
              "content": [{"type": "text", "text": "What does the hERG number mean?"}]},
        headers=AUTH,
    )
    assert asked.status_code == 202, asked.text
    await wait_for_run(client, session_id, asked.json()["run_id"])
    content = await _assistant_text_part(client, session_id)
    assert content["code"] == "capability_unavailable", content
    return content


async def test_a_vietnamese_session_is_told_what_the_deployment_cannot_do_in_vietnamese(db):
    async with api_client(db, StubPredictor()) as client:
        content = await _ask_what_this_deployment_cannot_answer(client, "vi")
        assert _is_vietnamese(content["message"]), content["message"]
        assert content["capability"] == "decision_support"


async def test_an_english_session_is_told_what_the_deployment_cannot_do_in_english(db):
    async with api_client(db, StubPredictor()) as client:
        content = await _ask_what_this_deployment_cannot_answer(client, "en")
        assert not _is_vietnamese(content["message"]), content["message"]
