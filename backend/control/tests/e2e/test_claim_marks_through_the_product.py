"""Which claim a number belongs to, through the product (M0 / audit P0).

Two different fields render to the same text ("model_default" is both the hERG
threshold's source and a Tox21 assay's). The answer the API serves must say, for
each, where its value stands -- so the page links each to its own record.
"""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio


def _utf16_slice(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2:end * 2].decode("utf-16-le")


async def test_two_claims_that_render_alike_are_each_placed_where_the_prose_says(db):
    state: dict = {}

    async def script(turn) -> None:
        herg = await turn.call_tool("get_analysis_slice", {
            "analysis_id": state["analysis_id"], "section": "herg"})
        tox = await turn.call_tool("get_analysis_slice", {
            "analysis_id": state["analysis_id"], "section": "tox21", "task": "SR-MMP"})
        state["herg"], state["tox"] = herg, tox
        herg_obs, tox_obs = herg["observation_ids"][0], tox["observation_ids"][0]
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": ("The hERG threshold comes from {{herg_src}}; the SR-MMP threshold "
                                "comes from {{tox_src}}."),
            "claims": [
                {"local_ref": "herg_src", "kind": "classification",
                 "text": "Where the hERG threshold comes from.",
                 "observation_id": herg_obs, "field_path": "predictions.herg.threshold_source"},
                {"local_ref": "tox_src", "kind": "classification",
                 "text": "Where the SR-MMP threshold comes from.",
                 "observation_id": tox_obs,
                 "field_path": "predictions.tox21.assays.SR-MMP.threshold_source"},
            ],
            "limitations": [{"code": "screening_not_safety_assessment", "text": ""}],
        })

    async with api_client(db, StubPredictor()) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Where do the thresholds come from?")
        messages = (await client.get(f"/v1/sessions/{session_id}/messages", headers=AUTH)).json()
        answer_id = next(part["content"]["answer_id"]
                         for message in reversed(messages["messages"])
                         for part in message["parts"] if part["type"] == "answer_ref")
        answer = (await client.get(f"/v1/sessions/{session_id}/answers/{answer_id}",
                                   headers=AUTH)).json()

    by_path = {claim["field_path"]: claim for claim in answer["claims"]}
    herg = by_path["predictions.herg.threshold_source"]
    tox = by_path["predictions.tox21.assays.SR-MMP.threshold_source"]
    assert herg["rendered_value"] == tox["rendered_value"] == "model_default"
    text = answer["answer_markdown"]
    (herg_span,), (tox_span,) = herg["marks"], tox["marks"]
    assert _utf16_slice(text, *herg_span) == _utf16_slice(text, *tox_span) == "model_default"
    # Each claim points at its own place: hERG's comes first in the sentence.
    assert herg_span[0] < tox_span[0]
    assert text.index("hERG threshold comes from model_default") >= 0
