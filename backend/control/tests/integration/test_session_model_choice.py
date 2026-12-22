"""The model a session runs on is picked in the chat, per session (ADR 0015).

The workspace names the models; a session picks one. The choice is saved with
the session, copied into each run's snapshot at admission, and is what the
gateway hands the runtime. Nothing here carries a credential or an endpoint.
"""
from __future__ import annotations

import pytest
from toxagent.platform.config import RuntimeSettings

from tests.support.api import AUTH, api_client, settings, wait_for_run
from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio

WORKSPACE = RuntimeSettings(
    kind="scripted", provider_id="openrouter", model_id="vendor/default",
    llm_allowed_models=("vendor/other", "vendor/default"),
)


async def _new_session(client) -> str:
    response = await client.post("/v1/sessions", json={}, headers=AUTH)
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


async def _choose(client, session_id: str, model: str | None):
    return await client.patch(
        f"/v1/sessions/{session_id}/settings", json={"ai_model_id": model}, headers=AUTH
    )


async def test_the_chosen_model_is_saved_and_pinned_into_the_run(db):
    async with api_client(db, StubPredictor(), config=settings(runtime=WORKSPACE)) as client:
        session_id = await _new_session(client)
        saved = await _choose(client, session_id, "vendor/other")
        assert saved.status_code == 200, saved.text
        read = (await client.get(f"/v1/sessions/{session_id}/settings", headers=AUTH)).json()
        assert read["ai_model_id"] == "vendor/other"

        submitted = await client.post(
            f"/v1/sessions/{session_id}/messages",
            json={"molecule": {"smiles": ASPIRIN}, "analysis_options": {"endpoints": ["herg"]}},
            headers=AUTH,
        )
        run_id = submitted.json()["run_id"]
        await wait_for_run(client, session_id, run_id)

        # A later pick changes the session, not a run already admitted.
        await _choose(client, session_id, None)
        run = (await client.get(f"/v1/sessions/{session_id}/runs/{run_id}", headers=AUTH)).json()
        assert run["configuration_snapshot"]["ai_model_id"] == "vendor/other", run


async def test_a_model_the_workspace_does_not_offer_is_refused(db):
    async with api_client(db, StubPredictor(), config=settings(runtime=WORKSPACE)) as client:
        session_id = await _new_session(client)
        response = await _choose(client, session_id, "vendor/unlisted")
        assert response.status_code == 400, response.text


async def test_a_model_id_is_an_identifier_not_free_text(db):
    async with api_client(db, StubPredictor(), config=settings(runtime=WORKSPACE)) as client:
        session_id = await _new_session(client)
        response = await _choose(client, session_id, "gpt x; rm -rf /")
        assert response.status_code in {400, 422}, response.text


@pytest.mark.parametrize("field", ["provider_id", "base_url", "api_key", "ai_profile_id"])
async def test_a_request_cannot_name_a_provider_an_endpoint_or_a_key(db, field):
    async with api_client(db, StubPredictor(), config=settings(runtime=WORKSPACE)) as client:
        session_id = await _new_session(client)
        response = await client.patch(
            f"/v1/sessions/{session_id}/settings",
            json={field: "http://elsewhere.invalid"}, headers=AUTH,
        )
        assert response.status_code in {400, 422}, response.text


async def test_without_a_runtime_there_is_nothing_to_choose(db):
    async with api_client(db, StubPredictor()) as client:
        listed = (await client.get("/v1/models", headers=AUTH)).json()
        assert listed == {
            "available": False, "provider_id": None, "default_model_id": None, "models": [],
        }
        assert (await client.get("/v1/models")).status_code == 401


def test_a_choice_the_workspace_withdrew_falls_back_to_the_default():
    assert WORKSPACE.allowed_models() == ("vendor/default", "vendor/other")
    assert WORKSPACE.resolve_model_id("vendor/other") == "vendor/other"
    assert WORKSPACE.resolve_model_id("vendor/withdrawn") == "vendor/default"
    assert WORKSPACE.resolve_model_id(None) == "vendor/default"
