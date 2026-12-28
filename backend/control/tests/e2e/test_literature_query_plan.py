"""The search tool runs a second, server-built query beside the model's own, for Europe PMC only."""
from __future__ import annotations

import pytest
from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime
from tests.e2e.test_standing_through_the_product import LADDER, SMILES, StubChembl, StubCompound, StubFda
from tests.support.api import AUTH, api_client, settings
from tests.support.predictor import StubPredictor
from tests.support.research import ACCEPTED_HIT, StubResearchProvider

pytestmark = pytest.mark.anyio


class RecordingEuropePmc(StubResearchProvider):
    """Answers the model's query with nothing and the server's plan with a paper."""

    name = "europepmc"

    async def search(self, *, query, source_types, date_from, limit):
        self.calls.append({"query": query, "limit": limit})
        return list(self.hits)[:limit] if query.startswith("(TITLE_ABS:") else []


async def _search(provider, query="sotalol hERG potassium channel blockade IC50 patch clamp"):
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})   # resolves the structure to names first
        seen["search"] = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": seen["analysis_id"], "query": query, "endpoint": "herg", "limit": 5})

    async with api_client(db_holder["db"], StubPredictor(), research_provider=provider,
                          independent_evidence_providers=(StubChembl(), StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={}, headers=AUTH)
        session_id = created.json()["session_id"]
        seen["analysis_id"] = await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
    return seen["search"]


db_holder: dict = {}


@pytest.fixture(autouse=True)
def _db(db):
    db_holder["db"] = db


async def test_the_model_s_own_query_is_kept_and_the_servers_plan_is_added():
    provider = RecordingEuropePmc(hits=[ACCEPTED_HIT])
    found = await _search(provider)
    assert found["status"] == "completed", found
    queries = [call["query"] for call in provider.calls]
    assert queries[0] == "sotalol hERG potassium channel blockade IC50 patch clamp"
    plan = queries[1]
    # the names the compound resolver gave the server, not the model's
    assert plan.startswith('(TITLE_ABS:"sotalol" OR TITLE_ABS:"Betapace")') and "hERG OR KCNH2" in plan
    view = found["model_view"]
    assert view["also_searched"] == plan
    assert found["provenance"]["query_plan"] == plan


async def test_a_paper_only_the_plan_finds_is_read_and_assessed_like_any_other():
    found = await _search(RecordingEuropePmc(hits=[ACCEPTED_HIT]))
    view = found["model_view"]
    assert view["returned"] + view["rejected"] == 1   # it was read; whether it is citable is the policy's call


async def test_another_provider_gets_no_plan():
    provider = StubResearchProvider(hits=[ACCEPTED_HIT])     # name "stub": a frozen corpus or a replay
    found = await _search(provider)
    assert len(provider.calls) == 1 and "also_searched" not in found["model_view"]


async def test_the_plan_never_uses_a_name_the_model_supplied():
    provider = RecordingEuropePmc(hits=[ACCEPTED_HIT])
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return
        await turn.call_tool("assess_prediction_standing", {})
        await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": seen["analysis_id"], "query": "hERG", "endpoint": "herg", "limit": 3,
            "compound_names": ["Imaginarium"]})

    async with api_client(db_holder["db"], StubPredictor(), research_provider=provider,
                          independent_evidence_providers=(StubChembl(), StubFda()),
                          compound_provider=StubCompound(),
                          config=settings(independent_evidence=LADDER)) as client:
        await _install_scripted_runtime(client, script)
        created = await client.post("/v1/sessions", json={}, headers=AUTH)
        session_id = created.json()["session_id"]
        seen["analysis_id"] = await _analyse(client, session_id, SMILES)
        await _post(client, session_id, "Should we trust the hERG prediction for sotalol?")
    assert all("Imaginarium" not in call["query"] for call in provider.calls)
