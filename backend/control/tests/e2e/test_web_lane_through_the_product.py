"""A web query may not name the compound (M2 pilot, through the product)."""
from __future__ import annotations

import pytest

from tests.e2e.test_scientific_case_e2e import _post
from tests.e2e.test_scripted_runtime import _analyse, _install_scripted_runtime, _new_session
from tests.support.api import api_client
from tests.support.predictor import ASPIRIN, StubPredictor
from toxagent.domain.evidence import SourceIdentifier, SourceType
from toxagent.research.interfaces import SearchHit
from toxagent.research.providers.composite import LiteratureAndWebProvider

pytestmark = pytest.mark.anyio

PAGE = SearchHit(
    provider_record_id="web:abc", source_type=SourceType.REGULATORY, title="Tox21 assay guidance",
    canonical_url="https://www.epa.gov/chemical-research/tox21",
    identifier=SourceIdentifier(other="url:https://www.epa.gov/chemical-research/tox21"),
    abstract_or_excerpt="How Tox21 assays are run and what interference looks like.",
    normalized_facts={"search_provider": "tavily", "record_kind": "web_page", "page_read": False})


class Lane:
    def __init__(self, name, hits=()):
        self.name, self.hits, self.queries = name, list(hits), []

    allowed_hosts = ("www.epa.gov",)

    async def search(self, *, query, **kw):
        self.queries.append(query)
        return list(self.hits)


async def test_a_web_query_that_names_the_structure_is_refused_and_a_method_question_is_not(db):
    state: dict = {}
    web = Lane("tavily", [PAGE])
    provider = LiteratureAndWebProvider(Lane("europepmc"), web)

    async def script(turn) -> None:
        if turn.tool_context.profile == "claim_review":
            return
        state["named"] = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "source_types": ["regulatory"],
            "query": f"hERG liability of {ASPIRIN}"})
        state["method"] = await turn.call_tool("search_toxicology_evidence", {
            "analysis_id": state["analysis_id"], "source_types": ["regulatory"],
            "query": "Tox21 assay interference guidance"})

    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        session_id = await _new_session(client)
        state["analysis_id"] = await _analyse(client, session_id)
        await _post(client, session_id, "Find guidance on assay interference for this compound.")

    refused = state["named"]
    assert refused["status"] == "error" and "web_query_names_the_subject" in str(refused)
    assert "must not name this compound" in str(refused)
    # The refused query never reached the lane; the method question did.
    assert web.queries == ["Tox21 assay interference guidance"]
    found = state["method"]["model_view"]["results"]
    assert found and found[0]["evidence_id"].startswith("evd_")
    # The page host is on the lane's named domains, so the record is accepted as a candidate;
    # it is a page excerpt, never read as full text.
    assert found[0]["status"] == "accepted"
