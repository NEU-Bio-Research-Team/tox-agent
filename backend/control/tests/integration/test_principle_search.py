"""The search tool asks Europe PMC a second, ranked question for plain-text method/principle queries."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from toxagent.application.policy import Actor
from toxagent.application.prediction.create_analysis import CreateAnalysis
from toxagent.domain.events import EventType
from toxagent.domain.evidence import SourceIdentifier, SourceType
from toxagent.domain.message import Message, Role
from toxagent.domain.run import Intent, Lane, Run
from toxagent.domain.errors import EvidenceUnavailable
from toxagent.domain.session import Session
from toxagent.platform.config import PolicySettings, ResearchSettings
from toxagent.research.interfaces import SearchHit
from toxagent.tools.bootstrap import build_registry
from toxagent.tools.registry import ToolContext
from toxagent.tools.runner import ToolRunner

from tests.support.evidence_views import plain
from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _hit(pmid: str, title: str) -> SearchHit:
    return SearchHit(
        provider_record_id=f"MED:{pmid}", source_type=SourceType.ARTICLE, title=title,
        canonical_url=f"https://europepmc.org/article/MED/{pmid}", identifier=SourceIdentifier(pmid=pmid),
        abstract_or_excerpt="An abstract.", normalized_facts={"journal": "J", "pub_type": "Journal Article"})


NEWEST = [_hit("90000001", "Newest unrelated paper A"), _hit("90000002", "Newest unrelated paper B")]
RANKED = [_hit("22921073", "Firefly luciferase in chemical biology"), _hit("90000001", "Newest unrelated paper A")]


class EuropePmcLike:
    """Answers a ranked query with the ranked papers and any other with the newest ones, as Europe PMC does."""

    name = "europepmc"

    def __init__(self, *, ranked=RANKED, fail_ranked=False):
        self.ranked, self.fail_ranked, self.calls = list(ranked), fail_ranked, []

    async def search(self, *, query, source_types, date_from, limit):
        self.calls.append({"query": query, "limit": limit})
        if "sort_cited:y" in query:
            if self.fail_ranked:
                raise EvidenceUnavailable("down")
            return self.ranked[:limit]
        return NEWEST[:limit]


async def _run(db, provider, query, **extra):
    actor = Actor(subject_id="user-1")
    session = Session.create("user-1", now=NOW)
    message = Message.create(session.id, Role.USER, 1, now=NOW)
    run = Run.create(session.id, message.id, Lane.AGENTIC, Intent.EVIDENCE_RESEARCH, now=NOW)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.messages.add(message)
        await uow.runs.add(run)
        uow.emit(session_id=session.id, type=EventType.SESSION_CREATED, entity_type="session", entity_id=session.id)
        await uow.commit()
    predictor = StubPredictor().client()
    analysis = CreateAnalysis(db, predictor, PolicySettings())
    made = await analysis.execute(actor=actor, session_id=session.id, run_id=run.id, smiles=ASPIRIN, owns_run=False)
    registry = build_registry(db, predictor, analysis, PolicySettings(), research_provider=provider,
                              research_settings=ResearchSettings(allowed_hosts=("www.ebi.ac.uk", "europepmc.org")))
    runner = ToolRunner(registry, db, max_calls_per_run=20)
    context = ToolContext(session_id=session.id, run_id=run.id, actor=actor, profile="evidence_research",
                          deadline_at=datetime.now(timezone.utc) + timedelta(seconds=60))
    return await runner.call(context, "search_toxicology_evidence",
                             {"analysis_id": made.snapshot.id, "query": query, "limit": 5, **extra})


def _titles(result):
    return [plain(r)["title"] for r in result["model_view"]["results"]]


async def test_what_the_ranked_query_found_comes_first_then_the_models_own_results_without_repeats(db):
    provider = EuropePmcLike()
    result = await _run(db, provider, "firefly luciferase inhibitors that cause false positives in reporter assays")
    assert result["status"] == "completed"
    assert _titles(result) == ["Firefly luciferase in chemical biology", "Newest unrelated paper A",
                               "Newest unrelated paper B"]
    queries = [c["query"] for c in provider.calls]
    assert queries[0] == "firefly luciferase inhibitors that cause false positives in reporter assays"
    assert queries[1].startswith("TITLE_ABS:(") and queries[1].endswith("sort_cited:y")
    assert result["model_view"]["also_searched_ranked"] == queries[1]


async def test_a_failed_ranked_query_costs_the_model_nothing_of_its_own_search(db):
    provider = EuropePmcLike(fail_ranked=True)
    result = await _run(db, provider, "firefly luciferase inhibitors that cause false positives in reporter assays")
    assert result["status"] == "completed"
    assert _titles(result) == ["Newest unrelated paper A", "Newest unrelated paper B"]
    assert "also_searched_ranked" not in result["model_view"]


async def test_a_ranked_query_that_finds_nothing_leaves_the_models_results_as_they_were(db):
    result = await _run(db, EuropePmcLike(ranked=[]), "firefly luciferase inhibitors that cause false positives in reporter assays")
    assert _titles(result) == ["Newest unrelated paper A", "Newest unrelated paper B"]
    assert "also_searched_ranked" not in result["model_view"]


async def test_a_query_the_agent_wrote_in_the_providers_syntax_is_asked_once_as_written(db):
    provider = EuropePmcLike()
    result = await _run(db, provider, 'TITLE_ABS:("firefly luciferase") sort_date:y')
    assert [c["query"] for c in provider.calls] == ['TITLE_ABS:("firefly luciferase") sort_date:y']
    assert _titles(result) == ["Newest unrelated paper A", "Newest unrelated paper B"]


async def test_another_provider_is_never_given_a_query_in_europe_pmcs_syntax(db):
    provider = EuropePmcLike()
    provider.name = "corpus"             # a frozen benchmark corpus answers exactly what it was recorded to
    await _run(db, provider, "firefly luciferase inhibitors that cause false positives in reporter assays")
    assert len(provider.calls) == 1


class WebAwareLane(EuropePmcLike):
    """What the composite provider looks like to the tool: it answers to the literature index's name,
    and sends a question for web source types to its web lane."""

    def routes_to_web(self, source_types):
        return bool(source_types) and set(source_types) <= {"other", "regulatory", "vendor_documentation"}


async def test_a_request_that_goes_to_the_web_lane_asks_nothing_but_what_the_model_wrote(db, monkeypatch):
    """The compound plan holds the names the server has for the compound; the ranked plan is Europe PMC
    syntax. Neither may follow a request onto the web, where only the model's own words are checked."""
    monkeypatch.setattr("toxagent.application.investigation.evidence_search._server_held_names", lambda observations: ["terfenadine"])
    provider = WebAwareLane()
    await _run(db, provider, "Tox21 assay interference guidance for reporter assays",
               endpoint="herg", source_types=["regulatory"])
    assert [c["query"] for c in provider.calls] == ["Tox21 assay interference guidance for reporter assays"]


async def test_the_same_request_to_the_literature_index_still_gets_both_plans(db, monkeypatch):
    monkeypatch.setattr("toxagent.application.investigation.evidence_search._server_held_names", lambda observations: ["terfenadine"])
    provider = WebAwareLane()
    await _run(db, provider, "Tox21 assay interference guidance for reporter assays", endpoint="herg")
    queries = [c["query"] for c in provider.calls]
    assert len(queries) == 3
    assert any("sort_cited:y" in q for q in queries) and any('TITLE_ABS:"terfenadine"' in q for q in queries)
