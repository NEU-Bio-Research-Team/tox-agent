"""The short, stalled and deep paths through admission, tools, review and the public API.

All providers are local fixtures. No output of a live user's draft is replayed.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
from toxagent.domain.errors import EvidenceUnavailable
from toxagent.domain.evidence import SourceIdentifier

from tests.e2e.test_scientific_case_e2e import _answer, _post
from tests.e2e.test_scripted_runtime import _install_scripted_runtime, _new_session
from tests.e2e.test_session_api import new_session
from tests.e2e.test_strict_release import _text
from tests.support.api import AUTH, api_client
from tests.support.evidence_views import plain
from tests.support.predictor import StubPredictor
from tests.support.research import (
    ACCEPTED_HIT,
    POTENCY_JATS,
    FullTextStubProvider,
    StubResearchProvider,
)

pytestmark = pytest.mark.anyio

QUESTION = "Nghiên cứu xem có chất nào dễ bị nhầm thành xyanua không"
META = replace(ACCEPTED_HIT, abstract_or_excerpt=None, title="Meeting abstracts",
               normalized_facts={"text_access": "full_text_available"})
OTHER = replace(ACCEPTED_HIT, provider_record_id="MED:77777777",
                identifier=SourceIdentifier(pmid="77777777"),
                canonical_url="https://europepmc.org/article/MED/77777777",
                title="A second screen", abstract_or_excerpt="The second screen also studied hERG.")
UNSUPPORTED = "This unsupported sentence must never be released."


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("TOXAGENT_RELEASE_POLICY", "strict-reviewed-v2")
    monkeypatch.delenv("TOXAGENT_RUN_BUDGET_PRESET", raising=False)


async def _views(client, sid, run):
    assert run["status"] == "completed", run
    root = f"/v1/sessions/{sid}"
    url = f"{root}/runs/{run['run_id']}"
    result = (await client.get(f"{url}/result", headers=AUTH)).json()
    state = (await client.get(f"{url}/decision-state", headers=AUTH)).json()
    messages = (await client.get(f"{root}/messages", headers=AUTH)).json()["messages"]
    return result, state, messages


async def _review(turn, verdict="supported"):
    bundle = json.loads(turn.system_prompt.split("```json\n")[1].split("\n```")[0])
    return await turn.call_tool("submit_claim_review", {"reviews": [
        {"claim_id": c["claim_id"], "verdict": verdict, "reason": "fixture verdict"}
        for c in bundle["claims"]
    ]})


async def _search(turn, query="channel screening"):
    return await turn.call_tool("search_toxicology_evidence", {"query": query})


@pytest.mark.parametrize("choice,expected,level", [
    ("2", "kết quả xét nghiệm", "standard"),
    ("xét nghiệm", "kết quả xét nghiệm", "standard"),
    ("cả ba", "cả ba:", "deep"),
])
async def test_incident_clarifies_for_free_then_resumes_only_the_selected_scope(
    db, monkeypatch, choice, expected, level,
):
    from toxagent.application.conversation import submit_message

    reservations = []
    real = submit_message.reserve_agent_run

    async def reserve(*args, **kwargs):
        reservations.append(1)
        await real(*args, **kwargs)

    monkeypatch.setattr(submit_message, "reserve_agent_run", reserve)
    turns = []

    async def script(turn):
        turns.append(turn.user_message)
        await _search(turn)
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": UNSUPPORTED, "claims": [],
            "stop": {"reason": "sources_do_not_resolve"},
        })

    provider = StubResearchProvider(hits=[])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await new_session(client)
        initial = await _post(client, sid, QUESTION)
        assert initial["status"] == "completed" and initial["intent"] == "clarification_required"
        assert initial["lane"] == "deterministic" and initial["runtime"] is None
        assert initial["tool_calls"] == [] and initial["usage"]["events"] == []
        assert not turns and not provider.calls and not reservations
        run = await _post(client, sid, choice)
        result, state, messages = await _views(client, sid, run)
        assert "xét nghiệm" in messages[1]["parts"][0]["content"]["question"]
        assert _text(messages[2]) == choice
        assert len(turns) == len(reservations) == 1 and QUESTION in turns[0] and expected in turns[0]
        assert state["goal"] == turns[0]
        assert len(state["goal_contract"]["must_answer"]) == (4 if level == "deep" else 1)
        config = run["configuration_snapshot"]
        assert "research_scope_selected" in config["intent_decision"]["reason_codes"]
        assert config["effective_budget"]["research_effort"] == level
        assert result["disposition"] == "partial_facts"
        assert UNSUPPORTED not in _text(messages[-1])
        assert "Lượt tìm tài liệu hoàn tất: 1" in _text(messages[-1])
        # Not a sticky choice: the answer to a subsequent, unrelated turn
        # must not cause this question to be run again.
        again = await _post(client, sid, "2")
        assert again["intent"] == "clarification_required" and len(turns) == 1


async def test_focused_reads_abstract_alias_and_stops_after_one_grounded_record(db):
    phases, seen = [], {}

    async def script(turn):
        phases.append(turn.tool_context.phase)
        if turn.tool_context.profile == "claim_review":
            return await _review(turn)
        seen["profile"] = turn.tool_context.profile
        seen["prompt"] = turn.system_prompt
        seen["write"] = await turn.call_tool("update_scientific_case", {})
        first = (await _search(turn))["model_view"]["results"][0]
        seen["has_text"] = first["has_excerpt"]
        read = await turn.call_tool("get_evidence_record", {
            "evidence_id": first["evidence_id"], "fields": ["title", "abstract"],
        })
        seen["excerpt"] = plain(read["model_view"])["abstract_or_excerpt"]
        await turn.call_tool("submit_grounded_answer", _answer(
            first["evidence_id"], "The retrieved study screened for hERG blockade."))

    async with api_client(db, StubPredictor(), research_provider=StubResearchProvider()) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "What does hERG screening measure?")
        result, state, _ = await _views(client, sid, run)
    assert seen["profile"] == "decision_support_literature"
    assert seen["write"]["error"]["code"] == "tool_denied"
    assert seen["has_text"] and seen["excerpt"] == ACCEPTED_HIT.abstract_or_excerpt
    assert "plan_next_action" not in seen["prompt"] and "get_analysis_slice" not in seen["prompt"]
    assert phases == ["investigator", "review_initial"]
    assert result["disposition"] == "publish" and result["review_status"] == "passed"
    assert state["goal_contract"]["must_answer"][0]["needs"] == ["evidence"]
    for budget in (state["goal_contract"]["budget"], state["budget_snapshot"],
                   run["configuration_snapshot"]["effective_budget"]):
        assert budget["max_searches"] == 2 and budget["research_effort"] == "focused"
    assert result["detail"]["research"]["with_content"] == 1


async def test_a_title_can_be_rescued_by_a_matching_passage_not_by_rewording_it(db):
    seen, phases = {}, []

    async def script(turn):
        phases.append(turn.tool_context.phase)
        if turn.tool_context.profile == "claim_review":
            seen["review_prompt"] = turn.system_prompt
            return await _review(turn)
        hit = (await _search(turn))["model_view"]["results"][0]
        seen["hit"] = hit
        eid = hit["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid, "fields": ["abstract"]})
        seen["bad"] = await turn.call_tool("submit_grounded_answer", _answer(eid, UNSUPPORTED))
        page = await turn.call_tool("read_evidence_text", {"evidence_id": eid, "contains": "screened"})
        passage = page["model_view"]["passages"][0]
        draft = _answer(eid, "The study screened a series for hERG blockade.")
        draft["claims"][0]["evidence_spans"] = [{"evidence_id": eid, "locator": passage["locator"]}]
        draft["limitations"] = [{"code": "evidence_scope_limited", "text": ""}]
        seen["fixed"] = await turn.call_tool("submit_grounded_answer", draft)

    provider = FullTextStubProvider(hits=[META], documents={META.provider_record_id: POTENCY_JATS})
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on screening methods.")
        result, _, messages = await _views(client, sid, run)
    assert not seen["hit"]["has_excerpt"] and seen["hit"]["text_access"] == "full_text_available"
    assert seen["bad"]["error"]["details"]["violations"][0]["code"] == "evidence_content_missing"
    assert seen["fixed"]["status"] == "completed" and "quoted_passages" in seen["review_prompt"]
    assert phases == ["investigator", "review_initial"]
    assert result["detail"]["research"]["with_passages"] == 1
    assert result["disposition"] == "publish" and UNSUPPORTED not in _text(messages[-1])


async def test_reopening_a_title_does_not_earn_a_repair_or_a_public_claim(db):
    phases = []

    async def script(turn):
        phases.append(turn.tool_context.phase)
        hit = (await _search(turn))["model_view"]["results"][0]
        eid = hit["evidence_id"]
        for fields in (["title", "abstract"], None):
            await turn.call_tool("get_evidence_record", {"evidence_id": eid, "fields": fields})
            await turn.call_tool("submit_grounded_answer", _answer(eid, UNSUPPORTED))

    provider = FullTextStubProvider(hits=[META])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await new_session(client)
        run = await _post(client, sid, "Nghiên cứu tổng quan về các loại phép thử")
        result, _, messages = await _views(client, sid, run)
        served = (await client.get(f"/v1/sessions/{sid}/answers/{result['public_answer_id']}",
                                   headers=AUTH)).json()
    assert phases == ["investigator"]
    assert result["disposition"] == "partial_facts" and served["is_fallback"]
    assert result["detail"]["research"]["opened"] == 1
    assert result["detail"]["research"]["with_content"] == 0
    assert served["answer_markdown"] == _text(messages[-1])
    assert "Tiêu đề không đủ" in served["answer_markdown"]
    assert UNSUPPORTED not in served["answer_markdown"]
    assert "chạy phân tích" not in served["answer_markdown"]


async def test_deep_synthesis_requires_corroboration_not_a_second_read_of_the_same_source(db):
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return await _review(turn)
        records = (await _search(turn))["model_view"]["results"]
        first, second = [row["evidence_id"] for row in records]
        for fields in (None, ["abstract"]):
            await turn.call_tool("get_evidence_record", {"evidence_id": first, "fields": fields})
        seen["premature"] = await turn.call_tool("submit_grounded_answer", _answer(
            first, "The first paper studied hERG."))
        await turn.call_tool("get_evidence_record", {"evidence_id": second})
        supported = _answer(first, "The retrieved papers studied hERG.")
        supported["claims"][0]["citation_ids"].append(second)
        await turn.call_tool("submit_grounded_answer", supported)

    provider = StubResearchProvider(hits=[ACCEPTED_HIT, OTHER])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Compare the primary studies on hERG screening.")
        result, state, _ = await _views(client, sid, run)
    gap = seen["premature"]["error"]["details"]["violations"][0]
    assert gap["code"] == "research_corroboration_missing"
    assert state["budget_snapshot"]["max_searches"] == 6
    assert state["usage"]["record_reads"] == 3
    assert result["disposition"] == "publish"
    assert result["detail"]["research"]["with_content"] == 2
    assert len(provider.calls) == 1  # depth does not require redundant searches


@pytest.mark.parametrize("outage", [False, True])
async def test_no_progress_stops_searching_and_outages_are_not_empty_searches(db, outage):
    class Lane(StubResearchProvider):
        async def search(self, **kwargs):
            if outage:
                raise EvidenceUnavailable("provider unavailable")
            return await super().search(**kwargs)

    seen = []

    async def script(turn):
        for query in ("model validation", "external validation", "limitations of validation"):
            seen.append(await _search(turn, query))
            if outage:
                break
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": UNSUPPORTED, "claims": [], "stop": {"reason": "sources_do_not_resolve"},
        })

    provider = Lane(hits=[])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find research on model validation.")
        result, state, messages = await _views(client, sid, run)
    assert result["disposition"] == "partial_facts" and UNSUPPORTED not in _text(messages[-1])
    if outage:
        assert result["execution_outcome"] == "provider_failed"
        assert state["stop_reason"] == "provider_failure"
        assert "could not be accessed" in _text(messages[-1])
    else:
        assert len(provider.calls) == 2
        assert seen[-1]["error"]["details"]["reason"] == "no_search_progress"
        assert state["stop_reason"] == "insufficient_evidence"
        assert result["execution_outcome"] == "completed"
        assert "could not be accessed" not in _text(messages[-1])


@pytest.mark.parametrize("limited", [True, False])
async def test_a_single_supported_finding_survives_but_never_passes_as_a_synthesis(db, limited):
    phases = []

    async def script(turn):
        phases.append(turn.tool_context.phase)
        if turn.tool_context.profile == "claim_review":
            return await _review(turn)
        eid = (await _search(turn))["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid})
        draft = _answer(eid, "The study screened for hERG blockade.")
        if not limited:
            first = await turn.call_tool("submit_grounded_answer", draft)
            assert first["error"]["details"]["violations"][0]["code"] == "research_corroboration_missing"
        draft["stop"] = {"reason": "sources_do_not_resolve" if limited else "sufficient"}
        await turn.call_tool("submit_grounded_answer", draft)

    async with api_client(db, StubPredictor(), research_provider=StubResearchProvider()) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Compare findings from multiple sources on hERG screening.")
        result, state, messages = await _views(client, sid, run)
    assert phases == ["investigator", "review_initial"]
    assert result["disposition"] == "publish" and result["detail"]["research"]["corroboration_limited"]
    assert "one distinct document" in _text(messages[-1])
    assert "screened for hERG" in _text(messages[-1])
    assert state["stop_reason"] == "insufficient_evidence"
    assert result["knowledge_outcome"] == "evidence_insufficient"


async def test_unseen_passages_in_a_cached_document_cannot_be_quoted(db):
    seen = {}

    async def script(turn):
        eid = (await _search(turn))["model_view"]["results"][0]["evidence_id"]
        page = await turn.call_tool("read_evidence_text", {"evidence_id": eid, "contains": "screened"})
        assert len(page["model_view"]["passages"]) == 1
        draft = _answer(eid, UNSUPPORTED)
        draft["claims"][0]["evidence_spans"] = [{"evidence_id": eid, "locator": "table-wrap:1/row:2"}]
        seen["refusal"] = await turn.call_tool("submit_grounded_answer", draft)
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": UNSUPPORTED, "claims": [], "stop": {"reason": "sources_do_not_resolve"},
        })

    provider = FullTextStubProvider(hits=[META], documents={META.provider_record_id: POTENCY_JATS})
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on channel screening methods.")
        result, state, messages = await _views(client, sid, run)
    assert seen["refusal"]["error"]["details"]["violations"][0]["code"] == "evidence_span_not_shown"
    assert result["disposition"] == "partial_facts" and state["stop_reason"] == "insufficient_evidence"
    assert UNSUPPORTED not in _text(messages[-1])


async def test_no_correction_for_a_bare_title_without_a_text_provider(db):
    seen = []

    async def script(turn):
        assert "read_evidence_text" not in turn.system_prompt
        eid = (await _search(turn))["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid})
        seen.append(await turn.call_tool("submit_grounded_answer", _answer(eid, UNSUPPORTED)))

    provider = StubResearchProvider(hits=[META])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on channel screening methods.")
        result, _, messages = await _views(client, sid, run)
    assert seen[0]["model_view"]["is_fallback"] and result["review_status"] == "not_applicable"
    assert UNSUPPORTED not in _text(messages[-1])


async def test_reaching_the_request_limit_produces_coverage_not_a_blank_or_a_draft(db):
    from tests.e2e.test_refused_model_run import ProviderRefused

    async def script(turn):
        eid = (await _search(turn))["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid})
        turn.say(UNSUPPORTED)
        raise ProviderRefused({"kind": "budget_exhausted", "message": "request limit"})

    async with api_client(db, StubPredictor(), research_provider=StubResearchProvider()) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "What does hERG screening measure?")
        result, state, messages = await _views(client, sid, run)
    assert state["stop_reason"] == "budget_exhausted" and result["execution_outcome"] == "budget_exhausted"
    assert result["disposition"] == "partial_facts" and result["detail"]["research"]["with_content"] == 1
    assert "reached its limit" in _text(messages[-1]) and UNSUPPORTED not in _text(messages[-1])


async def test_web_snippet_is_not_an_abstract_even_if_the_model_requests_only_that_field(db):
    snippet = replace(ACCEPTED_HIT, normalized_facts={"record_kind": "web_page", "page_read": False})
    seen = {}

    async def script(turn):
        hit = (await _search(turn))["model_view"]["results"][0]
        seen["hit"] = hit
        eid = hit["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid, "fields": ["abstract"]})
        await turn.call_tool("submit_grounded_answer", _answer(eid, UNSUPPORTED))

    provider = StubResearchProvider(hits=[snippet])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on channel screening methods.")
        result, _, messages = await _views(client, sid, run)
    assert not seen["hit"]["has_excerpt"] and result["detail"]["research"]["with_content"] == 0
    assert result["disposition"] == "partial_facts" and UNSUPPORTED not in _text(messages[-1])


async def test_two_database_ids_of_the_same_paper_are_one_document(db):
    # Different dedupe keys (DOI vs PMID) but a shared PMID.
    alias = replace(OTHER, identifier=SourceIdentifier(pmid=ACCEPTED_HIT.identifier.pmid))
    seen = {}

    async def script(turn):
        if turn.tool_context.profile == "claim_review":
            return await _review(turn)
        records = (await _search(turn))["model_view"]["results"]
        ids = [r["evidence_id"] for r in records]
        for eid in ids:
            await turn.call_tool("get_evidence_record", {"evidence_id": eid})
        draft = _answer(ids[0], "The study screened for hERG blockade.")
        draft["claims"][0]["citation_ids"] = ids
        seen["attempt"] = await turn.call_tool("submit_grounded_answer", draft)
        draft["stop"] = {"reason": "sources_do_not_resolve"}
        await turn.call_tool("submit_grounded_answer", draft)

    provider = StubResearchProvider(hits=[ACCEPTED_HIT, alias])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Compare the primary studies of channel screening.")
        result, _, _ = await _views(client, sid, run)
    assert seen["attempt"]["error"]["details"]["violations"][0]["code"] == "research_corroboration_missing"
    assert result["detail"]["research"]["with_content"] == 2
    assert result["detail"]["research"]["corroboration_limited"]


async def test_partly_supported_after_scoped_repair_is_blocked_without_a_prose_leak(db):
    phases = []

    async def script(turn):
        phase = turn.tool_context.phase
        phases.append(phase)
        if phase.startswith("review_"):
            return await _review(turn, "partially_supported")
        if phase == "semantic_repair":
            assert turn.tool_context.profile == "decision_support_literature_repair"
            assert "get_analysis_slice" not in turn.system_prompt
            refused = await _search(turn)
            assert refused["error"]["code"] == "tool_denied"
            return await turn.call_tool("submit_answer_repair", {
                "edits": [{"local_ref": "lit", "action": "revise", "text": "Still unsupported."}],
                "answer_markdown": "{{lit}}",
            })
        eid = (await _search(turn))["model_view"]["results"][0]["evidence_id"]
        await turn.call_tool("get_evidence_record", {"evidence_id": eid})
        await turn.call_tool("submit_grounded_answer", _answer(eid, UNSUPPORTED))

    provider = StubResearchProvider()
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on channel screening methods.")
        result, _, messages = await _views(client, sid, run)
    assert phases == ["investigator", "review_initial", "semantic_repair", "review_final"]
    assert len(provider.calls) == 1 and result["review_status"] == "blocked"
    assert result["public_answer_id"] is None and not result["detail"]["confirmed_facts"]
    text = _text(messages[-1])
    assert "with readable content: 1" in text and UNSUPPORTED not in text and "Still unsupported" not in text


async def test_topic_retry_replaces_the_ranked_query_rather_than_adding_a_request(db):
    class Index(StubResearchProvider):
        name = "europepmc"

    async def script(turn):
        await _search(turn, "QSAR model validation different methods limitations")
        await turn.call_tool("submit_grounded_answer", {
            "answer_markdown": UNSUPPORTED, "claims": [], "stop": {"reason": "sources_do_not_resolve"},
        })

    provider = Index(hits=[META])
    async with api_client(db, StubPredictor(), research_provider=provider) as client:
        await _install_scripted_runtime(client, script)
        sid = await _new_session(client)
        run = await _post(client, sid, "Find literature on QSAR validation.")
        result, _, _ = await _views(client, sid, run)
    assert result["detail"]["research"]["searches"] == 1
    assert len(provider.calls) == 2 and provider.calls[1]["query"].startswith("TITLE_ABS:(QSAR AND (")
