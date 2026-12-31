"""What a deployment can read, and what a stored unit may be taken to be (PR A of the K1-K5 plan).

Three contracts of docs/plans/agent-layer/knowledge-integration-k1-k5.md, section "Hợp đồng dùng
chung phải sửa đầu tiên", stated on the packaged packs. The ones about reading a stored unit, its
depth and its approval were ``xfail(strict=True)`` reproductions in PR A and are plain guards since
PR C; the synthetic-pack one stays an expected failure until PR G.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.integration.test_evidence_relations_wiring import ACTOR, rig
from tests.support.research import FullTextStubProvider, StubResearchProvider
from toxagent.application.investigation.evidence_text import text_not_read
from toxagent.application.investigation.knowledge_service import KnowledgeBase, register_hits
from toxagent.knowledge import Hit, load_packaged
from toxagent.knowledge.identity import unit_locator
from toxagent.tools.bootstrap import build_registry
from toxagent.tools.registry import ToolContext

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 31, tzinfo=timezone.utc)
LITERATURE = "decision_support_literature"
READ_TOOLS = {"get_evidence_record", "read_evidence_text"}
ABSTRACT_ID = "K2:PMID26811972:abstract"

def _hit(pack_id: str, passage_id: str) -> Hit:
    for pack in load_packaged():
        if pack.manifest.pack_id == pack_id:
            for passage in pack.passages:
                if passage.passage_id == passage_id:
                    return Hit(passage, pack.source(passage.source_ref), pack.manifest.pack_id,
                               pack.manifest.version, pack.manifest.approval.approved, 1.0)
    raise AssertionError(passage_id)


def _names(db, provider) -> set[str]:
    registry = build_registry(db, None, None, research_provider=provider,
                              knowledge_base=KnowledgeBase.packaged())
    return {tool.name for tool in registry.visible_for(LITERATURE)}


# --- the local library must be readable without an outside provider ---------------------------

async def test_searching_the_local_library_needs_no_provider(db):
    assert "search_knowledge" in _names(db, None)


async def test_what_search_found_can_be_read_without_an_outside_provider(db):
    assert READ_TOOLS <= _names(db, None)


async def test_with_a_provider_that_can_read_text_every_read_tool_is_there(db):
    assert READ_TOOLS <= _names(db, FullTextStubProvider())


async def test_a_provider_that_cannot_serve_text_still_gets_no_text_tool(db):
    names = _names(db, StubResearchProvider())
    assert "get_evidence_record" in names and "read_evidence_text" not in names


# --- a stored unit is not the document ----------------------------------------------------

async def _stored_abstract_with_observation(db):
    session, run, observation = await rig(db)
    async with db.unit_of_work() as uow:
        ((_, record),) = await register_hits(
            uow, session_id=session.id, run_id=run.id, hits=[_hit("K2", ABSTRACT_ID)],
            purpose="principle", now=NOW)
        await uow.commit()
    async with db.unit_of_work() as uow:
        stored = await uow.evidence_text.get(record.id, session_id=session.id)
    return session, run, observation, record, stored


async def _stored_abstract(db):
    session, run, _, record, stored = await _stored_abstract_with_observation(db)
    return session, run, record, stored


def _abstract_locator() -> str:
    hit = _hit("K2", ABSTRACT_ID)
    return unit_locator("K2", hit.pack_version, hit.passage)


async def test_a_stored_abstract_is_still_a_paper_whose_text_has_not_been_read(db):
    _, _, record, stored = await _stored_abstract(db)
    assert text_not_read(record, stored) is True


async def test_a_stored_abstract_holds_exactly_the_one_unit_it_was_stored_as(db):
    _, _, _, stored = await _stored_abstract(db)
    assert [p.locator for p in stored.passages] == [_abstract_locator()] and stored.truncated is False
    assert [p.section for p in stored.passages] == ["abstract"]


async def test_the_unit_can_be_read_back_through_the_tool_with_a_provider_that_reads(db):
    session, run, record, _ = await _stored_abstract(db)
    registry = build_registry(db, None, None, research_provider=FullTextStubProvider(),
                              knowledge_base=KnowledgeBase.packaged())
    ctx = ToolContext(session.id, run.id, ACTOR, "decision_support", NOW + timedelta(minutes=5))
    tool = registry.get("read_evidence_text")
    view = (await tool.handler(ctx, tool.input_model(evidence_id=record.id, locators=[_abstract_locator()]))).model_view
    assert view["total_matching"] == 1 and view["passages"][0]["locator"] == _abstract_locator()


# --- an unapproved pack is a preview, never evidence that can move a verdict ---------------------

async def test_every_packaged_pack_is_still_unapproved_so_this_matters():
    assert {p.manifest.approval.status for p in load_packaged()} == {"proposed"}


async def test_the_record_of_an_unapproved_unit_says_its_pack_was_not_approved(db):
    _, _, record, _ = await _stored_abstract(db)
    assert record.normalized_facts["knowledge"]["pack_approved"] is False


async def test_the_record_of_an_unapproved_unit_is_marked_preview_only_and_cannot_set_a_verdict(db):
    _, _, record, _ = await _stored_abstract(db)
    block = record.normalized_facts["knowledge"]
    assert block["scientific_use"] == "preview_only" and block["can_set_verdict"] is False
    assert (block["unit_kind"], block["source_access"]) == ("abstract", "abstract_only")


# --- synthetic data must not be served beside curated data ---------------------------------------

async def test_the_synthetic_pack_is_recognisable_by_its_origin():
    fixtures = [p for p in load_packaged() if p.manifest.origin == "fixture"]
    assert [p.manifest.pack_id for p in fixtures] == ["K1"]


async def test_a_deployment_does_not_serve_a_pack_written_for_tests():
    served = KnowledgeBase.packaged().packs
    assert [p.manifest.pack_id for p in served if p.manifest.origin == "fixture"] == []


async def test_nor_a_source_written_for_tests_inside_a_real_pack():
    for pack in KnowledgeBase.packaged().packs:
        assert all(s.origin != "fixture" for s in pack.sources), pack.manifest.pack_id
        refs = {s.source_ref for s in pack.sources}
        assert {p.source_ref for p in pack.passages} <= refs and {a.source_ref for a in pack.assets} <= refs


async def test_test_mode_serves_everything_and_official_mode_serves_only_what_is_approved():
    every = {p.manifest.pack_id for p in KnowledgeBase.packaged(mode="test").packs}
    assert every == {p.manifest.pack_id for p in load_packaged()}
    assert KnowledgeBase.packaged(mode="official").packs == ()      # nothing is approved yet


async def test_the_mode_comes_from_the_environment_when_it_is_not_given(monkeypatch):
    monkeypatch.setenv("TOXAGENT_KNOWLEDGE_MODE", "test")
    assert "K1" in {p.manifest.pack_id for p in KnowledgeBase.packaged().packs}
    monkeypatch.setenv("TOXAGENT_KNOWLEDGE_MODE", "nonsense")
    with pytest.raises(ValueError, match="not one of"):
        KnowledgeBase.packaged()


# --- a claim can cite a unit by its locator, and the reviewer is shown that unit ---------------

async def test_a_claim_citing_a_stored_unit_by_its_locator_reaches_the_reviewer_with_its_text(db):
    from toxagent.application.conversation.submit_answer import SubmitAnswer
    from toxagent.application.investigation import claim_review
    from toxagent.domain.ids import TOOL_CALL, new_id
    from toxagent.platform.config import PolicySettings
    from toxagent.validation.answer.candidate_wire import LimitationCandidate
    from toxagent.validation.answer.draft_wire import ClaimCandidateV2Spans, GroundedAnswerDraftV2Spans

    session, run, record, stored = await _stored_abstract(db)
    call_id = new_id(TOOL_CALL)
    async with db.unit_of_work() as uow:
        assert await uow.tool_calls.try_reserve(
            call_id=call_id, session_id=session.id, run_id=run.id, tool_name="read_evidence_text",
            arguments_sha256="0" * 64, now=NOW, max_calls=None, max_identical=3)
        await uow.tool_calls.finish(call_id, status="completed", error_code=None,
                                    observation_ids=[record.id], duration_ms=1, now=NOW)
        await uow.commit()
    locator = stored.passages[0].locator
    draft = GroundedAnswerDraftV2Spans(
        answer_markdown="A Tox21 signal alone does not separate activity from assay interference.",
        claims=[ClaimCandidateV2Spans(
            local_ref="principle", kind="scientific",
            text="A Tox21 signal alone does not separate activity from assay interference.",
            citation_ids=[record.id], evidence_spans=[{"evidence_id": record.id, "locator": locator}])],
        limitations=[LimitationCandidate(code=c, text="") for c in (
            "evidence_scope_limited", "background_not_measurement", "evidence_full_text_not_read",
            "knowledge_pack_not_approved")])
    outcome = await SubmitAnswer(db, PolicySettings()).execute(
        session_id=session.id, run_id=run.id, language="en", candidate=draft)
    async with db.unit_of_work() as uow:
        answer = await uow.answers.get(outcome.answer.id, session_id=session.id)
        bundle = await claim_review.review_bundle(uow, session_id=session.id, answer=answer)
    (claim,) = bundle["claims"]
    (source,) = claim["sources"]
    (passage,) = source["quoted_passages"]
    assert passage["locator"] == locator and passage["text"] == _hit("K2", ABSTRACT_ID).passage.text


# --- the gates ---------------------------------------------------------------------------------

async def _submit(db, session, run, record, *, claims, limitations,
                  markdown="A Tox21 signal alone does not separate activity from assay interference."):
    from toxagent.application.conversation.submit_answer import SubmitAnswer
    from toxagent.domain.ids import TOOL_CALL, new_id
    from toxagent.platform.config import PolicySettings
    from toxagent.validation.answer.candidate_wire import LimitationCandidate
    from toxagent.validation.answer.draft_wire import GroundedAnswerDraftV2Spans

    call_id = new_id(TOOL_CALL)
    async with db.unit_of_work() as uow:
        assert await uow.tool_calls.try_reserve(
            call_id=call_id, session_id=session.id, run_id=run.id, tool_name="read_evidence_text",
            arguments_sha256="0" * 64, now=NOW, max_calls=None, max_identical=3)
        await uow.tool_calls.finish(call_id, status="completed", error_code=None,
                                    observation_ids=[record.id], duration_ms=1, now=NOW)
        await uow.commit()
    draft = GroundedAnswerDraftV2Spans(
        answer_markdown=markdown,
        claims=claims,
        limitations=[LimitationCandidate(code=c, text="") for c in limitations])
    return await SubmitAnswer(db, PolicySettings()).execute(
        session_id=session.id, run_id=run.id, language="en", candidate=draft)


def _principle_claim(record):
    from toxagent.validation.answer.draft_wire import ClaimCandidateV2Spans

    return ClaimCandidateV2Spans(
        local_ref="principle", kind="scientific",
        text="A Tox21 signal alone does not separate activity from assay interference.",
        citation_ids=[record.id])


async def test_an_answer_citing_an_unapproved_unit_must_say_it_is_a_preview(db):
    from toxagent.domain.errors import AnswerValidationFailed

    session, run, record, _ = await _stored_abstract(db)
    owed = ("evidence_scope_limited", "background_not_measurement", "evidence_full_text_not_read")
    with pytest.raises(AnswerValidationFailed) as refused:
        await _submit(db, session, run, record, claims=[_principle_claim(record)], limitations=owed)
    violations = refused.value.violations
    assert [v.code for v in violations] == ["missing_required_limitation"]
    assert violations[0].expected == ["knowledge_pack_not_approved"]


async def test_an_answer_citing_the_abstract_of_a_paper_must_say_only_the_abstract_was_read(db):
    from toxagent.domain.errors import AnswerValidationFailed

    session, run, record, _ = await _stored_abstract(db)
    owed = ("evidence_scope_limited", "background_not_measurement", "knowledge_pack_not_approved")
    with pytest.raises(AnswerValidationFailed) as refused:
        await _submit(db, session, run, record, claims=[_principle_claim(record)], limitations=owed)
    assert refused.value.violations[0].expected == ["evidence_full_text_not_read"]


async def test_a_value_of_the_analysis_cannot_rest_on_a_knowledge_passage(db):
    from toxagent.domain.errors import AnswerValidationFailed
    from toxagent.validation.answer.draft_wire import ClaimCandidateV2Spans

    session, run, observation, record, _ = await _stored_abstract_with_observation(db)
    claim = ClaimCandidateV2Spans(
        local_ref="herg_p", kind="numeric", text="Predicted probability.",
        observation_id=observation.id, field_path="predictions.herg.probability_blocker",
        transform="round:3", citation_ids=[record.id])
    with pytest.raises(AnswerValidationFailed) as refused:
        await _submit(db, session, run, record, claims=[claim],
                      markdown="Predicted hERG blocker probability is {{herg_p}}.",
                      limitations=("uncalibrated_probability", "evidence_scope_limited",
                                   "background_not_measurement", "evidence_full_text_not_read",
                                   "knowledge_pack_not_approved"))
    assert "knowledge_use_not_allowed" in {v.code for v in refused.value.violations}


# --- review follow-ups ---------------------------------------------------------------------------

async def test_a_unit_registered_as_a_preview_is_not_the_unit_registered_after_its_pack_is_approved(db):
    from dataclasses import replace as _replace

    session, run, _ = await rig(db)
    preview = _hit("K2", ABSTRACT_ID)
    approved = _replace(preview, approved=True)
    async with db.unit_of_work() as uow:
        out = await register_hits(uow, session_id=session.id, run_id=run.id, hits=[preview, approved],
                                  purpose="principle", now=NOW)
        await uow.commit()
    (_, first), (_, second) = out
    assert first.id != second.id
    assert first.normalized_facts["knowledge"]["pack_approved"] is False
    assert second.normalized_facts["knowledge"]["pack_approved"] is True
    assert first.normalized_facts["knowledge"]["scientific_use"] == "preview_only"
    assert second.normalized_facts["knowledge"]["scientific_use"] == "approved_background"
    assert first.normalized_facts["knowledge"]["locator"] != second.normalized_facts["knowledge"]["locator"]


async def test_a_unit_stored_before_its_depth_was_recorded_still_counts_as_an_unread_paper(db):
    from dataclasses import replace as _replace

    session, run, record, stored = await _stored_abstract(db)
    legacy_provenance = {k: v for k, v in stored.provenance.items() if k != "source_access"}
    legacy = _replace(stored, provenance=legacy_provenance)
    assert text_not_read(record, legacy) is True
    other = _replace(record, provider="europepmc")
    assert text_not_read(other, legacy) is False        # only a knowledge unit gets the benefit of that rule


async def test_serving_outside_pilot_mode_is_logged(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        KnowledgeBase.packaged(mode="test")
    assert any("fixtures written for tests are being served" in r.message for r in caplog.records)
