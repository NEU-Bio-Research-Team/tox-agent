"""What a deployment can read, and what a stored unit may be taken to be (PR A of the K1-K5 plan).

Three contracts of docs/plans/agent-layer/knowledge-integration-k1-k5.md, section "Hợp đồng dùng
chung phải sửa đầu tiên", stated on the packaged packs. ``KNOWN`` marks a defect that exists today
(``xfail(strict=True)``: the fixing pull request must take the mark off); the controls beside them
pass today and say what must not change.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.integration.test_evidence_relations_wiring import ACTOR, rig
from tests.support.research import FullTextStubProvider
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

NO_LOCAL_READ = pytest.mark.xfail(
    strict=True, reason="PR C: the tools that read a stored unit are registered only with a research provider")
ABSTRACT_AS_FULL_TEXT = pytest.mark.xfail(
    strict=True, reason="PR C: a stored abstract is saved as full_text_retrieved and counts as read")
UNAPPROVED_AS_EVIDENCE = pytest.mark.xfail(
    strict=True, reason="PR C: an unapproved pack's unit becomes accepted evidence with no preview-only mark")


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


@NO_LOCAL_READ
async def test_what_search_found_can_be_read_without_an_outside_provider(db):
    assert READ_TOOLS <= _names(db, None)


async def test_with_a_provider_that_can_read_text_every_read_tool_is_there(db):
    assert READ_TOOLS <= _names(db, FullTextStubProvider())


# --- a stored unit is not the document ----------------------------------------------------

async def _stored_abstract(db):
    session, run, _ = await rig(db)
    async with db.unit_of_work() as uow:
        ((_, record),) = await register_hits(
            uow, session_id=session.id, run_id=run.id, hits=[_hit("K2", ABSTRACT_ID)],
            purpose="principle", now=NOW)
        await uow.commit()
    async with db.unit_of_work() as uow:
        stored = await uow.evidence_text.get(record.id, session_id=session.id)
    return session, run, record, stored


def _abstract_locator() -> str:
    hit = _hit("K2", ABSTRACT_ID)
    return unit_locator("K2", hit.pack_version, hit.passage)


@ABSTRACT_AS_FULL_TEXT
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


@UNAPPROVED_AS_EVIDENCE
async def test_the_record_of_an_unapproved_unit_is_marked_preview_only_and_cannot_set_a_verdict(db):
    _, _, record, _ = await _stored_abstract(db)
    block = record.normalized_facts["knowledge"]
    assert block["scientific_use"] == "preview_only" and block["can_set_verdict"] is False


# --- synthetic data must not be served beside curated data ---------------------------------------

FIXTURE_SERVED = pytest.mark.xfail(
    strict=True, reason="PR G: the four synthetic K1 profiles are loaded with the real packs")


async def test_the_synthetic_pack_is_recognisable_by_its_origin():
    fixtures = [p for p in load_packaged() if p.manifest.origin == "fixture"]
    assert [p.manifest.pack_id for p in fixtures] == ["K1"]


@FIXTURE_SERVED
async def test_a_deployment_does_not_serve_a_pack_written_for_tests():
    served = KnowledgeBase.packaged().packs
    assert [p.manifest.pack_id for p in served if p.manifest.origin == "fixture"] == []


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
        limitations=[LimitationCandidate(code=c, text="") for c in ("evidence_scope_limited", "background_not_measurement")])
    outcome = await SubmitAnswer(db, PolicySettings()).execute(
        session_id=session.id, run_id=run.id, language="en", candidate=draft)
    async with db.unit_of_work() as uow:
        answer = await uow.answers.get(outcome.answer.id, session_id=session.id)
        bundle = await claim_review.review_bundle(uow, session_id=session.id, answer=answer)
    (claim,) = bundle["claims"]
    (source,) = claim["sources"]
    (passage,) = source["quoted_passages"]
    assert passage["locator"] == locator and passage["text"] == _hit("K2", ABSTRACT_ID).passage.text
