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


@ABSTRACT_AS_FULL_TEXT
async def test_a_stored_abstract_is_still_a_paper_whose_text_has_not_been_read(db):
    _, _, record, stored = await _stored_abstract(db)
    assert text_not_read(record, stored) is True


async def test_a_stored_abstract_holds_exactly_the_one_unit_it_was_stored_as(db):
    _, _, _, stored = await _stored_abstract(db)
    assert [p.locator for p in stored.passages] == ["abstract"] and stored.truncated is False


async def test_the_unit_can_be_read_back_through_the_tool_with_a_provider_that_reads(db):
    session, run, record, _ = await _stored_abstract(db)
    registry = build_registry(db, None, None, research_provider=FullTextStubProvider(),
                              knowledge_base=KnowledgeBase.packaged())
    ctx = ToolContext(session.id, run.id, ACTOR, "decision_support", NOW + timedelta(minutes=5))
    tool = registry.get("read_evidence_text")
    view = (await tool.handler(ctx, tool.input_model(evidence_id=record.id, locators=["abstract"]))).model_view
    assert view["total_matching"] == 1 and view["passages"][0]["locator"] == "abstract"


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
