"""A knowledge unit reads back as itself (PR A of docs/plans/agent-layer/knowledge-integration-k1-k5.md).

A paper is a work with several citable units: an abstract in K2, a caption in K4, a measured
pair in K1R. The session's evidence record is the receipt for *one* unit, because it holds one
``knowledge`` block, one set of rights and one subject. These tests state that contract on the
packaged packs.

These were ``xfail(strict=True)`` reproductions from PR A to PR B, which made the dedupe key and the
locator belong to the unit (``knowledge/identity.py``). They are plain tests now and stay as the guard;
the controls (the same unit twice is one record, two sessions never share one) held on both sides.
"""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timezone

import pytest

from tests.integration.test_evidence_relations_wiring import rig
from toxagent.application.investigation.knowledge_service import register_hits
from toxagent.knowledge import Hit, load_packaged
from toxagent.knowledge.identity import unit_locator
from toxagent.persistence.sql.database import Database

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 31, tzinfo=timezone.utc)
ABSTRACT = ("K2", "K2:PMID26811972:abstract")
CAPTION = ("K4", "K4:PMID26811972:f2:caption")

def _hit(pack_id: str, passage_id: str) -> Hit:
    for pack in load_packaged():
        if pack.manifest.pack_id != pack_id:
            continue
        for passage in pack.passages:
            if passage.passage_id == passage_id:
                return Hit(passage, pack.source(passage.source_ref), pack.manifest.pack_id,
                           pack.manifest.version, pack.manifest.approval.approved, 1.0)
    raise AssertionError(f"{passage_id} is not in pack {pack_id}")


def _all_hits() -> list[Hit]:
    return [Hit(p, pack.source(p.source_ref), pack.manifest.pack_id, pack.manifest.version,
                pack.manifest.approval.approved, 1.0)
            for pack in load_packaged() for p in pack.passages]


async def _register(db, session, run, *hits: Hit):
    async with db.unit_of_work() as uow:
        out = await register_hits(
            uow, session_id=session.id, run_id=run.id, hits=list(hits), purpose="principle", now=NOW)
        await uow.commit()
    return [record for _, record in out]


# --- two units of one paper --------------------------------------------------------------

async def test_the_abstract_and_the_caption_of_one_paper_are_two_records(db):
    session, run, _ = await rig(db)
    abstract, caption = await _register(db, session, run, _hit(*ABSTRACT), _hit(*CAPTION))
    assert abstract.id != caption.id


async def test_the_order_in_which_two_units_are_asked_for_does_not_matter(db):
    session, run, _ = await rig(db)
    caption, abstract = await _register(db, session, run, _hit(*CAPTION), _hit(*ABSTRACT))
    assert abstract.id != caption.id


async def test_the_record_of_a_caption_is_the_caption_not_the_abstract(db):
    session, run, _ = await rig(db)
    _, caption = await _register(db, session, run, _hit(*ABSTRACT), _hit(*CAPTION))
    block = caption.normalized_facts["knowledge"]
    caption_hit = _hit(*CAPTION)
    assert (block["pack_id"], block["position"]) == ("K4", caption_hit.passage.locator)
    assert block["locator"] == unit_locator("K4", caption_hit.pack_version, caption_hit.passage)


async def test_the_stored_text_of_a_caption_is_found_under_the_caption_locator(db):
    session, run, _ = await rig(db)
    _, caption = await _register(db, session, run, _hit(*ABSTRACT), _hit(*CAPTION))
    async with db.unit_of_work() as uow:
        stored = await uow.evidence_text.get(caption.id, session_id=session.id)
    caption_hit = _hit(*CAPTION)
    assert [p.locator for p in stored.passages] == [unit_locator("K4", caption_hit.pack_version, caption_hit.passage)]
    assert [p.section for p in stored.passages] == [caption_hit.passage.locator]


async def test_the_same_unit_asked_for_twice_is_one_record(db):
    session, run, _ = await rig(db)
    first, again = await _register(db, session, run, _hit(*ABSTRACT), _hit(*ABSTRACT))
    assert first.id == again.id


async def test_a_unit_asked_for_again_after_another_is_still_the_first_record(db):
    session, run, _ = await rig(db)
    abstract, _, abstract_again = await _register(
        db, session, run, _hit(*ABSTRACT), _hit("K2", "K2:PMID26811972:abstract"), _hit(*ABSTRACT))
    assert abstract.id == abstract_again.id


async def test_two_sessions_never_share_a_record(db):
    first, run_a, _ = await rig(db)
    (a,) = await _register(db, first, run_a, _hit(*ABSTRACT))
    async with db.unit_of_work() as uow:  # a second session of the same owner
        from tests.integration.test_evidence_relations_wiring import ACTOR
        from toxagent.domain.session import Session
        other = Session.create(ACTOR.subject_id, now=NOW)
        await uow.sessions.add(other)
        await uow.commit()
    (b,) = await _register(db, other, run_a, _hit(*ABSTRACT))
    assert a.id != b.id and a.session_id != b.session_id


async def test_two_different_papers_are_two_records(db):
    session, run, _ = await rig(db)
    other = next(h for h in _all_hits() if h.pack_id == "K2" and h.passage.passage_id != ABSTRACT[1])
    a, b = await _register(db, session, run, _hit(*ABSTRACT), other)
    assert a.id != b.id


# --- the whole of every pack, in one session ------------------------------------------------

async def _sweep(db):
    """Register every packaged passage in one session, the way a long investigation could."""
    session, run, _ = await rig(db)
    hits = _all_hits()
    groups: dict[str, list[Hit]] = defaultdict(list)
    async with db.unit_of_work() as uow:
        for purpose in ("about_subject", "principle"):
            part = [h for h in hits if bool(h.passage.about_subject) == (purpose == "about_subject")]
            out = await register_hits(uow, session_id=session.id, run_id=run.id, hits=part,
                                      purpose=purpose, now=NOW)
            for hit, record in out:
                groups[record.id].append(hit)
        await uow.commit()
    return hits, groups


async def test_every_packaged_passage_gets_a_record_of_its_own(db):
    hits, groups = await _sweep(db)
    assert len(groups) == len(hits)


async def test_a_record_never_stands_for_a_different_passage_than_the_one_asked_for(db):
    _, groups = await _sweep(db)
    wrong = Counter(group[0].pack_id for group in groups.values()
                    if len({h.passage.passage_id for h in group}) > 1)
    assert wrong == Counter()


async def test_a_record_never_mixes_two_subjects(db):
    _, groups = await _sweep(db)
    mixed = [eid for eid, group in groups.items() if len({h.passage.about_subject for h in group}) > 1]
    assert mixed == []


async def test_every_packaged_passage_has_a_unique_id_so_one_record_per_unit_is_possible():
    ids = [h.passage.passage_id for h in _all_hits()]
    assert len(ids) == len(set(ids))


async def test_the_sweep_is_repeatable_in_one_session(db):
    """Registering the whole library twice adds nothing the second time."""
    session, run, _ = await rig(db)
    hits = _all_hits()
    first = {r.id for r in await _register(db, session, run, *hits)}
    second = {r.id for r in await _register(db, session, run, *hits)}
    assert first == second


async def test_two_concurrent_registrations_of_one_unit_make_one_record():
    """The unique key arbitrates a race: both callers end up holding the same record."""
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_schema()
    try:
        session, run, _ = await rig(db)
        hit = _hit(*ABSTRACT)
        a, b = await asyncio.gather(_register(db, session, run, hit), _register(db, session, run, hit))
        assert a[0].id == b[0].id
    finally:
        await db.dispose()
