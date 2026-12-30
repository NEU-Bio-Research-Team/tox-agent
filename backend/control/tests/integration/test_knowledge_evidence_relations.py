"""A reviewed principle is background, never direct evidence about the subject (M2 exit).

"Bài tổng quan dùng được cho nguyên lý nhưng không được tính như phép đo Y-04."
The model declares how a source bears on a proposition; for a passage from a
knowledge pack the server already knows what it is, and refuses the declaration
that treats a principle as a measurement of the compound.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from tests.integration.test_evidence_relations_wiring import _draft, rig
from toxagent.application.conversation.submit_answer import SubmitAnswer
from toxagent.application.investigation.knowledge_service import register_hits
from toxagent.domain.errors import AnswerValidationFailed
from toxagent.knowledge import Purpose, load_packaged, retrieve
from toxagent.platform.config import PolicySettings
from toxagent.validation.answer.draft_wire import EvidenceRelationInputV2

pytestmark = pytest.mark.anyio

PROPOSITION = "can the artefact literature explain an NR-AR signal for this compound"


async def _register_principle(db, session, run):
    found = retrieve(load_packaged(), Purpose.PRINCIPLE, "androgen receptor assay artefacts", limit=1)
    async with db.unit_of_work() as uow:
        (_, record), = await register_hits(
            uow, session_id=session.id, run_id=run.id, hits=found.hits, purpose="principle",
            now=datetime.now(timezone.utc))
        await uow.commit()
    return record


def _relation(evidence_id: str, directness: str) -> EvidenceRelationInputV2:
    return EvidenceRelationInputV2(
        proposition=PROPOSITION, source_class="external_experimental", source_id=evidence_id,
        relation="supports", directness=directness, reason_codes=["endpoint_match"], endpoint="tox21")


async def test_a_principle_declared_as_direct_evidence_about_the_subject_is_refused(db):
    session, run, observation = await rig(db)
    record = await _register_principle(db, session, run)
    draft = _draft(observation, evidence_relations=[_relation(record.id, "direct")])
    with pytest.raises(AnswerValidationFailed) as refused:
        await SubmitAnswer(db, PolicySettings(max_answer_candidates_per_run=2)).execute(
            session_id=session.id, run_id=run.id, candidate=draft, language="en")
    codes = [v.code for v in refused.value.violations]
    assert "evidence_relation_principle_as_direct" in codes
    message = next(v.message for v in refused.value.violations
                   if v.code == "evidence_relation_principle_as_direct")
    assert "not a measurement of this subject" in message and "'indirect'" in message


async def test_the_same_passage_declared_as_contextual_background_is_accepted(db):
    session, run, observation = await rig(db)
    record = await _register_principle(db, session, run)
    draft = _draft(observation, evidence_relations=[_relation(record.id, "indirect")])
    outcome = await SubmitAnswer(db, PolicySettings()).execute(
        session_id=session.id, run_id=run.id, candidate=draft, language="en")
    assert outcome.is_fallback is False
    async with db.unit_of_work() as uow:
        persisted = await uow.evidence_relations.list_for_run(run.id)
    assert len(persisted) == 1 and persisted[0].directness.value == "indirect"
