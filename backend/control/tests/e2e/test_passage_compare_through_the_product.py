"""Table against summary, through the API (M3, U23)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from tests.support.api import AUTH, api_client
from tests.support.predictor import StubPredictor
from toxagent.domain.evidence import EvidenceRecord, EvidenceStatus, SourceIdentifier, SourceType
from toxagent.domain.evidence_text import EvidenceFullText, EvidencePassage
from toxagent.domain.ids import RUN, new_id
from tests.e2e.test_scripted_runtime import _analyse, _new_session

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


async def test_the_abstract_and_a_table_row_are_put_side_by_side_with_their_numbers(db):
    async with api_client(db, StubPredictor()) as client:
        session_id = await _new_session(client)
        await _analyse(client, session_id)
        record = EvidenceRecord.create(
            session_id=session_id, provider="europepmc", provider_record_id="MED:1",
            source_type=SourceType.ARTICLE, title="A hERG paper", retrieved_at=NOW,
            identifier=SourceIdentifier(pmid="1"),
            abstract_or_excerpt="The most potent compound had an IC50 of 4.5 µM.")
        record = record.to_status(EvidenceStatus.NORMALIZED).to_status(EvidenceStatus.ACCEPTED)
        run_id = new_id(RUN)
        async with db.unit_of_work() as uow:
            run = (await uow.runs.list_for_session(session_id))[0] if hasattr(uow.runs, "list_for_session") else None
            await uow.evidence.add(record)
            await uow.evidence_text.add_if_absent(EvidenceFullText.retrieved(
                evidence_id=record.id, session_id=session_id, run_id=run.id if run else run_id,
                passages=(EvidencePassage(locator="table-wrap:1/row:3", section="Table 1", kind="table_row",
                                          text="Compound 3", cells=("Compound 3", "45", "µM")),),
                section_titles=("Table 1",), omitted={}, truncated=False, full_text_id="PMC1", now=NOW))
            await uow.commit()
        ok = await client.get(f"/v1/sessions/{session_id}/evidence/{record.id}/compare",
                              headers=AUTH, params={"a": "abstract", "b": "table-wrap:1/row:3"})
        missing = await client.get(f"/v1/sessions/{session_id}/evidence/{record.id}/compare",
                                   headers=AUTH, params={"a": "abstract", "b": "table-wrap:9/row:9"})
    body = ok.json()
    assert ok.status_code == 200
    assert body["a"]["text"].startswith("The most potent") and "45" in body["b"]["text"]
    assert body["numbers"]["agree"] is False
    assert [q["text"] for q in body["numbers"]["only_in_a"]] == ["4.5 µM"]
    assert "does not say which is right" in body["note"]
    assert missing.status_code == 404
