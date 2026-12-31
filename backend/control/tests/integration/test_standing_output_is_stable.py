"""What ``assess_prediction_standing`` returns, recorded (model-council review 2026-12-30).

The lookup and verification workflow is moving out of ``tools/definitions/standing.py``
into an application service. This runs the tool through the real registry and runner with
the same stub ChEMBL, openFDA and compound providers the end-to-end tests use, and records
the whole result -- canonical, model and UI views, observation ids, provenance -- for
several situations. Ids and timings are normalised; the rest is compared exactly with a
file written by the code as it was before the move. ``UPDATE_GOLDEN=1`` regenerates it.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from toxagent.application.policy import Actor
from toxagent.application.prediction.create_analysis import CreateAnalysis
from toxagent.domain.events import EventType
from toxagent.domain.message import Message, Role
from toxagent.domain.run import Intent, Lane, Run
from toxagent.domain.session import Session
from toxagent.platform.config import PolicySettings
from toxagent.tools.bootstrap import build_registry
from toxagent.tools.registry import ToolContext
from toxagent.tools.runner import ToolRunner

from tests.e2e.test_standing_through_the_product import (
    LADDER,
    SMILES,
    StubChembl,
    StubCompound,
    StubFda,
    _activity,
    _label,
)
from tests.integration.test_search_evidence_output_is_stable import normalise
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

GOLDEN = Path(__file__).resolve().parent.parent / "fixtures" / "standing_outputs.json"
ACTOR = Actor(subject_id="user-1")
NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)


async def _rig(db, chembl, fda):
    session = Session.create(ACTOR.subject_id, now=NOW)
    message = Message.create(session.id, Role.USER, 1, now=NOW)
    run = Run.create(session.id, message.id, Lane.AGENTIC, Intent.DECISION_SUPPORT, now=NOW)
    async with db.unit_of_work() as uow:
        await uow.sessions.add(session)
        await uow.messages.add(message)
        await uow.runs.add(run)
        uow.emit(session_id=session.id, type=EventType.SESSION_CREATED,
                 entity_type="session", entity_id=session.id)
        await uow.commit()
    predictor = StubPredictor().client()
    analysis = CreateAnalysis(db, predictor, PolicySettings())
    snapshot = (await analysis.execute(
        actor=ACTOR, session_id=session.id, run_id=run.id, smiles=SMILES, owns_run=False,
    )).snapshot
    registry = build_registry(
        db, predictor, analysis, PolicySettings(),
        independent_evidence=(chembl, fda, StubCompound(), LADDER),
    )
    runner = ToolRunner(registry, db, max_calls_per_run=20)
    context = ToolContext(
        session_id=session.id, run_id=run.id, actor=ACTOR, profile="decision_support",
        deadline_at=datetime.now(timezone.utc) + timedelta(seconds=120),
    )
    return runner, context, snapshot


async def _call(runner, context, snapshot, arguments=None) -> dict:
    return normalise(await runner.call(
        context, "assess_prediction_standing", {"analysis_id": snapshot.id, **(arguments or {})}))


async def _record(db) -> dict:
    out: dict[str, object] = {}

    runner, context, snapshot = await _rig(
        db,
        StubChembl(mine=[_activity(1, value="45000", document="CHEMBL_D1"),
                         _activity(2, value="3000", document="CHEMBL_D2")],
                   neighbours=[_activity(3, value="800", same=False, parent="CHEMBL9",
                                         similarity=0.82)]),
        StubFda(labels=[_label()]),
    )
    first = await runner.call(
        context, "assess_prediction_standing", {"analysis_id": snapshot.id})
    out["a_measurement_of_this_molecule_and_a_label"] = normalise(first)
    out["the_same_call_again_reuses_the_lookups"] = await _call(runner, context, snapshot)
    out["refresh_asks_the_sources_again"] = await _call(
        runner, context, snapshot, {"refresh": True})
    # By content, not by position: evidence ids are random, so the first of a sorted list
    # is a different record on every run.
    async with db.unit_of_work() as uow:
        stored = await uow.evidence.list_for_session(context.session_id)
    evidence_ids = [next(r.id for r in stored if r.provider_record_id == "chembl-activity-1")]
    out["a_transcribed_value_that_is_in_the_record"] = await _call(runner, context, snapshot, {
        "transcribed": [{"evidence_id": evidence_ids[0], "value": "45000", "unit": "nM",
                         "readout": "IC50", "subject": "this_molecule"}],
        "theory_evidence_ids": evidence_ids,
    })
    out["a_transcribed_value_that_is_not_in_the_record"] = await _call(runner, context, snapshot, {
        "transcribed": [{"evidence_id": evidence_ids[0], "value": "12", "unit": "nM",
                         "readout": "IC50", "subject": "this_molecule"}],
        "theory_evidence_ids": ["evd_" + "0" * 32],
    })

    runner, context, snapshot = await _rig(db, StubChembl(down=True), StubFda())
    out["chembl_could_not_be_asked"] = await _call(runner, context, snapshot)

    runner, context, snapshot = await _rig(db, StubChembl(), StubFda(labels=[_label()]))
    out["nothing_measured_and_a_label"] = await _call(runner, context, snapshot)

    runner, context, snapshot = await _rig(db, StubChembl(), StubFda())
    out["an_analysis_that_is_not_in_the_session"] = normalise(await runner.call(
        context, "assess_prediction_standing", {"analysis_id": "ana_" + "0" * 32}))
    return out


async def test_the_standing_output_has_not_changed(db):
    recorded = await _record(db)

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(recorded, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        pytest.skip(f"wrote {GOLDEN.name}")

    assert json.loads(json.dumps(recorded, sort_keys=True)) == json.loads(GOLDEN.read_text())
