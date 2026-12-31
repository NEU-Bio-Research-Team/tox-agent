"""What ``get_attribution`` returns, recorded (model-council review 2026-12-30).

The attribution handler is moving out of ``tools/definitions/analysis.py`` into an
application service. This records the whole result for fresh, cached and refused calls,
with ids and timings normalised, and compares it with a file written by the code as it
was before the move. Regenerate with ``UPDATE_GOLDEN=1`` to change it on purpose.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from toxagent.application.prediction.create_analysis import CreateAnalysis
from toxagent.platform.config import PolicySettings

from tests.integration.test_search_evidence_output_is_stable import normalise
from tests.integration.test_tool_runner import ACTOR, scenario
from tests.support.predictor import ASPIRIN, StubPredictor

pytestmark = pytest.mark.anyio

GOLDEN = Path(__file__).resolve().parent.parent / "fixtures" / "attribution_outputs.json"


async def _record(db) -> dict:
    stub = StubPredictor()
    runner, context, _, _ = await scenario(db, stub, profile="decision_support")
    analysis = CreateAnalysis(db, stub.client(), PolicySettings())
    snapshot = (await analysis.execute(
        actor=ACTOR, session_id=context.session_id, run_id=context.run_id, smiles=ASPIRIN,
        owns_run=False,
    )).snapshot

    async def call(**arguments) -> dict:
        return normalise(await runner.call(
            context, "get_attribution", {"analysis_id": snapshot.id, **arguments}))

    return {
        "herg_fresh": await call(endpoint="herg"),
        "herg_cached": await call(endpoint="herg"),
        "tox21_with_a_task": await call(endpoint="tox21", task="SR-p53"),
        "tox21_without_a_task": await call(endpoint="tox21"),
        "a_task_on_an_endpoint_that_has_none": await call(endpoint="herg", task="SR-p53"),
        "an_endpoint_the_analysis_does_not_have": await call(endpoint="clintox"),
        "an_unknown_analysis": normalise(await runner.call(
            context, "get_attribution", {"analysis_id": "ana_" + "0" * 32, "endpoint": "herg"})),
        "explanation_slice": normalise(await runner.call(
            context, "get_explanation_slice", {"analysis_id": snapshot.id, "endpoint": "herg"})),
    }


async def test_the_attribution_output_has_not_changed(db):
    recorded = await _record(db)

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(recorded, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        pytest.skip(f"wrote {GOLDEN.name}")

    assert json.loads(json.dumps(recorded, sort_keys=True)) == json.loads(GOLDEN.read_text())
