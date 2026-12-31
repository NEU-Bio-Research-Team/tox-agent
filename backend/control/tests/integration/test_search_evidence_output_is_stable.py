"""What ``search_toxicology_evidence`` returns, recorded (model-council review 2026-12-30).

The search handler is moving out of ``tools/definitions/evidence.py`` into an
application service, and the move must change nothing a caller can see. This records the
whole result of the tool -- canonical, model and UI views, provenance, status -- for
the cases the integration rig can build, and compares it with a file that was written by
the code as it was before the move. Ids and timings are normalised; everything else is
compared exactly.

To change what the tool returns on purpose, regenerate with ``UPDATE_GOLDEN=1`` and read
the diff of the JSON file as the change you are making.

Cases that need a bound run, a literature profile or a web provider (the screening subject,
``searches_left`` and ``next_step``, the web-query refusal) are held by the end-to-end
tests named in the review notes, not here.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest
from toxagent.domain.errors import ToxAgentError

from tests.integration.test_evidence_tools import scenario
from tests.support.research import ACCEPTED_HIT, OFF_ALLOWLIST_HIT, TITLELESS_HIT

pytestmark = pytest.mark.anyio

GOLDEN = Path(__file__).resolve().parent.parent / "fixtures" / "search_evidence_outputs.json"

_ID = re.compile(r"^[a-z]+_[0-9a-f]{32}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T")
_VOLATILE_KEYS = {"duration_ms"}


def normalise(value):
    if isinstance(value, dict):
        return {k: normalise(v) for k, v in value.items() if k not in _VOLATILE_KEYS}
    if isinstance(value, (list, tuple)):
        return [normalise(v) for v in value]
    if isinstance(value, str):
        if _ID.match(value):
            return f"<{value.split('_')[0]}>"
        if _TIMESTAMP.match(value):
            return "<time>"
    return value


async def _call(runner, context, arguments) -> dict:
    try:
        return normalise(await runner.call(context, "search_toxicology_evidence", arguments))
    except ToxAgentError as exc:
        return {"raised": normalise(exc.envelope())}


async def _record(db) -> dict:
    """Every case, in one dict keyed by a name that says what it is."""
    outputs: dict[str, object] = {}

    runner, context, _, analysis_id, _ = await scenario(
        db, hits=(TITLELESS_HIT, ACCEPTED_HIT, OFF_ALLOWLIST_HIT),
    )
    outputs["mixed_hits_with_an_analysis"] = await _call(
        runner, context, {"analysis_id": analysis_id, "query": "hERG blockade", "limit": 5},
    )
    outputs["the_same_search_again_reuses_what_was_stored"] = await _call(
        runner, context, {"analysis_id": analysis_id, "query": "hERG blockade", "limit": 5},
    )

    runner, context, _, analysis_id, _ = await scenario(
        db, hits=(TITLELESS_HIT, ACCEPTED_HIT, OFF_ALLOWLIST_HIT),
    )
    outputs["assessed_against_an_endpoint"] = await _call(
        runner, context,
        {"analysis_id": analysis_id, "query": "hERG blockade", "limit": 5, "endpoint": "herg"},
    )

    runner, context, _, analysis_id, _ = await scenario(db, hits=(ACCEPTED_HIT,))
    outputs["subjectless_search"] = await _call(
        runner, context, {"query": "terfenadine hERG", "limit": 5},
    )

    runner, context, _, analysis_id, _ = await scenario(db, hits=(ACCEPTED_HIT,))
    budgeted = replace(context, budget={"max_searches": 1})
    outputs["first_search_inside_a_budget_of_one"] = await _call(
        runner, budgeted, {"analysis_id": analysis_id, "query": "one", "limit": 5},
    )
    outputs["second_search_past_a_budget_of_one"] = await _call(
        runner, budgeted, {"analysis_id": analysis_id, "query": "two", "limit": 5},
    )

    runner, context, _, _, _ = await scenario(db, hits=(ACCEPTED_HIT,))
    outputs["an_analysis_that_is_not_in_the_session"] = await _call(
        runner, context, {"analysis_id": "ana_" + "0" * 32, "query": "x", "limit": 5},
    )
    return outputs


async def test_the_tool_output_has_not_changed(db):
    recorded = await _record(db)

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(recorded, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        pytest.skip(f"wrote {GOLDEN.name}")

    expected = json.loads(GOLDEN.read_text())
    assert json.loads(json.dumps(recorded, sort_keys=True)) == expected
