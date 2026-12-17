"""The OFF path of decision_loop_v1, which had no test of its own.

The flag expired on 2026-12-12 and the product test for it only runs with the
flag on, so nothing said what a deployment without it looks like. Whether the
flag can be deleted is a decision about evidence (its removal condition is a
pilot against the #71 controls); until then this pins what OFF is.
"""
from __future__ import annotations

import pytest

from toxagent.application.prediction.create_analysis import CreateAnalysis
from toxagent.platform.config import PolicySettings
from toxagent.tools.bootstrap import build_registry
from tests.support.predictor import StubPredictor

pytestmark = pytest.mark.anyio

OTHER_AGENT_FLAGS = ("ANSWER_DRAFT_V2", "SCIENTIFIC_CASE_V1", "INVESTIGATOR_CONTRACT_V1", "TYPED_STOP_V1")


def _visible(db) -> set[str]:
    predictor = StubPredictor().client()
    registry = build_registry(
        db, predictor, CreateAnalysis(db, predictor, PolicySettings()), PolicySettings(),
    )
    return {tool.name for tool in registry.visible_for("decision_support")}


async def test_plan_next_action_exists_only_with_its_flag_on(db, monkeypatch):
    for flag in OTHER_AGENT_FLAGS:
        monkeypatch.setenv(f"TOXAGENT_FLAG_{flag}", "1")

    monkeypatch.delenv("TOXAGENT_FLAG_DECISION_LOOP_V1", raising=False)
    assert "plan_next_action" not in _visible(db)

    monkeypatch.setenv("TOXAGENT_FLAG_DECISION_LOOP_V1", "1")
    assert "plan_next_action" in _visible(db)
