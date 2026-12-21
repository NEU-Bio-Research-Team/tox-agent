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


def _visible(db) -> set[str]:
    predictor = StubPredictor().client()
    registry = build_registry(
        db, predictor, CreateAnalysis(db, predictor, PolicySettings()), PolicySettings(),
    )
    return {tool.name for tool in registry.visible_for("decision_support")}


async def test_plan_next_action_is_part_of_the_decision_support_surface(db):
    assert "plan_next_action" in _visible(db)
