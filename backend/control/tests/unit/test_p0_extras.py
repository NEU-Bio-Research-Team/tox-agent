"""Two P0 cases that needed a test of their own (see tests/p0/test_p0_conformance.py)."""
from __future__ import annotations

from datetime import datetime, timezone

from toxagent.domain.ids import RUN, SESSION, new_id
from toxagent.domain.observation import Observation, ObservationKind, Producer
from toxagent.report.score_visuals import render_score_bar
from toxagent.validation.limitations import required_for_answer

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _prediction(section):
    return Observation.create(
        session_id=new_id(SESSION), run_id=new_id(RUN), producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION, schema_version="toxpred-prediction-v1",
        canonical_payload={"predictions": {"herg": section}}, model_projection={}, provenance={}, now=NOW)


def test_a_bar_is_not_drawn_without_a_threshold():
    # A bar with one mark is a number with decoration; the table beside it says what is missing.
    assert render_score_bar(_prediction({"probability_blocker": 0.7, "label": "blocker"}), "herg") is None
    assert render_score_bar(_prediction({"threshold": 0.5}), "herg") is None
    assert render_score_bar(_prediction({"probability_blocker": 0.7, "threshold": 0.5}), "herg") is not None


class _Claim:
    kind = "scientific"
    field_path = "attribution.atoms.0.importance"
    observation_id = "obs_a"


def test_an_attribution_claim_owes_the_not_causality_limitation():
    required = required_for_answer([_Claim()], observation_limitations={}, observation_kinds={})
    assert "attribution_not_causality" in required
