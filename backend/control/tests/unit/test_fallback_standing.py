"""The deterministic fallback keeps what the independent-evidence check found.

Study 4 (docs/results/ladder-benchmark-2026-12-24.md): the ladder found 14 of the
predictor's errors, and none of the 14 answers that fell back carried its verdict,
because the fallback was built from the prediction alone. The check is code, so its
verdict is as true after a failed answer as before one.
"""
from __future__ import annotations

from datetime import datetime, timezone

from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.ids import RUN, SESSION, new_id
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.observation import Observation, ObservationKind, Producer
from toxagent.domain.standing import SCHEMA_VERSION, Predicted, Record, assess
from toxagent.validation.fallback import build_fallback_answer

NOW = datetime(2026, 12, 28, tzinfo=timezone.utc)
SESSION_ID, RUN_ID, OTHER_RUN = new_id(SESSION), new_id(RUN), new_id(RUN)
BLOCKER = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")


def prediction(run_id=RUN_ID):
    return Observation.create(
        session_id=SESSION_ID, run_id=run_id, producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION, schema_version="toxpred-prediction-v1",
        canonical_payload={"predictions": {"herg": {"probability_blocker": 0.7, "label": "blocker"}}},
        model_projection={}, provenance={}, now=NOW)


def standing(records, run_id=RUN_ID):
    payload = assess(BLOCKER, records).to_dict()
    return Observation.create(
        session_id=SESSION_ID, run_id=run_id, producer=Producer.POLICY,
        kind=ObservationKind.CALCULATION, schema_version=SCHEMA_VERSION,
        canonical_payload=payload, model_projection={}, provenance={}, now=NOW,
        required_limitations=("evidence_scope_limited",))


def measured(number, comparator="="):
    return Record(ref="r", same_molecule=True, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, "uM", comparator=comparator), origin="r")


def fallback(observations, language="en"):
    return build_fallback_answer(session_id=SESSION_ID, run_id=RUN_ID, observations=observations,
                                 language=language, now=NOW)


def test_the_verdict_and_mode_the_run_recorded_are_claims_of_the_fallback():
    check = standing([measured("50")])
    answer = fallback([prediction(), check])
    by_path = {c.field_path: c for c in answer.claims if c.observation_id == check.id}
    assert by_path["verdict"].rendered_value == "defer"
    assert by_path["mode"].rendered_value == "direct"
    assert "defer" in answer.answer_markdown and "direct" in answer.answer_markdown
    assert answer.is_fallback


def test_each_claim_resolves_to_its_field_in_the_observation():
    check = standing([measured("50")])
    for claim in fallback([prediction(), check]).claims:
        if claim.observation_id == check.id:
            assert check.value_at(claim.field_path) == claim.source_value


def test_an_undetermined_verdict_also_says_why():
    check = standing([])
    claims = {c.field_path: c.rendered_value for c in fallback([prediction(), check]).claims
              if c.observation_id == check.id}
    assert claims == {"verdict": "undetermined", "mode": "none",
                      "why_undetermined": "no_direct_measurement"}


def test_the_evidence_limitation_the_check_requires_travels_with_its_claims():
    codes = {limit.code.value for limit in fallback([prediction(), standing([measured("50")])]).limitations}
    assert "evidence_scope_limited" in codes


def test_a_check_another_run_made_is_not_borrowed():
    answer = fallback([prediction(), standing([measured("50")], run_id=OTHER_RUN)])
    assert all(c.field_path.startswith("predictions.") for c in answer.claims)
    assert "independent-evidence" not in answer.answer_markdown


def test_a_run_that_never_ran_the_check_gets_the_fallback_it_always_had():
    answer = fallback([prediction()])
    assert {c.field_path for c in answer.claims} == {
        "predictions.herg.probability_blocker", "predictions.herg.label"}
    assert "independent-evidence" not in answer.answer_markdown


def test_the_paragraph_follows_the_sessions_language():
    answer = fallback([prediction(), standing([measured("50")])], language="vi")
    assert "Bước kiểm tra bằng chứng độc lập" in answer.answer_markdown
    assert "defer" in answer.answer_markdown
