"""Which questions the server answers from a stored field (M0, U01/U02/U43).

Precision first: a question is a lookup only when every word is part of a plain
request for a field. Everything below the line goes to the investigator.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from toxagent.application.conversation.lookup import answer_for, names_are_known, parse_lookup
from toxagent.domain.ids import RUN, SESSION, new_id
from toxagent.domain.observation import Observation, ObservationKind, Producer

HELD = ("herg", "tox21")


@pytest.mark.parametrize("question, fields, draw", [
    ("Điểm hERG của X-17?", ("score",), False),
    ("Điểm hERG bao nhiêu? Chỉ đọc số.", ("score",), False),
    ("What is the hERG score for X-17?", ("score",), False),
    ("Show me the hERG threshold", ("threshold",), False),
    ("hERG label for aspirin", ("label",), False),
    ("What does the predictor say about hERG?", ("score", "label", "threshold"), False),
    ("Vẽ cho tôi xem điểm hERG nằm đâu so với ngưỡng", ("score", "threshold"), True),
    ("Plot the hERG score against its threshold", ("score", "threshold"), True),
])
def test_a_plain_request_for_a_field_is_a_lookup(question, fields, draw):
    request = parse_lookup(question, endpoints_held=HELD)
    assert request is not None, question
    assert (request.endpoint, request.fields, request.draw) == ("herg", fields, draw)


def test_a_tox21_assay_is_named_by_its_task():
    request = parse_lookup("Tox21 SR-MMP score", endpoints_held=HELD)
    assert (request.endpoint, request.task) == ("tox21", "SR-MMP")
    assert parse_lookup("tox21 sr_mmp score", endpoints_held=HELD).task == "SR-MMP"


@pytest.mark.parametrize("question", [
    "Is the hERG score high?",                       # a judgement in one word
    "Should we trust the hERG score?",               # assessment
    "Điểm hERG có đáng tin không?",                  # assessment, Vietnamese
    "hERG score and why is it positive?",            # a second request
    "What does the literature say about the hERG score?",   # a source
    "I measured 30 µM, what is the hERG score now?",        # new researcher input
    "Compare the hERG score with the Tox21 score",           # two endpoints
    "What is the hERG score of the molecule I described yesterday in detail?",   # too long
    "Điểm của nó?",                                   # no endpoint, two held
    "ClinTox score",                                  # an endpoint the snapshot does not hold
    "",
])
def test_anything_else_is_left_to_the_investigator(question):
    assert parse_lookup(question, endpoints_held=HELD) is None, question


def test_a_snapshot_with_one_endpoint_needs_no_endpoint_in_the_question():
    request = parse_lookup("What is the score?", endpoints_held=("herg",))
    assert request is not None and request.endpoint == "herg"


NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _prediction(score, threshold):
    return Observation.create(
        session_id=new_id(SESSION), run_id=new_id(RUN), producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION, schema_version="toxpred-prediction-v1",
        canonical_payload={"predictions": {"herg": {
            "probability_blocker": score, "label": "non_blocker", "threshold": threshold,
            "model_id": "herg-v1"}}},
        model_projection={}, provenance={}, now=NOW,
        required_limitations=("uncalibrated_probability",))


def _ask(question, observation, language="en"):
    request = parse_lookup(question, endpoints_held=("herg",))
    return answer_for(request, observation, session_id=observation.session_id,
                      run_id=observation.run_id, language=language, now=NOW)


def test_a_score_that_rounds_to_its_threshold_is_shown_with_the_digits_that_differ():
    answer = _ask("hERG score and threshold", _prediction(0.4996, 0.5))
    text = answer.answer_markdown
    assert "hERG score: 0.4996" in text and "hERG threshold: 0.5000" in text
    assert "round to the same figure" in text


def test_a_field_the_snapshot_does_not_hold_is_said_and_not_replaced():
    observation = _prediction(0.7, 0.5)
    request = parse_lookup("What is the hERG label?", endpoints_held=("herg",))
    stripped = Observation.create(
        session_id=observation.session_id, run_id=observation.run_id, producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION, schema_version="toxpred-prediction-v1",
        canonical_payload={"predictions": {"herg": {"probability_blocker": 0.7}}},
        model_projection={}, provenance={}, now=NOW)
    answer = answer_for(request, stripped, session_id=stripped.session_id, run_id=stripped.run_id,
                        language="en", now=NOW)
    assert "holds no stored" in answer.answer_markdown
    assert answer.claims == ()


def test_the_probability_limitation_travels_with_the_score():
    answer = _ask("What is the hERG score?", _prediction(0.7, 0.5))
    assert [l.code.value for l in answer.limitations] == ["uncalibrated_probability"]


# --- a compound named in the question must be one the user already named -----------------------

def test_the_words_used_as_a_name_are_kept_with_the_request():
    assert parse_lookup("Điểm hERG của X-17?", endpoints_held=HELD).names == ("x-17",)
    assert parse_lookup("What is the hERG score?", endpoints_held=HELD).names == ()


@pytest.mark.parametrize("said, known", [
    (["Analyse X-17 for hERG: CC(=O)O"], True),
    (["analyse x17 please"], True),            # with or without the dash
    (["Hãy phân tích X 17"], False),           # "x-17" is not "x" and "17" said apart
    (["Analyse aspirin"], False),
    ([], False),
])
def test_a_name_is_known_only_when_the_user_used_it_before(said, known):
    request = parse_lookup("Điểm hERG của X-17?", endpoints_held=HELD)
    assert names_are_known(request, said) is known


def test_a_question_that_names_nobody_needs_no_earlier_mention():
    request = parse_lookup("What is the hERG score?", endpoints_held=HELD)
    assert names_are_known(request, []) is True


def test_the_answer_quotes_the_name_it_was_asked_about():
    request = parse_lookup("What is the hERG score for X-17?", endpoints_held=("herg",))
    observation = _prediction(0.7, 0.5)
    text = answer_for(request, observation, session_id=observation.session_id,
                      run_id=observation.run_id, language="en", now=NOW).answer_markdown
    assert "You asked about \u201cx-17\u201d" in text
