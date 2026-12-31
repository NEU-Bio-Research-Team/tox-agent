"""The fallback names what the session actually holds (audit 2026-12-29, PR 4).

The audit measured four gaps in the answer the server writes after a draft
fails: a Tox21-only session had no primary claim at all, a threshold question
got no threshold, no figure was in the prose, and with several independent
checks it quoted the first rather than the last. Each is a test here.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from toxagent.domain.ids import RUN, SESSION, new_id
from toxagent.domain.observation import Observation, ObservationKind, Producer
from toxagent.domain.standing import SCHEMA_VERSION
from toxagent.validation.fallback import build_fallback_answer, latest_standing

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)
SESSION_ID, RUN_ID = new_id(SESSION), new_id(RUN)
TASKS = ("NR-AR", "SR-MMP", "SR-p53")


def _utf16(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2:end * 2].decode("utf-16-le")


def prediction(predictions, *, run_id=RUN_ID):
    return Observation.create(
        session_id=SESSION_ID, run_id=run_id, producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION, schema_version="toxpred-prediction-v1",
        canonical_payload={"predictions": predictions}, model_projection={}, provenance={}, now=NOW)


def check(payload, *, at=NOW, run_id=RUN_ID):
    return replace(Observation.create(
        session_id=SESSION_ID, run_id=run_id, producer=Producer.POLICY,
        kind=ObservationKind.CALCULATION, schema_version=SCHEMA_VERSION,
        canonical_payload=payload, model_projection={}, provenance={}, now=NOW,
        required_limitations=("evidence_scope_limited",)), created_at=at)


HERG = {"herg": {"probability_blocker": 0.72, "label": "blocker", "threshold": 0.5,
                 "threshold_source": "model_default"}}
TOX21 = {"tox21": {"assays": {t: {"probability_activity": 0.8 if t == "SR-MMP" else 0.07,
                                  "active": t == "SR-MMP", "threshold": 0.5} for t in TASKS}}}


def fallback(observations, language="en"):
    return build_fallback_answer(session_id=SESSION_ID, run_id=RUN_ID, observations=observations,
                                 language=language, now=NOW)


def test_the_score_the_label_and_the_threshold_are_in_the_text_and_are_claims():
    answer = fallback([prediction(HERG)])
    for line in ("hERG score: 0.720", "hERG label: blocker", "hERG threshold: 0.500"):
        assert line in answer.answer_markdown
    paths = {c.field_path for c in answer.claims}
    assert paths == {"predictions.herg.probability_blocker", "predictions.herg.label",
                     "predictions.herg.threshold"}


def test_every_value_in_the_text_is_placed_by_a_recorded_span():
    answer = fallback([prediction(HERG)])
    for claim in answer.claims:
        (start, end), = claim.marks
        assert _utf16(answer.answer_markdown, start, end) == claim.rendered_value


def test_a_session_with_only_tox21_is_not_an_empty_answer():
    answer = fallback([prediction(TOX21)])
    assert answer.claims, "the fallback must name what the session has"
    text = answer.answer_markdown
    for task in TASKS:
        assert f"| {task} |" in text
    # Each assay keeps its own score and threshold; nothing is counted or ranked.
    sr_mmp = next(line for line in text.splitlines() if line.startswith("| SR-MMP |"))
    assert sr_mmp == "| SR-MMP | 0.800 | 0.500 | active |"
    paths = {c.field_path for c in answer.claims}
    assert "predictions.tox21.assays.SR-MMP.probability_activity" in paths
    assert "predictions.tox21.assays.NR-AR.threshold" in paths
    assert "number of" not in text.lower() and "most" not in text.lower()


def test_a_score_beside_its_threshold_shows_the_digits_that_tell_them_apart():
    near = {"herg": {"probability_blocker": 0.4996, "label": "non_blocker", "threshold": 0.5}}
    answer = fallback([prediction(near)])
    assert "hERG score: 0.4996" in answer.answer_markdown
    assert "hERG threshold: 0.5000" in answer.answer_markdown


def test_numbers_follow_the_sessions_language():
    answer = fallback([prediction(HERG)], language="vi")
    assert "hERG điểm: 0,720" in answer.answer_markdown
    assert "hERG ngưỡng: 0,500" in answer.answer_markdown


def test_with_several_checks_the_newest_one_that_reached_a_verdict_is_quoted():
    older = check({"verdict": "corroborated", "mode": "direct"}, at=NOW)
    newer = check({"verdict": "defer", "mode": "direct"}, at=NOW + timedelta(minutes=1))
    failed = check({"mode": "none"}, at=NOW + timedelta(minutes=2))  # no verdict: a refresh that failed
    assert latest_standing([older, newer, failed], RUN_ID) is newer
    answer = fallback([prediction(HERG), older, newer, failed])
    verdict = next(c for c in answer.claims if c.field_path == "verdict")
    assert verdict.rendered_value == "defer" and verdict.observation_id == newer.id


def test_a_check_that_never_reached_a_verdict_is_still_reported_as_such():
    only = check({"mode": "none", "why_undetermined": "no source could be asked"})
    assert latest_standing([only], RUN_ID) is only


def test_another_runs_check_is_not_this_runs():
    other = check({"verdict": "defer", "mode": "direct"}, run_id=new_id(RUN))
    assert latest_standing([other], RUN_ID) is None
    answer = fallback([prediction(HERG), other])
    assert not any(c.field_path == "verdict" for c in answer.claims)


def test_nothing_in_the_answer_is_text_a_model_wrote():
    from toxagent.validation.public_facts import field_label

    answer = fallback([prediction(HERG), check({"verdict": "defer", "mode": "direct"})])
    assert answer.is_fallback
    # A claim's text is the server's label for its field and the value, and nothing else.
    for claim in answer.claims:
        assert claim.text == f"{field_label(claim.field_path)}: {claim.rendered_value}"


def test_each_source_the_check_asked_says_what_became_of_the_question():
    payload = {"verdict": "undetermined", "mode": "none", "why_undetermined": "source_unavailable",
               "lookups": {"chembl_this_molecule": {"state": "unavailable"},
                           "openfda": {"state": "empty"},
                           "chembl_neighbours": {"state": "not_run"}}}
    answer = fallback([prediction(HERG), check(payload)])
    text = answer.answer_markdown
    unavailable = next(line for line in text.splitlines() if line.startswith("- ChEMBL, this molecule"))
    assert "says nothing about whether data exists" in unavailable
    empty = next(line for line in text.splitlines() if line.startswith("- openFDA labels"))
    assert "nothing usable was found" in empty
    assert "not asked in this run" in text
    # An unreachable source is never reported as an empty one.
    assert "nothing usable" not in unavailable
    paths = {c.field_path for c in answer.claims}
    assert {"lookups.chembl_this_molecule.state", "lookups.openfda.state",
            "lookups.chembl_neighbours.state"} <= paths
    for claim in answer.claims:
        (start, end), = claim.marks[:1]
        assert _utf16(text, start, end) == claim.rendered_value


def test_the_same_states_are_told_in_vietnamese():
    payload = {"verdict": "undetermined", "mode": "none",
               "lookups": {"openfda": {"state": "unavailable"}}}
    text = fallback([prediction(HERG), check(payload)], language="vi").answer_markdown
    assert "không cho biết có hay không có dữ liệu" in text
