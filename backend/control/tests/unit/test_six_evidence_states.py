"""The six states a reader can be in beside one prediction (design table, M1).

Same snapshot of the model, six different bodies of evidence. The statement
above the answer must say a different true thing in each, in both languages,
and must never say what another state says.
"""
from __future__ import annotations

import pytest

from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.standing import Predicted, Record, Rung, SearchState, assess
from toxagent.report.answer_visuals import compose_summary, compose_unchecked_summary

P = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")
FOUND = {Rung.MEASURED_HERE: SearchState.FOUND, Rung.MEASURED_NEARBY: SearchState.FOUND}


def own(ref, number, origin):
    return Record(ref=ref, same_molecule=True, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, "uM"), origin=origin)


def near(ref, number, origin, molecule):
    return Record(ref=ref, same_molecule=False, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, "uM"), origin=origin,
                  molecule=molecule, similarity=0.8)


STATES = {
    "D1 opposes": ([own("d1", "50", "a")], FOUND, "defer"),
    "D2 agrees": ([own("d2", "3", "b")], FOUND, "corroborated"),
    "D1 and D2 disagree": ([own("d1", "50", "a"), own("d2", "3", "b")], FOUND, "undetermined"),
    "only a neighbour": ([near("n1", "40", "c", "M9")], FOUND, "undetermined"),
    "a source was down": ([], {Rung.MEASURED_HERE: SearchState.UNAVAILABLE}, "undetermined"),
}


def summary(name, language):
    records, searched, _ = STATES[name]
    return compose_summary(assess(P, records, searched=searched).to_dict(language), "obs_x", language)


@pytest.mark.parametrize("language", ["en", "vi"])
def test_each_state_gets_its_own_verdict_and_its_own_sentence(language):
    sentences = {}
    for name, (_, _, verdict) in STATES.items():
        found = summary(name, language)
        assert found.verdict == verdict, name
        sentences[name] = found.sentence
    assert len(set(sentences.values())) == len(STATES), sentences


def test_a_neighbour_is_a_lead_and_not_a_finding_of_nothing():
    neighbour, empty = summary("only a neighbour", "en"), summary("a source was down", "en")
    assert "leads from other molecules" in neighbour.sentence
    assert "none of them verifies this molecule" in neighbour.sentence
    assert "leads" not in empty.sentence


def test_a_source_that_was_down_never_says_no_data_exists():
    for language, said in (("en", "could not be asked"), ("vi", "không hỏi được")):
        sentence = summary("a source was down", language).sentence
        assert said in sentence
        assert "no comparable measurement" not in sentence and "chưa tìm thấy" not in sentence


def test_disagreement_is_not_resolved_by_the_statement():
    sentence = summary("D1 and D2 disagree", "en").sentence
    assert "disagree with each other" in sentence
    assert "corroborat" not in sentence.lower() and "defer" not in sentence.lower()


@pytest.mark.parametrize("language, text", [
    ("en", "This is the model's prediction. It has not been checked against outside sources."),
    ("vi", "Đây là dự đoán của mô hình. Chưa kiểm tra bằng nguồn ngoài."),
])
def test_a_prediction_nobody_has_checked_says_so_and_carries_no_values(language, text):
    found = compose_unchecked_summary("obs_p", language)
    assert (found.verdict, found.sentence, found.values) == ("not_checked", text, "")
