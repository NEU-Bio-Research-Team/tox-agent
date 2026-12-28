"""The ladder's words in each language, and the rule that a session's language reaches them.

Live 2026-12-28 (production, a Vietnamese session): the answer carried
"Nghĩa của phán quyết: A comparable measurement of this molecule is on the same side of the
declared cut-off ..." because the sentence a claim may cite existed only in English, and the
model copied it. These tests keep the sentence, the labels and the stored payload in the
session's language, without changing a single value.
"""
from __future__ import annotations

import re

import pytest

from toxagent.domain import standing_words as words
from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.standing import Mode, Predicted, Record, Rung, SearchState, Why, assess
from toxagent.domain.deferral import Deferral

BLOCKER = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")

#: Every machine key the ladder can print, in the order a reader could meet them.
MACHINE_KEYS = [
    *(r.value for r in Rung), *(s.value for s in SearchState), *(w.value for w in Why),
    *(m.value for m in Mode), *(d.value for d in Deferral),
]


def _here(ref, number, unit="uM", comparator="="):
    return Record(ref=ref, same_molecule=True, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, unit, comparator=comparator), origin=ref)


def test_every_language_has_every_label_and_reading():
    keys = {"rung": [r.value for r in Rung], "state": [s.value for s in SearchState],
            "mode": [m.value for m in Mode], "verdict": [d.value for d in Deferral],
            "why": [w.value for w in Why]}
    for language in words.LABELS:
        for kind, names in keys.items():
            for key in names:
                assert words.LABELS[language][kind].get(key, "").strip(), (language, kind, key)
    for language in words.READINGS:
        for kind in ("verdict", "mode", "state"):
            for key in keys[kind]:
                assert words.READINGS[language][kind][key].strip(), (language, kind, key)


def test_a_vietnamese_label_is_words_not_the_key():
    for kind in ("rung", "state", "mode", "verdict"):
        for key, text in words.LABELS["vi"][kind].items():
            assert text != key, (kind, key)


def test_the_languages_have_the_same_keys():
    assert {k: set(v) for k, v in words.LABELS["en"].items()} == {k: set(v) for k, v in words.LABELS["vi"].items()}
    assert {k: set(v) for k, v in words.READINGS["en"].items()} == {k: set(v) for k, v in words.READINGS["vi"].items()}


def test_an_unknown_language_falls_back_to_english_rather_than_failing():
    assert words.reading("verdict", "corroborated", "fr") == words.reading("verdict", "corroborated", "en")
    assert words.label("rung", "measured_here", "fr") == "Measured for this molecule"
    assert words.label("rung", "no_such_rung", "vi") == "no_such_rung"  # a key it does not know is shown as is


def test_a_vietnamese_reading_names_no_machine_key():
    """The reason for the whole table: a reader of the answer never meets `measured_here`.
    (The three words `blocker`, `non-blocker` and `defer` are the product's own labels.)"""
    pattern = re.compile(r"\b(measured_here|recorded_here|measured_nearby|not_run|no_direct_measurement|"
                         r"why_undetermined|may_say|must_not_say)\b")
    for kind, table in words.READINGS["vi"].items():
        for key, sentence in table.items():
            assert not pattern.search(sentence), (kind, key, sentence)
    for kind, table in words.LABELS["vi"].items():
        for key, text in table.items():
            assert not pattern.search(text), (kind, key, text)


def test_to_dict_in_english_is_what_it_always_was():
    payload = assess(BLOCKER, [_here("a", "50")]).to_dict()
    assert payload["language"] == "en"
    assert payload["readings"]["verdict"] == (
        "A comparable measurement of this molecule is on the other side of the declared cut-off "
        "from the prediction.")
    assert payload["labels"]["rungs"]["measured_here"] == "Measured for this molecule"


def test_to_dict_in_vietnamese_changes_the_words_and_no_value():
    english = assess(BLOCKER, [_here("a", "0.2")], searched={Rung.RECORDED_HERE: SearchState.EMPTY})
    en, vi = english.to_dict("en"), english.to_dict("vi")
    assert vi["language"] == "vi"
    assert vi["readings"]["verdict"].startswith("Một phép đo so sánh được")
    assert vi["readings"]["states"]["empty"].startswith("Nguồn đã được hỏi")
    assert vi["labels"]["rungs"]["measured_here"] == "Đã đo trên chính phân tử này"
    assert vi["labels"]["verdict"] == "ủng hộ dự đoán"
    # keys, values, numbers, the verdict itself: identical in every language
    for payload in (en, vi):
        payload.pop("readings"), payload.pop("labels"), payload.pop("language")
    assert en == vi


def test_an_undetermined_verdict_carries_the_reason_in_words():
    payload = assess(BLOCKER, []).to_dict("vi")
    assert payload["verdict"] == "undetermined" and payload["why_undetermined"] == "no_direct_measurement"
    assert payload["labels"]["why_undetermined"] == "chưa tìm thấy phép đo so sánh được của chính phân tử này"
    assert "lý do được nêu riêng" in payload["readings"]["verdict"]


@pytest.mark.parametrize("language", ["en", "vi"])
def test_the_figures_use_the_same_words_as_the_observation(language):
    """One table: a figure and an answer cannot name the same rung two ways."""
    from toxagent.report import answer_visuals

    table = answer_visuals._WORDS[language]
    for key, text in words.flat_labels(language).items():
        assert table[key] == text, key


# ── a claim's value in words ──────────────────────────────────────────────────

@pytest.mark.parametrize("path, raw, expected", [
    ("verdict", "corroborated", "ủng hộ dự đoán"),
    ("mode", "direct", "có phép đo so sánh được của chính phân tử này"),
    ("why_undetermined", "no_direct_measurement", "chưa tìm thấy phép đo so sánh được của chính phân tử này"),
    ("rungs.measured_here.state", "found", "tìm thấy"),
    ("rungs.mechanism.state", "not_run", "chưa chạy"),
    ("lookups.chembl_here.state", "empty", "đã tìm, không có gì dùng được"),
])
def test_a_ladder_value_has_words_in_vietnamese(path, raw, expected):
    assert words.display_value(path, raw, "vi") == expected


def test_a_value_outside_the_ladder_has_no_words():
    """A chip for any other field shows the value as written; nothing is invented for it."""
    assert words.display_value("explainer_standing.faithfulness_vs_random_control",
                               "not_better_than_random_control", "vi") is None
    assert words.display_value("rungs.measured_here.summary.count", "15", "vi") is None
    assert words.display_value("verdict", "no_such_verdict", "vi") is None
    assert words.display_value(None, "found", "vi") is None and words.display_value("verdict", None, "vi") is None


def test_the_words_of_an_unknown_language_are_english():
    assert words.display_value("mode", "direct", "fr") == words.LABELS["en"]["mode"]["direct"]
