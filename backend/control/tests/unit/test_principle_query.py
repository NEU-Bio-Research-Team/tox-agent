"""The query a question about a method or principle is asked in a second time."""
from __future__ import annotations

import pytest

from toxagent.research.query_plan import principle_query


@pytest.mark.parametrize("text, expected", [
    ("firefly luciferase inhibitors that cause false positives in reporter assays",
     "TITLE_ABS:(luciferase AND inhibitors AND positives AND reporter) sort_cited:y"),
    ("cryo-EM structure of the open hERG potassium channel",
     'TITLE_ABS:("cryo-EM" AND structure AND hERG AND potassium) sort_cited:y'),
    ("comparing ways to define the applicability domain of QSAR models",
     "TITLE_ABS:(comparing AND define AND applicability AND QSAR) sort_cited:y"),
])
def test_codes_and_the_longest_words_are_required_in_title_or_abstract_most_cited_first(text, expected):
    assert principle_query(text) == expected


@pytest.mark.parametrize("text", [
    'TITLE:"hERG" AND IC50',            # already Europe PMC syntax
    "hERG AND IC50 patch clamp",        # a capital operator
    "sotalol hERG (IC50 OR Ki)",        # parentheses
    "sotalol hERG IC50 sort_date:y",    # the agent chose its own order
    "SORT_CITED:y hERG blockers",       # in any case
    "assay",                            # one word: no narrower question than the one asked
    "the of and",                       # nothing but connectives
    "",
])
def test_a_query_already_in_the_providers_syntax_or_too_thin_is_left_alone(text):
    assert principle_query(text) is None


def test_a_lowercase_and_in_a_sentence_is_a_word_and_not_an_operator():
    assert principle_query("hERG potassium channels and cardiac arrhythmia review") == \
        "TITLE_ABS:(hERG AND potassium AND channels AND arrhythmia) sort_cited:y"


def test_what_reaches_the_provider_holds_only_letters_digits_and_hyphens_from_the_text():
    built = principle_query("androgen receptor; DROP TABLE x -- 'assay' <script> interference?")
    body = built[len("TITLE_ABS:("):built.index(")")]
    assert all(part == "AND" or part.replace("-", "").replace('"', "").isalnum() for part in body.split())


def test_the_same_question_always_builds_the_same_query():
    text = "fluorescent compounds interfering with high-throughput screening readouts"
    assert principle_query(text) == principle_query(text)
