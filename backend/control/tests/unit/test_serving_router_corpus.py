"""A corpus for the serving router (investigation/investigation_router.py): read, or investigate.

Probed on 2026-12-24 against the router as it was, with a subject and an artifact
bound:

* 9 of 20 ordinary value lookups ("Cho tôi biết nhãn hERG", "Mô hình dự đoán gì
  cho Tox21 NR-AR?", "Tell me the applicability status") fell to
  ``default_investigate`` and paid for the full loop;
* 7 of 7 questions about the literature or a mechanism that happened to contain
  "what is" / "what does ... say" / "là bao nhiêu" went to ``read_explain``, a
  profile with no search -- the costlier mistake, because that answer can only
  decline;
* every Vietnamese marker failed on decomposed (NFD) text.

The corpus is the gate: a marker list may grow, but not by breaking a row here.
Each row is a sentence someone typed, not a rule restated.
"""
from __future__ import annotations

import unicodedata

import pytest
from toxagent.application.investigation import investigation_router as router

READS = [
    "Xác suất ức chế hERG của phân tử này là bao nhiêu?",
    "Kết quả dự đoán hERG của caffeine là gì?",
    "Cho tôi biết nhãn hERG của chất này",
    "Ngưỡng quyết định của mô hình hERG là bao nhiêu?",
    "Mô hình dự đoán gì cho Tox21 NR-AR?",
    "Cho mình xem xác suất hERG",
    "Kết quả hERG đã có chưa?",
    "Trạng thái applicability là gì?",
    "What is the hERG probability?",
    "What does the model say about hERG?",
    "Report the hERG blocker probability",
    "Tell me the applicability status",
    "Give me the decision threshold for hERG",
    "Show me the Tox21 results",
    "Which stage failed?",
    # Which readings stand out among those the run holds (live, 2026-12-28/29).
    "CC(=O)Nc1ccc(O)cc1 có tín hiệu Tox21 nào đáng chú ý?",
    "Có tín hiệu Tox21 nào nổi bật không?",
    "Assay Tox21 nào dương tính?",
    "Which Tox21 signals are notable?",
    "Which assays are active for this molecule?",
    "Are there any noteworthy Tox21 signals?",
]

#: The answer is in sources outside the run's artifacts: the read route cannot
#: search, so these must investigate whatever lookup phrase they contain.
SOURCES = [
    "What is known about caffeine and hERG in the literature?",
    "What is the evidence for hERG blockade by xanthines?",
    "What does the literature say about caffeine hERG?",
    "What is the IC50 reported for caffeine on hERG in PubMed?",
    "What is the mechanism of hERG blockade?",
    "Có nghiên cứu nào cho biết caffeine ức chế hERG là bao nhiêu?",
    "IC50 của caffeine trên hERG trong các bài báo là bao nhiêu?",
    "Tell me about the literature on the hERG label",
    "Cho tôi biết các nghiên cứu về nhãn hERG",
    # A scan shape, but the signals asked about are in the literature.
    "Which Tox21 signals are notable in the literature for caffeine?",
    "Có tín hiệu Tox21 nào đáng chú ý trong các nghiên cứu đã công bố?",
]

#: A judgement, not a field: printing the value does not answer it.
JUDGEMENTS = [
    "What is the safety of this compound?",
    "What is the unsafe dose?",
    "Is the hERG probability reliable?",
    "Give me a recommendation on the hERG threshold",
    "Có nên dừng phát triển chất này vì hERG không?",
    "Caffeine có nguy cơ ức chế hERG không?",
    "Why is the hERG probability low?",
    "Does this contradict the literature?",
    # A scan shape that asks what the signals mean, not which there are.
    "Are the active Tox21 signals reliable?",
    "Which Tox21 signals are notable, and why?",
    "Tín hiệu Tox21 nào đáng chú ý và có an toàn không?",
]


def _route(question: str) -> router.RouteDecision:
    return router.classify(question=question, has_subject=True, artifact_refs=["analysis:a1"])


@pytest.mark.parametrize("question", READS)
def test_a_plain_value_lookup_reads_what_the_run_holds(question):
    decision = _route(question)
    assert decision.route == router.READ_EXPLAIN, decision.reason_codes
    assert router.profile_for(decision.route) == "decision_support_read"


@pytest.mark.parametrize("question", SOURCES)
def test_a_question_about_outside_sources_is_never_sent_to_the_route_without_search(question):
    decision = _route(question)
    assert decision.route == router.INVESTIGATE
    assert decision.reason_codes == ("source_wording",)


@pytest.mark.parametrize("question", JUDGEMENTS)
def test_a_question_asking_for_a_judgement_investigates(question):
    assert _route(question).route == router.INVESTIGATE


@pytest.mark.parametrize("question", READS + SOURCES + JUDGEMENTS)
def test_decomposed_unicode_routes_like_composed(question):
    """The same sentence arrives composed or decomposed depending on the
    keyboard and the paste; a Vietnamese marker that only matches one of them
    routes the same question two ways."""
    decomposed = unicodedata.normalize("NFD", question)
    assert _route(decomposed).route == _route(unicodedata.normalize("NFC", question)).route


def test_a_marker_inside_a_longer_word_is_not_that_marker():
    """``"update"`` is not in ``"outdated"``; ``"rank"`` is not in ``"frank"``;
    ``"safe"`` is not in ``"safeguard"`` -- the substring match this replaced
    made each of those a different route."""
    assert router.classify(question="What is the outdated label?", has_subject=True,
                           artifact_refs=["analysis:a1"]).route == router.READ_EXPLAIN
    assert router.classify(question="What is Frank's label?", has_subject=True,
                           artifact_refs=["analysis:a1"], candidate_count=3).route == router.READ_EXPLAIN


def test_without_a_bound_subject_and_artifact_nothing_is_a_lookup():
    for question in READS:
        assert router.classify(question=question, has_subject=True, artifact_refs=[]).route == router.INVESTIGATE
