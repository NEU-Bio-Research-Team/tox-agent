"""Which conclusion a reader is told is the case's (audit 2026-12-29, P0 / M0).

The same answer must come from the chat's dossier, the investigation board, the
report and the next turn's checkpoint, for a dossier written before the rule
too.
"""
from __future__ import annotations

from toxagent.application.investigation.scientific_case_service import report_dossier_view
from toxagent.domain.scientific_case.trust import (
    BASIS_EARLIER_RELEASE,
    BASIS_NONE,
    BASIS_RELEASED,
    proposed_conclusion,
    trusted_conclusion,
)

PROPOSAL = {
    "status": "proposed", "run_id": "run_2",
    "can_say": [{"text": "The channel is blocked by X-17.", "evidence_ids": ["e1"],
                 "sources": ["rec_1"]}],
    "cannot_say": ["Whether the block is clinically relevant."], "what_would_change": [],
}
EARLIER = {
    "can_say": [{"text": "The model scores X-17 above its cut-off.", "evidence_ids": ["e0"],
                 "sources": ["obs_1"]}],
    "cannot_say": [], "what_would_change": ["A measurement of X-17."],
}


def test_a_proposal_alone_is_not_what_the_case_can_say():
    shown = trusted_conclusion(PROPOSAL, None)
    assert shown["basis"] == BASIS_NONE
    assert shown["can_say"] == [] and shown["cannot_say"] == []
    assert shown["unpublished_proposal_present"] is True


def test_a_proposal_over_an_earlier_release_shows_the_release():
    shown = trusted_conclusion(PROPOSAL, EARLIER)
    assert shown["basis"] == BASIS_EARLIER_RELEASE
    assert [line["text"] for line in shown["can_say"]] == [
        "The model scores X-17 above its cut-off."]
    assert shown["unpublished_proposal_present"] is True
    # The proposal's own words are nowhere in what a reader is shown.
    assert "blocked by X-17" not in repr(shown)


def test_a_conclusion_written_before_release_policies_existed_is_trusted():
    legacy = {key: value for key, value in PROPOSAL.items() if key != "status"}
    shown = trusted_conclusion(legacy, None)
    assert shown["basis"] == BASIS_RELEASED
    assert shown["can_say"][0]["text"] == "The channel is blocked by X-17."
    assert shown["unpublished_proposal_present"] is False


def test_an_empty_conclusion_says_nothing_was_published():
    assert trusted_conclusion({}, None)["basis"] == BASIS_NONE
    assert trusted_conclusion(None, None)["can_say"] == []
    empty_proposal = {"status": "proposed", "can_say": [], "cannot_say": []}
    assert trusted_conclusion(empty_proposal, None)["unpublished_proposal_present"] is False


def test_the_proposal_is_available_only_through_its_own_selector():
    assert proposed_conclusion(PROPOSAL)["can_say"][0]["text"].startswith("The channel")
    assert proposed_conclusion(EARLIER) is None
    assert proposed_conclusion({"status": "proposed"}) is None


def test_the_report_reads_the_same_conclusion_as_everything_else():
    dossier = {"case_id": "c", "run_id": "run_2", "conclusion": PROPOSAL,
               "released_conclusion": EARLIER, "hypotheses": [], "open_uncertainties": [],
               "next_tests": []}
    view = report_dossier_view(dossier)
    shown = trusted_conclusion(PROPOSAL, EARLIER)
    assert [line["text"] for line in view["conclusion"]["can_say"]] == [
        line["text"] for line in shown["can_say"]]
    assert view["conclusion"]["can_say"][0]["sources"] == ["obs_1"]
    assert view["conclusion"]["unpublished_proposal_left_out"] is True
    assert view["conclusion"]["basis"] == BASIS_EARLIER_RELEASE
