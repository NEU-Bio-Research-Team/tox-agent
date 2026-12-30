"""The repair turn is told what it can do, and how many corrections it has.

Found 2026-12-28 by building the prompt offline: the repair turn ran under
``decision_support_repair`` (four tools) but its prompt was the investigator's, which
names ten tools the repair cannot call, and told every deployment it had "one correction
attempt" although the configured number of candidates per run is a setting.
"""
from __future__ import annotations

from toxagent.harness.context import (
    ANSWER_FORMAT,
    PinnedReference,
    SessionCheckpoint,
    answer_format_for,
    build_repair_prompt,
    build_system_prompt,
    correction_sentence,
)
from toxagent.tools.registry import PROFILES

REPAIR = PROFILES["decision_support_repair"]
UNCALLABLE = sorted(set().union(*PROFILES.values()) - REPAIR)

PINS = [
    PinnedReference("analysis", "ana_1", "canonical SMILES=CCO; read values only with get_analysis_slice"),
    PinnedReference("evidence", "evd_1", "'A paper'; read with get_evidence_record"),
    PinnedReference("explanation", "obs_9", "already computed — read with get_explanation_slice"),
    PinnedReference("report", "rep_1", "read with get_report_summary"),
    PinnedReference("screening", "scr_1", "read with get_screening_state"),
]


def repair(**kw):
    """The claim-scoped repair: the full loop's, which finishes with ``submit_answer_repair``."""
    return build_repair_prompt(question="Should hERG stop us?", pinned=PINS, correction_attempts=1,
                               scoped=True, **kw)


def whole_answer_repair(**kw):
    """A route whose profile has no ``submit_answer_repair`` hands back the whole answer."""
    return build_repair_prompt(question="Should hERG stop us?", pinned=PINS, correction_attempts=1, **kw)


def test_the_repair_prompt_names_no_tool_the_repair_profile_lacks():
    prompt = repair()
    assert [name for name in UNCALLABLE if name in prompt] == []


def test_the_investigators_prompt_does_name_them_which_is_why_it_was_not_reused():
    full = build_system_prompt(
        capability_profile="decision_support", checkpoint=SessionCheckpoint(), pinned=PINS,
        recent_messages=[], scientific_case="(case)")
    assert "get_artifact_inventory" in full and "search_toxicology_evidence" in full


def test_it_still_says_what_a_repair_needs_to_know():
    prompt = repair()
    assert "Should hERG stop us?" in prompt
    assert "decision_support_repair" in prompt
    assert "evidence_scope_limited" in prompt and "{{placeholder}}" in prompt  # the contract and the placeholders
    # It is told it edits an answer, not that it writes one: nothing of the first-draft recipe.
    assert "repairing an answer that already exists" in prompt
    assert "claim_recipes" not in prompt and "development_posture" not in prompt


def test_the_scoped_repair_is_told_to_finish_with_the_tool_it_has_and_no_other():
    prompt = repair()
    assert "submit_answer_repair" in prompt
    assert "submit_grounded_answer" not in prompt


def test_a_whole_answer_repair_still_names_the_tool_it_finishes_with():
    prompt = whole_answer_repair()
    assert "submit_grounded_answer" in prompt
    assert "repairing an answer that already exists" not in prompt


def test_the_scoped_repair_prompt_is_shorter_than_the_first_drafts():
    assert len(repair()) < len(whole_answer_repair())


def test_it_keeps_only_the_references_it_can_act_on():
    prompt = repair()
    assert "ana_1" in prompt and "evd_1" in prompt
    for kind_id in ("obs_9", "rep_1", "scr_1"):
        assert kind_id not in prompt


def test_the_number_of_corrections_is_the_deployments_not_a_constant():
    assert correction_sentence(1) == "You have one correction attempt"
    assert correction_sentence(2) == "You have 2 correction attempts"
    assert correction_sentence(0) == "You have no correction attempt"
    assert answer_format_for(1) is ANSWER_FORMAT  # the default prompt is unchanged
    assert "You have 2 correction attempts" in answer_format_for(2)
    assert "You have one correction attempt" not in answer_format_for(2)
    assert "You have no correction attempt" in answer_format_for(0)


def test_the_first_turn_states_the_configured_corrections():
    def prompt(n):
        return build_system_prompt(capability_profile="decision_support",
                                   checkpoint=SessionCheckpoint(), pinned=[], recent_messages=[],
                                   correction_attempts=n)
    assert "You have one correction attempt" in prompt(1)
    assert "You have 2 correction attempts" in prompt(2)


def test_the_repair_prompt_states_the_corrections_it_has_left():
    prompt = build_repair_prompt(question="q", pinned=[], correction_attempts=2)
    assert "You have 2 correction attempts" in prompt
    scoped = build_repair_prompt(question="q", pinned=[], correction_attempts=2, scoped=True)
    assert "You have 2 correction attempts if the server refuses the repaired answer" in scoped
