"""What a reader of the event feed may see (audit 2026-12-29, P0 / M0).

The draft of an answer is announced as a tool call before any validator has
looked at it. These tests pin the three leaks the audit measured -- the
arguments preview, a rejection's quoted text and the model's thinking -- on the
live path and on events already stored.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from toxagent.domain.events import Event, EventType
from toxagent.domain.ids import SESSION, new_id
from toxagent.streaming.public_events import PROJECTED_TYPES, public_event_dict
from toxagent.streaming.sse import _envelope
from toxagent.domain.public_progress import PREVIEWABLE_TOOLS, public_arguments_preview

DRAFT = "hERG score 0.72 for X-17 is above the 0.50 cut-off, so the molecule blocks the channel."


def _event(event_type: EventType, payload: dict, *, entity_type: str = "tool_call") -> Event:
    return Event.create(
        session_id=new_id(SESSION), sequence=1, type=event_type, entity_type=entity_type,
        entity_id="e1", occurred_at=datetime.now(timezone.utc), run_id=None, payload=payload,
    )


@pytest.mark.parametrize("tool", [
    "submit_grounded_answer", "submit_answer_repair", "submit_claim_review",
    "update_scientific_case", "record_decision_plan", "propose_skill_draft",
    "plan_next_action", "assess_prediction_standing", "submit_report_synthesis",
])
def test_a_tool_that_writes_prose_is_announced_by_name_only(tool):
    arguments = {"answer_markdown": DRAFT, "reason": DRAFT, "claims": [{"text": DRAFT}]}
    assert public_arguments_preview(tool, arguments) is None


def test_the_draft_is_not_in_the_started_event_even_when_it_was_stored_there():
    # What the outbox holds for a run written before the rule: the draft's
    # first 240 characters, sorted so ``answer_markdown`` leads.
    stored = json.dumps({"answer_markdown": DRAFT, "claims": []}, sort_keys=True)[:240]
    event = _event(EventType.TOOL_STARTED, {
        "tool_name": "submit_grounded_answer", "arguments_preview": stored})
    served = public_event_dict(event)
    assert served["payload"]["arguments_preview"] is None
    assert DRAFT[:30] not in json.dumps(_envelope(event))


def test_a_reading_call_keeps_its_selector_arguments_and_drops_the_rest():
    preview = public_arguments_preview(
        "get_analysis_slice",
        {"analysis_id": "ana_1", "section": "tox21", "task": "all", "notes": DRAFT})
    assert json.loads(preview) == {"analysis_id": "ana_1", "section": "tox21", "task": "all"}
    # The same rule applies to a whole stored object.
    stored = json.dumps({"analysis_id": "ana_1", "notes": DRAFT})
    event = _event(EventType.TOOL_STARTED, {
        "tool_name": "get_analysis_slice", "arguments_preview": stored})
    assert json.loads(public_event_dict(event)["payload"]["arguments_preview"]) == {
        "analysis_id": "ana_1"}


def test_an_unknown_tool_is_never_previewed_whatever_its_arguments_look_like():
    assert public_arguments_preview("a_tool_added_next_year", {"query": "hERG"}) is None


def test_a_rejection_says_which_rule_and_where_and_never_quotes_the_draft():
    event = _event(EventType.ANSWER_REJECTED, {
        "candidate_generation": 1,
        "violations": [{
            "code": "number_not_in_claims", "path": "answer_markdown",
            "message": f"the number 0.72 in '{DRAFT}' is not a claim",
            "expected": DRAFT, "actual": "0.72"}],
    }, entity_type="run")
    served = public_event_dict(event)["payload"]
    assert served["candidate_generation"] == 1
    assert served["violations"] == [{
        "code": "number_not_in_claims", "path": "answer_markdown",
        "message": "number not in claims"}]
    assert DRAFT[:30] not in json.dumps(served)


def test_the_models_thinking_is_a_marker_not_text():
    event = _event(EventType.AGENT_REASONING, {
        "part_id": "p1", "text": DRAFT, "done": True, "truncated": False}, entity_type="reasoning")
    served = public_event_dict(event)["payload"]
    assert served == {"part_id": "p1", "done": True, "redacted": True}


def test_every_event_type_has_been_decided_on():
    """Adding an event type that carries model prose must be a decision here.

    ``passes_through`` lists the types whose payload is state (ids, counts,
    statuses). A new type is in neither set until someone reads its payload.
    """
    passes_through = {
        EventType.SESSION_CREATED, EventType.SESSION_TITLE_UPDATED,
        EventType.SESSION_SETTINGS_UPDATED, EventType.MESSAGE_CREATED, EventType.RUN_QUEUED,
        EventType.RUN_SUBJECT_BOUND, EventType.RUN_STARTED, EventType.RUN_VALIDATING,
        EventType.RUN_COMPLETED, EventType.RUN_FAILED, EventType.RUN_CANCELLED,
        EventType.PART_CREATED, EventType.PART_UPDATED, EventType.TOOL_COMPLETED,
        EventType.TOOL_FAILED, EventType.ACTIVITY_STARTED, EventType.ACTIVITY_PROGRESS,
        EventType.ACTIVITY_COMPLETED, EventType.ACTIVITY_FAILED, EventType.OBSERVATION_CREATED,
        EventType.ANALYSIS_CREATED, EventType.EVIDENCE_CREATED, EventType.ANSWER_ACCEPTED,
        EventType.ANSWER_CANDIDATE, EventType.RUN_RESULT_RECORDED,
        EventType.RUNTIME_RECOVERY_STARTED, EventType.RUNTIME_USAGE_REPORTED,
        EventType.AGENT_TRACE, EventType.REPORT_BUILD_STARTED, EventType.REPORT_STAGE_CHANGED,
        EventType.REPORT_FIGURE_CREATED, EventType.REPORT_DRAFT_SAVED,
        EventType.REPORT_DRAFT_PATCHED,
        EventType.REPORT_COMPLETED, EventType.REPORT_COMPLETED_WITH_GAPS,
        EventType.REPORT_FAILED, EventType.REPORT_CANCELLED,
    }
    assert set(EventType) == passes_through | set(PROJECTED_TYPES)
    assert not passes_through & set(PROJECTED_TYPES)


def test_the_list_of_previewable_tools_names_only_tools_that_read():
    writers = {name for name in PREVIEWABLE_TOOLS
               if name.startswith(("submit_", "update_", "record_", "propose_", "plan_"))}
    assert not writers
