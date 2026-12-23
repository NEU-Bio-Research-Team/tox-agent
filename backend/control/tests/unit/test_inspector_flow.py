"""The run inspector's flow builder: rows in, nodes and edges out. No database."""
from datetime import datetime, timedelta, timezone

from toxagent.inspector.flow import build_flow

T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def run(**over):
    row = {"id": "run_1", "session_id": "ses_1", "trigger_message_id": "msg_1", "lane": "agentic",
           "intent": "decision_support", "status": "completed", "failure_code": None,
           "potentially_billed": False, "created_at": at(0), "started_at": at(1), "ended_at": at(20),
           "deadline_at": at(300), "runtime_binding_id": None}
    row.update(over)
    return row


def event(seq, type_, when, payload, entity_type="run", entity_id="run_1"):
    return {"sequence": seq, "type": type_, "occurred_at": at(when), "payload": payload,
            "entity_type": entity_type, "entity_id": entity_id}


def tool(id_, name, start, status="completed", phase="investigator", error_code=None):
    return {"id": id_, "tool_name": name, "status": status, "phase": phase, "error_code": error_code,
            "duration_ms": 12, "started_at": at(start), "ended_at": at(start + 0.1),
            "observation_ids": []}


def turn(seq, when, phase="investigator", profile="decision_support"):
    return event(seq, "agent.trace", when, {"kind": "turn", "phase": phase, "profile": profile,
                                           "model_id": "m", "provider_id": "p", "tool_count": 5,
                                           "prompt_tokens": 100})


def usage(when, tokens=100):
    return {"id": f"use_{when}", "runtime_binding_id": None, "model_id": "m", "input_tokens": tokens,
            "output_tokens": 10, "reasoning_tokens": 0, "cache_read_tokens": 0, "cost_amount": 0.001,
            "reported_at": at(when)}


def draft(generation, when, outcome, violations=None):
    return {"generation": generation, "created_at": at(when), "outcome": outcome, "phase": "initial",
            "payload": {"answer_markdown": f"draft {generation}"}, "violations": violations or []}


BASE = {"message": {"created_at": at(0), "parts": [{"index": 0, "type": "text", "content": {"text": "is it safe?"}}]},
        "snapshot": {"intent_decision": {"intent": "decision_support", "confidence": "high",
                                         "reason_codes": ["explicit_hint"]}, "created_at": at(0.5)}}


def test_a_run_with_nothing_recorded_still_draws_its_admission_and_result():
    flow = build_flow({"run": run(status="failed", failure_code="deadline_exceeded")})
    kinds = [n["kind"] for n in flow["nodes"]]
    assert kinds == ["admission", "result"]
    assert flow["nodes"][-1]["status"] == "error"
    assert flow["summary"]["failure_code"] == "deadline_exceeded"


def test_the_stages_come_in_the_order_the_run_went_through_them():
    data = {**BASE, "run": run(),
            "events": [turn(1, 2), turn(2, 12, "review_initial", "claim_review")],
            "tool_calls": [tool("t1", "get_analysis_slice", 3), tool("t2", "submit_grounded_answer", 9),
                           tool("t3", "submit_claim_review", 13, phase="review_initial")],
            "usage": [usage(4), usage(10), usage(14)],
            "drafts": [draft(1, 9.05, "candidate")],
            "release": {"outcome": "reviewed", "released_at": at(16), "detail": {"reviews": []}},
            "answer": {"id": "ans_1", "schema_version": "v2", "candidate_generation": 1, "is_fallback": False,
                       "answer_markdown": "ok", "created_at": at(17), "limitations": []},
            "claims": []}
    flow = build_flow(data)
    main = [n["kind"] + ":" + n["title"] for n in flow["nodes"] if n["row"] == 0]
    assert main == ["message:Question", "route:Route", "admission:Admission", "turn:Investigator",
                    "gate:Hard validator", "turn:Reviewer", "gate:Release gate", "answer:Answer",
                    "result:Result"]
    investigator = next(n for n in flow["nodes"] if n["title"] == "Investigator")
    steps = [n["title"] for n in flow["nodes"] if n["kind"] == "tool" and n["col"] == investigator["col"]]
    assert steps == ["get_analysis_slice", "submit_grounded_answer"]      # the review call is not here
    reviewer = next(n for n in flow["nodes"] if n["title"] == "Reviewer")
    assert [n["title"] for n in flow["nodes"] if n["kind"] == "tool" and n["col"] == reviewer["col"]] == ["submit_claim_review"]
    assert flow["summary"]["model_calls"] == 3 and flow["summary"]["tool_calls"] == 3


def test_a_rejected_draft_marks_the_validator_and_names_its_violations():
    data = {**BASE, "run": run(), "events": [turn(1, 2)],
            "tool_calls": [tool("t1", "submit_grounded_answer", 5, status="error", error_code="answer_validation_failed")],
            "drafts": [draft(1, 5.05, "rejected", [{"code": "claim_has_no_basis", "message": "needs a basis"}])]}
    flow = build_flow(data)
    gate = next(n for n in flow["nodes"] if n["id"] == "validator")
    assert gate["status"] == "error"          # nothing was accepted
    body = " ".join(" ".join(s.get("items", [])) if s["type"] == "list" else "" for s in gate["sections"])
    assert "claim_has_no_basis" in body
    call = next(n for n in flow["nodes"] if n["kind"] == "tool")
    assert call["status"] == "error"
    titles = [s["title"] for s in call["sections"]]
    assert "Answer draft" in titles and "Draft text" in titles   # the draft is joined to the call that made it


def test_a_fallback_answer_is_flagged_not_dressed_up_as_a_normal_one():
    data = {**BASE, "run": run(), "events": [turn(1, 2)],
            "answer": {"id": "ans_1", "schema_version": "v1", "candidate_generation": 2, "is_fallback": True,
                       "answer_markdown": "I could not produce…", "created_at": at(18), "limitations": []},
            "claims": []}
    answer = next(n for n in build_flow(data)["nodes"] if n["kind"] == "answer")
    assert answer["status"] == "warn" and "fallback" in answer["subtitle"]


def test_what_the_product_does_not_keep_is_said_not_drawn():
    flow = build_flow({**BASE, "run": run(), "events": [turn(1, 2)]})
    investigator = next(n for n in flow["nodes"] if n["kind"] == "turn")
    prompt = next(s for s in investigator["sections"] if s["title"] == "System prompt")
    assert "not stored" in prompt["body"]


def test_every_edge_joins_nodes_that_exist_and_columns_do_not_collide():
    data = {**BASE, "run": run(), "events": [turn(1, 2)],
            "tool_calls": [tool("t1", "a", 3), tool("t2", "b", 4)], "usage": [usage(3)]}
    flow = build_flow(data)
    ids = {n["id"] for n in flow["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in flow["edges"])
    cells = [(n["col"], n["row"]) for n in flow["nodes"]]
    assert len(cells) == len(set(cells))


def test_a_run_without_a_model_turn_shows_what_the_workflow_produced():
    made = [{"id": "obs_1", "kind": "prediction", "producer": "predictor", "schema_version": "v1",
             "created_at": at(2), "model_projection": {"p": 0.7}, "provenance": None},
            {"id": "obs_2", "kind": "applicability", "producer": "policy", "schema_version": "v1",
             "created_at": at(3), "model_projection": {"ok": True}, "provenance": None}]
    flow = build_flow({"run": run(intent="analysis"), "made": made})
    workflow = next(n for n in flow["nodes"] if n["kind"] == "workflow")
    steps = [n["title"] for n in flow["nodes"] if n["col"] == workflow["col"] and n["row"] > 0]
    assert steps == ["prediction", "applicability"] and "no model" in workflow["subtitle"]
