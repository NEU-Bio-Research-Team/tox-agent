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


def _repaired_run():
    first = {"status": "completed", "counts": {"not_supported": 1},
             "verdicts": [{"verdict": "not_supported", "reason": "first-round reason"}]}
    final = {"status": "completed", "counts": {"supported": 1},
             "verdicts": [{"verdict": "supported", "reason": "second-round reason"}]}
    return {**BASE, "run": run(ended_at=at(60)),
            "events": [turn(1, 2), turn(2, 20, "review_initial", "claim_review"),
                       turn(3, 30, "semantic_repair"), turn(4, 50, "review_final", "claim_review")],
            "tool_calls": [tool("t1", "submit_grounded_answer", 9),
                           tool("t2", "submit_claim_review", 21, phase="review_initial"),
                           tool("t3", "submit_grounded_answer", 40, phase="semantic_repair"),
                           tool("t4", "submit_claim_review", 51, phase="review_final")],
            "usage": [usage(10), usage(22), usage(41), usage(52)],
            "release": {"outcome": "repaired_and_reviewed", "released_at": at(58),
                        "detail": {"reviews": [first, final]}}}


def _text_of(node) -> str:
    return " ".join(
        " ".join(s.get("items", [])) if s["type"] == "list" else str(s.get("items", ""))
        for s in node["sections"]
    )


def test_each_reviewer_node_shows_only_its_own_round():
    flow = build_flow(_repaired_run())
    first = next(n for n in flow["nodes"] if n["title"] == "Reviewer")
    final = next(n for n in flow["nodes"] if n["title"] == "Reviewer (after repair)")
    assert "first-round reason" in _text_of(first) and "second-round reason" not in _text_of(first)
    assert "second-round reason" in _text_of(final) and "first-round reason" not in _text_of(final)


def test_a_claim_scoped_second_review_says_how_much_it_judged_again():
    run_ = _repaired_run()
    reviews = run_["release"]["detail"]["reviews"]
    reviews[1] = {**reviews[1], "scoped": {"judged_again": 1, "carried": 4}}
    flow = build_flow(run_)
    final = next(n for n in flow["nodes"] if n["title"] == "Reviewer (after repair)")
    result = next(s for s in final["sections"] if s["title"] == "Review result")
    items = dict(result["items"])
    assert items["judged again"] == "1" and items["kept from first review"] == "4"
    # The first round was a whole review: it carries no such line.
    first = next(n for n in flow["nodes"] if n["title"] == "Reviewer")
    assert "judged again" not in dict(next(
        s for s in first["sections"] if s["title"] == "Review result")["items"])


def test_the_repairs_edit_call_is_matched_to_its_draft_like_the_answer_call():
    run_ = _repaired_run()
    run_["tool_calls"][2] = tool("t3", "submit_answer_repair", 40, phase="semantic_repair")
    run_["drafts"] = [{
        "id": "d1", "generation": 3, "outcome": "candidate", "phase": "semantic_repair",
        "payload": {"answer_markdown": "the repaired text"}, "violations": [],
        "created_at": at(40.5),
    }]
    flow = build_flow(run_)
    repair_call = next(n for n in flow["nodes"] if n["title"] == "submit_answer_repair")
    draft_section = next(sec for sec in repair_call["sections"] if sec["title"] == "Answer draft")
    assert dict(draft_section["items"])["generation"] == "3"
    assert any(sec["title"] == "Draft text" and "the repaired text" in sec["body"]
               for sec in repair_call["sections"])


def test_the_result_node_adds_no_time_to_the_timeline():
    """It sits at the moment the run ended. Given the whole run's time as its
    duration it drew a bar from the end of the run to a run-length past it."""
    flow = build_flow(_repaired_run())
    result = next(n for n in flow["nodes"] if n["kind"] == "result")
    assert result["ms"] is None
    assert flow["summary"]["duration_ms"] == 59_000        # the run's time is still reported
    last_end = max(
        datetime.fromisoformat(n["at"]) + timedelta(milliseconds=n["ms"])
        for n in flow["nodes"] if n["at"] and n["ms"] is not None
    )
    assert last_end <= datetime.fromisoformat(result["at"])


def test_the_evidence_ladders_result_is_summarised_ahead_of_its_raw_projection():
    """assess_prediction_standing's projection is several thousand characters and the call
    panel cuts it; the verdict, the mode and every rung's state are what a reader of a run
    looks for first."""
    projection = {"schema_version": "evidence-standing-v1", "verdict": "undetermined",
                  "mode": "indirect", "why_undetermined": "no_direct_measurement",
                  "independent_origins": 0, "missing": ["a comparable measurement"],
                  "rungs": {"measured_here": {"state": "empty"}, "recorded_here": {"state": "found"},
                            "measured_nearby": {"state": "empty"}, "mechanism": {"state": "not_run"}},
                  "lookups": {"chembl_this_molecule": {"state": "found"}, "openfda": {"state": "found"}},
                  "claim_recipes": {"observation_id": "obs_1", "claims": [{"local_ref": "verdict"}] * 3}}
    call = {**tool("t1", "assess_prediction_standing", 3), "observation_ids": ["obs_1"]}
    data = {**BASE, "run": run(), "events": [turn(1, 2)], "tool_calls": [call],
            "observations": {"obs_1": {"id": "obs_1", "kind": "calculation",
                                       "model_projection": projection}}}
    node = next(n for n in build_flow(data)["nodes"] if n["title"] == "assess_prediction_standing")
    titles = [s["title"] for s in node["sections"]]
    assert titles.index("Evidence ladder") < next(i for i, t in enumerate(titles) if t.startswith("Result the model saw"))
    ladder = dict(next(s for s in node["sections"] if s["title"] == "Evidence ladder")["items"])
    assert ladder["verdict"] == "undetermined" and ladder["mode"] == "indirect"
    assert '"measured_here": "empty"' in ladder["rungs"] and '"openfda": "found"' in ladder["sources"]
    assert ladder["claim recipes"] == "3"


def test_an_ordinary_observation_gets_no_ladder_section():
    call = {**tool("t1", "get_analysis_slice", 3), "observation_ids": ["obs_2"]}
    data = {**BASE, "run": run(), "events": [turn(1, 2)], "tool_calls": [call],
            "observations": {"obs_2": {"id": "obs_2", "kind": "prediction", "model_projection": {"x": 1}}}}
    node = next(n for n in build_flow(data)["nodes"] if n["title"] == "get_analysis_slice")
    assert "Evidence ladder" not in [s["title"] for s in node["sections"]]
