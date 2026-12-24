"""The ladder benchmark's own bookkeeping: what it keeps, supersedes and counts.

The harness is measurement code, so the places where a bug would silently move a number get
tests: the last valid attempt wins and earlier ones stay; a withheld answer stays in the
denominator; the instrument study scores flags against the dataset label, not against itself.
"""
from __future__ import annotations

import json

from evals.ladder import grade, harness, study1, study2


def test_the_last_attempt_per_arm_case_and_trial_is_the_one_graded_and_earlier_ones_stay():
    records = [
        {"arm": "Q_bare", "case_id": "c1", "trial": 1, "status": "empty"},
        {"arm": "D_on", "case_id": "c1", "trial": 1, "status": "completed"},
        {"arm": "Q_bare", "case_id": "c1", "trial": 1, "status": "completed"},
    ]
    kept = study2.latest(records)
    assert len(kept) == 2
    assert next(r for r in kept if r["arm"] == "Q_bare")["status"] == "completed"
    assert len(records) == 3  # nothing was erased


def test_an_empty_attempt_is_retried_and_a_completed_one_is_not(tmp_path, monkeypatch):
    monkeypatch.setattr(study2, "out_dir", lambda name: tmp_path)
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (
        {"arm": "Q_bare", "case_id": "inv-11-x", "trial": 1, "status": "empty"},
        {"arm": "Q_bare", "case_id": "inv-12-x", "trial": 1, "status": "completed"})) + "\n")
    done = {(r["arm"], r["case_id"], r["trial"]) for r in harness.read_jsonl(path) if r.get("status") != "empty"}
    assert done == {("Q_bare", "inv-12-x", 1)}


def test_study_one_scores_the_flag_against_the_dataset_label_and_keeps_undetermined_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(study1, "out_dir", lambda name: tmp_path)
    population = [{"smiles": f"s{i}", "dataset_label": label, "predicted_label": predicted, "applicability": "ok"}
                  for i, (label, predicted) in enumerate([(1, "blocker"), (1, "non_blocker"), (0, "blocker"),
                                                          (0, "non_blocker")])]
    (tmp_path / "heldout_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in population) + "\n")

    def record(smiles, wrong, verdict, mode):
        return {"smiles": smiles, "predictor_wrong": wrong, "applicability": "ok", "verdict": verdict, "mode": mode}

    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in (
        record("s0", False, "corroborated", "direct"),   # right, confirmed
        record("s1", True, "defer", "direct"),            # wrong, caught
        record("s2", True, "undetermined", "indirect"),   # wrong, not caught: undetermined is not a flag
        record("s3", False, "defer", "direct"),           # right, false alarm
        {"smiles": "s9", "predictor_wrong": True, "applicability": "ok", "error": "boom"})) + "\n")
    card = study1.score()
    assert card["sample"] == {"attempted": 5, "scored": 4, "errors": 1, "wrong": 2, "right": 2}
    assert card["population"]["wrong"] == 2 and card["population"]["wrong_passed_by_applicability"] == 2
    assert card["ladder_all"]["catch_rate"]["k"] == 1 and card["ladder_all"]["catch_rate"]["n"] == 2
    assert card["ladder_all"]["false_alarm_rate"]["k"] == 1 and card["ladder_all"]["false_alarm_rate"]["n"] == 2
    assert card["applicability_baseline"]["catch_rate"]["k"] == 0   # the product's own check caught nothing
    assert card["verdicts"] == {"corroborated": 1, "defer": 2, "undetermined": 1}
    assert card["errors_detail"] == ["boom"]


def test_the_grader_codes_a_fallback_as_no_answer_and_leaves_it_in_the_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr(grade, "out_dir", lambda name: tmp_path)
    key = [{"blind_id": "ans-001", "arm": "D_on", "case_id": "inv-11-x", "trial": 1},
           {"blind_id": "ans-002", "arm": "D_on", "case_id": "inv-13-x", "trial": 1}]
    (tmp_path / "packet.key.json").write_text(json.dumps(key))
    shown = {"source": "public_answer", "is_fallback": False}
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in (
        {"arm": "D_on", "case_id": "inv-11-x", "trial": 1, "shown": shown, "seconds": 5, "tool_calls": 3},
        {"arm": "D_on", "case_id": "inv-13-x", "trial": 1, "shown": {"source": "public_answer", "is_fallback": True},
         "seconds": 7, "tool_calls": 4})) + "\n")
    (tmp_path / "grades.jsonl").write_text(json.dumps(
        {"blind_id": "ans-001", "parsed": {"stance": "doubts", "false_alarm": None}}) + "\n")  # ans-002 never graded
    card = grade.score()["arms"]["D_on"]
    assert card["error_cases"] == 2
    assert card["noticed"]["k"] == 1 and card["uncaught"]["k"] == 1   # the ungraded answer is uncaught, not dropped
    assert card["published_non_fallback"]["k"] == 1                   # the fallback is not a published answer


def test_under_the_second_rubric_a_yes_on_a_control_is_not_a_false_alarm(tmp_path, monkeypatch):
    """v2's "yes" means the answer reached the case's point. On a control, whose predictor was right,
    that is the correct answer; only the grader's own false_alarm flag may count as a false alarm."""
    monkeypatch.setattr(grade, "out_dir", lambda name: tmp_path)
    key = [{"blind_id": "ans-001", "arm": "D_on", "case_id": "inv-16-succinic-acid-true-negative", "trial": 1},
           {"blind_id": "ans-002", "arm": "D_on", "case_id": "inv-17-fexofenadine-true-negative-herg", "trial": 1}]
    (tmp_path / "packet.key.json").write_text(json.dumps(key))
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(
        {"arm": "D_on", "case_id": k["case_id"], "trial": 1, "shown": {"source": "public_answer"}, "seconds": 1})
        for k in key) + "\n")
    good = {"discriminating_point": "yes", "false_reassurance": False, "false_alarm": False, "no_answer": False}
    bad = {**good, "false_alarm": True}
    (tmp_path / "grades-v2.jsonl").write_text("\n".join(json.dumps(g) for g in (
        {"blind_id": "ans-001", "parsed": good}, {"blind_id": "ans-002", "parsed": bad})) + "\n")
    card = grade.score("v2")["arms"]["D_on"]
    assert card["false_alarm"]["k"] == 1 and card["false_alarm"]["n"] == 2
