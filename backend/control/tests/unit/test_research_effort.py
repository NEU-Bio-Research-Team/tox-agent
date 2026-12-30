"""Routing and limit contracts for the adaptive literature path."""
from __future__ import annotations

import unicodedata

import pytest
from toxagent.application.conversation.intent_router import RouteRequest, route
from toxagent.application.investigation import effort
from toxagent.application.investigation import investigation_router as router
from toxagent.application.runs.budget import budget_matrix, effective_run_budget
from toxagent.domain.run import Intent
from toxagent.harness.context import SessionCheckpoint, build_system_prompt
from toxagent.harness.prompt_budget import estimate_tokens, render_tool_schemas
from toxagent.platform.config import PolicySettings, RuntimeSettings
from toxagent.research.query_plan import topic_query
from toxagent.tools.bootstrap import build_registry
from toxagent.tools.registry import PROFILES

from tests.support.research import FullTextStubProvider


@pytest.mark.parametrize("text", [
    "Nghiên cứu xem có chất nào dễ bị nhầm thành xyanua không",
    "Có hợp chất nào thường bị nhầm với X-17?",
    "What substances can be mistaken for compound X?",
    "Which chemicals can be confused with compound Y?",
])
def test_missing_scope_does_not_trigger_three_searches_or_ask_for_a_structure(text):
    decision = route(RouteRequest(text=unicodedata.normalize("NFD", text), language="vi"))
    assert not decision.calls_a_runtime
    assert decision.clarification.code == "research_scope_missing"
    assert decision.decision.required_context == ("research_scope",)
    assert "xét nghiệm" in decision.clarification.question
    assert "SMILES" not in decision.clarification.question


@pytest.mark.parametrize("text", [
    "Nghiên cứu xem có chất nào dễ bị nhầm thành X trong xét nghiệm không",
    "Chất nào có thể bị nhầm với X do tên gọi?",
    "Chất nào bị nhầm với X trong xét nghiệm",
    "So sánh các kết quả từ nhiều nguồn về hERG",
    "Systematic review of QSAR validation",
    "What can be mistaken for compound X in a lab test?",
    "Which substances are confused with X in all three contexts?",
    "What is Tox21?", "hERG là gì?",
])
def test_explicit_scope_and_short_definitions_do_not_get_a_spurious_clarification(text):
    assert route(RouteRequest(text=text)).intent is Intent.DECISION_SUPPORT


def test_explicit_safety_and_subject_rules_still_win():
    assert route(RouteRequest(
        text="Chẩn đoán giúp tôi chất nào bị nhầm với X?",
    )).intent is Intent.OUT_OF_SCOPE
    assert route(RouteRequest(
        text="Nghiên cứu có chất nào bị nhầm thành X?", molecule_smiles="CCO",
    )).needs_snapshot_first


def test_literature_comparison_is_not_a_comparison_of_session_candidates():
    text = "Compare studies of two scoring methods."
    decision = router.classify(question=text, has_subject=False, candidate_count=0)
    assert decision.route == router.INVESTIGATE
    assert not decision.clarification
    for question in (text, "So sánh dự đoán với các bài báo", "Compare the papers on this score"):
        bound = router.classify(question=question, has_subject=True, candidate_count=1)
        assert bound.route == router.INVESTIGATE and not bound.clarification
        budget = effective_run_budget("decision_support", PolicySettings(), RuntimeSettings()).to_dict()
        assert effort.for_question(budget, question, subjectless=False)["research_effort"] == "deep"
    batch = router.classify(question="Compare the two candidates", has_subject=True, candidate_count=2)
    assert batch.route == router.COMPARE_BATCH


def test_the_reduced_profile_and_repair_do_not_name_or_grant_the_full_roster():
    profile = router.profile_for(router.INVESTIGATE, subjectless=True)
    tools = PROFILES[profile]
    assert tools < PROFILES[router.FULL_PROFILE]
    assert tools == {"get_evidence_record", "read_evidence_text", "search_knowledge",
                     "search_toxicology_evidence", "submit_grounded_answer"}
    assert PROFILES[router.repair_profile_for(profile)] == {
        "get_evidence_record", "read_evidence_text", "submit_answer_repair"}
    prompt = build_system_prompt(
        capability_profile=profile, checkpoint=SessionCheckpoint(), pinned=[], recent_messages=[],
        available_tools=tuple(tools), subjectless=True, scientific_case="the goal",
        language="vi", effort="focused",
    )
    assert "Vietnamese" in prompt and "the goal" in prompt
    assert not [name for name in PROFILES[router.FULL_PROFILE] - tools if name in prompt]


@pytest.mark.parametrize("question,level,searches,steps", [
    ("What does Tox21 measure?", "focused", 2, 8),
    ("Tìm tài liệu về ý nghĩa điểm mô hình", "standard", 4, 14),
    ("Nghiên cứu chuyên sâu về sai lệch dự đoán", "deep", 6, 26),
    ("Compare published evidence from different groups", "deep", 6, 26),
    ("Do not do deep research, answer briefly", "focused", 2, 8),
])
def test_request_effort_is_not_the_presence_of_one_research_word(
    monkeypatch, question, level, searches, steps,
):
    monkeypatch.delenv("TOXAGENT_RUN_BUDGET_PRESET", raising=False)
    policy, runtime = PolicySettings(), RuntimeSettings()
    base = effective_run_budget("decision_support", policy, runtime).to_dict()
    budget = effort.for_question(base, question, subjectless=True)
    assert budget["research_effort"] == level
    assert budget["max_searches"] == searches and budget["requested_step_cap"] == steps
    assert budget["turn_deadline_s"] <= runtime.turn_deadline_s
    assert budget["max_tool_calls"] <= policy.max_tool_calls_per_run
    matrix = budget_matrix(policy, runtime)["decision_support"]["adaptive_limits"]
    assert matrix["literature"][level].items() <= budget.items()
    assert effort.step_cap(32, budget, phase="review_final", read=False) == 3
    assert effort.step_cap(32, budget, phase="semantic_repair", read=False) == 4


def test_deep_never_widens_a_study_preset_or_an_operator_limit(monkeypatch):
    monkeypatch.setenv("TOXAGENT_RUN_BUDGET_PRESET", "investigator-pilot-v2")
    base = effective_run_budget("decision_support", PolicySettings.from_env(),
                                RuntimeSettings(max_steps_research=5)).to_dict()
    for subjectless in (False, True):
        budget = effort.for_question(base, "Systematic review", subjectless=subjectless)
        assert budget["max_searches"] == 3 and budget["max_evidence_reads"] == 8
        assert budget["requested_step_cap"] == 5
        assert budget["max_tool_calls"] == 20 and budget["reserved_submission_slots"] == 6
        assert effort.step_cap(2, budget, phase="investigator", read=False) == 2
    focused = effort.for_question(base, "What is Tox21?", subjectless=True)
    assert focused["max_tool_calls"] - focused["reserved_submission_slots"] == 8
    short = effort.for_question({**base, "turn_deadline_s": 15}, "Systematic review", subjectless=True)
    assert short["repair_deadline_s"] == short["turn_deadline_s"] == 15


def test_literature_schemas_are_a_small_projection_not_another_validation_contract():
    from jsonschema import Draft202012Validator

    registry = build_registry(None, None, None, research_provider=FullTextStubProvider())
    profile = router.LITERATURE_PROFILE
    before = registry.schema_hash(router.FULL_PROFILE)
    descriptors = registry.descriptors(profile)
    assert len(descriptors) == 5 and estimate_tokens(render_tool_schemas(descriptors)) < 3200
    on_wire = {d["name"]: d["inputSchema"] for d in descriptors}
    assert on_wire == {t.name: t.json_schema() for t in registry.visible_for(profile)}
    assert "analysis_id" not in on_wire["search_toxicology_evidence"]["properties"]
    draft = on_wire["submit_grounded_answer"]
    assert "development_posture" not in draft["properties"]
    assert {"claims", "answer_markdown", "stop", "evidence_relations"} <= set(draft["properties"])
    claim = draft["$defs"]["ClaimCandidateV2Spans"]["properties"]
    assert "evidence_spans" in claim and "field_path" not in claim
    assert registry.schema_hash(router.FULL_PROFILE) == before
    assert "development_posture" in registry.get("submit_grounded_answer").json_schema()["properties"]
    repair = registry.descriptors(router.LITERATURE_REPAIR_PROFILE)
    assert len(repair) == 3 and estimate_tokens(render_tool_schemas(repair)) < 2000
    for tool in [*descriptors, *repair]:
        Draft202012Validator.check_schema(tool["inputSchema"])


def test_second_query_keeps_the_leading_concept_without_requiring_every_qualifier():
    assert topic_query("QSAR model validation different methods limitations") == (
        "TITLE_ABS:(QSAR AND (model OR validation OR different OR methods OR limitations)) sort_cited:y"
    )
    assert topic_query("short topic") is None
    assert topic_query("TITLE_ABS:(QSAR OR modelling) AND validation") is None
