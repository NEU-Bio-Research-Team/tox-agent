"""The 17 P0 situations of the agent-layer design, each with a valid case and a misleading one.

docs/plans/agent-layer/design-and-use-cases.md, "Từ 17 tình huống P0 đến kiểm thử":
"Mỗi yêu cầu cần tối thiểu một ca hợp lệ và một ca dễ gây hiểu sai." This file is the
index that holds the product to that sentence. For every requirement it names the tests
that prove the case a reader should be served (``valid``) and the case that is easy to
get wrong (``misleading``) -- both of which are ordinary tests elsewhere in the suite,
run with it. What is checked *here* is that the index is complete and that every test it
names still exists, so a renamed or deleted proof cannot leave a requirement silently
uncovered.

Languages: the lookup and figure-command corpora carry Vietnamese and English questions, and
the short follow-up with a pronoun ("Điểm của nó?") is on purpose *not* answered in code when
the session holds more than one endpoint: it goes to the investigator.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

E2E = "tests/e2e/"
UNIT = "tests/unit/"
INTEGRATION = "tests/integration/"

#: requirement -> {"valid": [...], "misleading": [...]}, each entry "path::test_name".
P0: dict[str, dict[str, list[str]]] = {
    "U01": {
        "valid": [E2E + "test_stored_field_lookup_through_the_product.py::"
                  "test_a_plain_score_question_is_answered_from_the_snapshot_without_a_model"],
        "misleading": [UNIT + "test_lookup_parser.py::test_anything_else_is_left_to_the_investigator"],
    },
    "U02": {
        "valid": [UNIT + "test_lookup_parser.py::"
                  "test_a_score_that_rounds_to_its_threshold_is_shown_with_the_digits_that_differ"],
        "misleading": [UNIT + "test_lookup_parser.py::"
                       "test_a_field_the_snapshot_does_not_hold_is_said_and_not_replaced"],
    },
    "U43": {
        "valid": [E2E + "test_stored_field_lookup_through_the_product.py::"
                  "test_asking_to_draw_gives_a_score_bar_drawn_from_the_stored_numbers"],
        "misleading": [E2E + "test_stored_field_lookup_through_the_product.py::"
                       "test_a_question_that_did_not_ask_to_draw_gets_no_figure",
                       UNIT + "test_p0_extras.py::test_a_bar_is_not_drawn_without_a_threshold"],
    },
    "U07": {
        "valid": [UNIT + "test_explanation_binding.py::"
                  "test_an_explanation_of_the_same_molecule_model_and_target_is_bound"],
        "misleading": [UNIT + "test_explanation_binding.py::"
                       "test_atoms_without_a_known_order_can_be_read_but_not_painted"],
    },
    "U08": {
        "valid": [UNIT + "test_p0_extras.py::test_an_attribution_claim_owes_the_not_causality_limitation"],
        "misleading": [UNIT + "test_explanation_binding.py::"
                       "test_a_map_computed_for_another_molecule_is_a_mismatch_not_a_predictor_error"],
    },
    "U11": {
        "valid": [UNIT + "test_explanation_binding.py::"
                  "test_each_way_a_map_can_belong_to_another_result_is_named"],
        "misleading": [UNIT + "test_explanation_binding.py::"
                       "test_the_same_model_name_on_other_weights_is_not_the_same_explanation"],
    },
    "U13": {
        "valid": [UNIT + "test_six_evidence_states.py::"
                  "test_each_state_gets_its_own_verdict_and_its_own_sentence"],
        "misleading": [UNIT + "test_standing.py::test_a_neighbours_number_never_produces_a_verdict"],
    },
    "U14": {
        "valid": [UNIT + "test_standing.py::test_a_measured_value_on_the_other_side_of_the_cut_defers"],
        "misleading": [UNIT + "test_standing.py::"
                       "test_a_clinical_statement_about_this_molecule_is_context_not_a_verdict"],
    },
    "U15": {
        "valid": [UNIT + "test_standing.py::"
                  "test_direct_measurements_on_both_sides_are_undetermined_with_both_listed"],
        "misleading": [UNIT + "test_standing.py::test_one_experiment_reported_twice_is_one_origin"],
    },
    "U19": {
        "valid": [UNIT + "test_standing.py::"
                  "test_a_different_endpoint_of_a_different_molecule_stands_on_no_rung"],
        "misleading": [UNIT + "test_standing.py::"
                       "test_a_value_of_this_molecule_on_a_different_readout_is_not_a_measurement_of_it"],
    },
    "U25": {
        "valid": [E2E + "test_knowledge_through_the_product.py::"
                  "test_a_principle_is_found_read_and_cited_as_background_for_a_compound_with_no_data"],
        "misleading": [INTEGRATION + "test_knowledge_evidence_relations.py::"
                       "test_a_principle_declared_as_direct_evidence_about_the_subject_is_refused"],
    },
    "U26": {
        "valid": [E2E + "test_knowledge_through_the_product.py::"
                  "test_a_brief_that_meets_the_contract_is_stored_and_drawn"],
        "misleading": [UNIT + "test_knowledge_packs.py::"
                       "test_a_subject_nobody_has_a_record_about_is_an_empty_answer_not_a_similar_one",
                       UNIT + "test_theory_brief.py::"
                       "test_a_measurement_of_the_compound_sends_the_reader_to_the_verdict_not_to_theory"],
    },
    "U31": {
        "valid": [E2E + "test_what_if_through_the_product.py::"
                  "test_two_sources_that_disagree_and_what_each_one_does_to_the_verdict"],
        "misleading": [E2E + "test_what_if_through_the_product.py::"
                       "test_a_ref_the_check_does_not_hold_is_an_answer_not_an_error",
                       UNIT + "test_standing_scenario.py::"
                       "test_the_stored_check_is_never_changed_and_the_scenario_says_it_is_hypothetical"],
    },
    "U37": {
        "valid": [E2E + "test_subject_evidence_through_the_product.py::"
                  "test_a_search_cannot_change_the_subject_or_pass_the_data_scope"],
        "misleading": [E2E + "test_web_lane_through_the_product.py::"
                       "test_a_web_query_that_names_the_structure_is_refused_and_a_method_question_is_not"],
    },
    "U42": {
        "valid": [UNIT + "test_six_evidence_states.py::"
                  "test_a_source_that_was_down_never_says_no_data_exists"],
        "misleading": [UNIT + "test_fallback_facts.py::"
                       "test_each_source_the_check_asked_says_what_became_of_the_question",
                       E2E + "test_source_status_through_the_product.py::"
                       "test_no_notice_is_not_reported_as_nothing_wrong_and_lists_no_claims"],
    },
    "U67": {
        "valid": [UNIT + "test_withheld_message.py::"
                  "test_a_confirmed_fact_carries_the_servers_label_and_not_the_claims_sentence"],
        "misleading": [UNIT + "test_withheld_message.py::"
                       "test_the_message_never_repeats_a_refused_sentence_even_from_an_old_result"],
    },
    "U68": {
        "valid": [UNIT + "test_trusted_conclusion.py::test_a_proposal_alone_is_not_what_the_case_can_say",
                  E2E + "test_progress_feed_hides_drafts.py::test_a_submitted_draft_never_reaches_the_event_feed"],
        "misleading": [UNIT + "test_public_events.py::"
                       "test_the_draft_is_not_in_the_started_event_even_when_it_was_stored_there",
                       UNIT + "test_trusted_conclusion.py::"
                       "test_the_report_reads_the_same_conclusion_as_everything_else"],
    },
}

REQUIRED = {"U01", "U02", "U07", "U08", "U11", "U13", "U14", "U15", "U19", "U25", "U26",
            "U31", "U37", "U42", "U43", "U67", "U68"}


def _defines(path: str, name: str) -> bool:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
               for node in tree.body)


def test_every_p0_requirement_is_indexed():
    assert set(P0) == REQUIRED and len(REQUIRED) == 17


@pytest.mark.parametrize("code", sorted(REQUIRED))
def test_each_requirement_has_a_valid_case_and_a_misleading_one(code):
    assert P0[code]["valid"], f"{code} has no valid case"
    assert P0[code]["misleading"], f"{code} has no case that is easy to get wrong"


@pytest.mark.parametrize("code, kind, ref", [
    (code, kind, ref) for code, cases in sorted(P0.items()) for kind, refs in cases.items() for ref in refs])
def test_every_test_the_index_names_still_exists(code, kind, ref):
    path, _, name = ref.partition("::")
    assert (ROOT / path).is_file(), f"{code} {kind}: {path} is gone"
    assert _defines(path, name), f"{code} {kind}: {path} no longer defines {name}"
