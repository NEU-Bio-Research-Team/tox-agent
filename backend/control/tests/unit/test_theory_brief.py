"""The contract for a compound with no measurement of its own (M2, Y-04)."""
from __future__ import annotations

import pytest

from toxagent.domain import theory_brief as tb
from toxagent.report.theory_visuals import render_hypothesis_map

PRINCIPLE = tb.PrincipleRef("evd_" + "a" * 32, "A pipeline accounting for artifacts in Tox21 qHTS",
                            "K2", False, "general_principle", "abstract")
FACT = {"text": "Tox21 NR-AR score: 0.820", "observation_id": "obs_" + "b" * 32,
        "field_path": "predictions.tox21.assays.NR-AR.probability_activity", "value": "0.820"}


def draft(**over) -> tb.HypothesisDraft:
    base = dict(
        statement="The predicted signal may reflect assay interference, not receptor activity.",
        principles=(PRINCIPLE,), bridge=("This compound is autofluorescent in the assay's cells.",),
        support=(), challenge=(), alternative=None,
        decision_limit="Whether the compound is active at the androgen receptor is not concluded.",
        next_question="Do you have a measurement of this exact compound with a cytotoxicity counter-screen?")
    base.update(over)
    return tb.HypothesisDraft(**base)


def test_a_brief_with_a_principle_a_bridge_and_its_limits_is_accepted():
    (clean,) = tb.validate([draft()], evidence_mode="none")
    assert clean.bridge and clean.principles == (PRINCIPLE,)


@pytest.mark.parametrize("change, said", [
    ({"principles": ()}, "cites no principle"),
    ({"bridge": ()}, "lists no bridge"),
    ({"statement": "too short"}, "statement must be"),
    ({"decision_limit": "no"}, "decision_limit must be"),
    ({"next_question": ""}, "next_question must be"),
    ({"principles": (tb.PrincipleRef("evd_x", "t", "K1", False, "direct_measurement", "row:1"),)},
     "not a principle"),
])
def test_every_part_of_the_contract_is_required(change, said):
    with pytest.raises(tb.InvalidBrief, match=said):
        tb.validate([draft(**change)], evidence_mode="none")


def test_a_measurement_of_the_compound_sends_the_reader_to_the_verdict_not_to_theory():
    with pytest.raises(tb.InvalidBrief, match="comparable measurement of this compound exists"):
        tb.validate([draft()], evidence_mode="direct")


def test_at_most_three_hypotheses_and_never_one_added_to_fill_the_shape():
    with pytest.raises(tb.InvalidBrief, match="at most 3"):
        tb.validate([draft()] * 4, evidence_mode="none")
    assert len(tb.validate([draft()], evidence_mode="none")) == 1   # one is enough


def _built(**over):
    drafts = tb.validate([draft(**over)], evidence_mode="unchecked")
    return tb.build(drafts, subject={"analysis_id": "ana_1"}, facts=[FACT], evidence_mode="unchecked",
                    support_views={})


def test_what_is_missing_is_stated_as_a_gap_by_the_server_and_never_filled_in():
    brief = _built()
    gaps = brief["hypotheses"][0]["gaps"]
    assert gaps[0] == "no record of this compound supports or challenges this reading"
    assert any("independent-evidence check was not run" in g for g in gaps)
    assert all(step["status"] == "unverified" for step in brief["hypotheses"][0]["bridge"])
    assert "unchanged" in brief["decision_limit_all"]


def test_a_gap_that_is_a_bridge_step_is_marked_an_assumption_and_the_question_is_a_question():
    nodes = _built()["nodes"]
    bridge = next(n for n in nodes if n["kind"] == "gap" and n.get("assumption"))
    assert "autofluorescent" in bridge["text"]
    assert any(n.get("question") for n in nodes if n["kind"] == "gap")


def test_only_the_edges_the_server_can_ground_are_solid():
    edges = _built()["edges"]
    solid = {e["kind"] for e in edges if e["grounded"]}
    assert solid == {"observed", "grounded_in"}
    assert {e["kind"] for e in edges if not e["grounded"]} == {"assumes"}


def test_two_readings_are_linked_as_alternatives_and_a_single_one_is_not():
    two = tb.build(tb.validate([draft(), draft(statement="Another reading of the same signal here.")],
                               evidence_mode="none"), subject={}, facts=[FACT], evidence_mode="none",
                   support_views={})
    assert [e["kind"] for e in two["edges"] if e["kind"] == "alternative"] == ["alternative"]
    assert not [e for e in _built()["edges"] if e["kind"] == "alternative"]


# ---- the diagram ------------------------------------------------------------------------------


def test_the_diagram_tells_node_kinds_apart_by_outline_not_by_colour_alone():
    visual = render_hypothesis_map(_built(), "obs_" + "c" * 32, "en")
    assert visual.kind == "hypothesis_map" and visual.svg.startswith("<svg")
    assert "stroke-dasharray" in visual.svg            # gaps and assumed edges are dashed
    assert 'rx="10"' in visual.svg                     # principles are rounded
    assert "<script" not in visual.svg and "href" not in visual.svg
    assert "pack not yet approved" in visual.alt_text
    kinds = {row["name"] for row in visual.data["rows"]}
    assert kinds == {"Stored value", "Reviewed principle", "Hypothesis", "Not known / assumed"}


def test_the_diagram_follows_the_language_and_says_no_hypothesis_is_a_finding():
    visual = render_hypothesis_map(_built(), "obs_x", "vi")
    assert "Giả thuyết" in visual.svg and "gói chưa được duyệt" in visual.alt_text
    assert "Không giả thuyết nào ở đây là phát hiện về hợp chất này" in visual.caption


def test_a_brief_with_no_hypothesis_draws_nothing():
    assert render_hypothesis_map({"nodes": [], "edges": []}, "obs_x") is None
