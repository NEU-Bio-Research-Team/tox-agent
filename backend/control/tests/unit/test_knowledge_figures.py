"""A figure named in a question is looked up inside its paper, not ranked by caption text (PR I).

Facts about which papers hold which figures are read from the shipped K4 pack.
"""
from __future__ import annotations

import pytest

from toxagent.knowledge import load_served
from toxagent.knowledge.figures import FigureRef, caption_passage_id, label_key, lookup, parse

PACKS = load_served()
K4 = next(p for p in PACKS if p.manifest.pack_id == "K4")


@pytest.mark.parametrize("query,kind,number,panel", [
    ("Hình 2 của PMID 26811972", "figure", "2", None),
    ("Figure 2 of PMID:26811972", "figure", "2", None),
    ("fig. 2 pmid 26811972", "figure", "2", None),
    ("Fig 4b in PMC4777217", "figure", "4", "b"),
    ("Bảng 1 của PMID 25012808", "table", "1", None),
    ("Table 1, PMID 25012808", "table", "1", None),
])
def test_the_reference_is_read_out_of_the_question(query, kind, number, panel):
    ref = parse(query)
    assert (ref.kind, ref.number, ref.panel) == (kind, number, panel)


def test_the_work_is_read_from_a_pmid_a_pmcid_or_a_doi():
    assert parse("Figure 2 PMID 26811972").pmid == "26811972"
    assert parse("Figure 2 of pmc4777217").pmcid == "PMC4777217"
    assert parse("Figure 2 of 10.1038/ncomms10425.").doi == "10.1038/ncomms10425"
    assert parse("Figure 2").names_a_work is False


@pytest.mark.parametrize("query", [
    "what does the figure show", "figure of merit for QSAR", "tables of contents", "hERG IC50 in figure",
    "Table of results", "PMID 26811972"])
def test_a_question_that_names_no_numbered_figure_is_not_a_reference(query):
    assert parse(query) is None


def test_the_labels_of_the_pack_become_keys_and_a_structure_drawing_has_none():
    assert {label_key(a.label) for a in K4.assets if a.label.startswith(("Fig", "Table"))} >= {
        ("figure", "1"), ("figure", "2"), ("table", "1")}
    assert label_key("Fig. 2") == label_key("Figure 2") == label_key("Fig 2") == ("figure", "2")
    assert label_key("Caffeine structure") is None and label_key("Figure (denied)") is None


def test_figure_2_of_a_named_paper_is_that_papers_figure_2_and_nothing_else():
    found = lookup(PACKS, parse("Hình 2 của PMID 26811972"))
    assert found.status == "found"
    ((pack, asset),) = found.matches
    assert asset.asset_ref == "K4:PMID26811972:f2" and pack.manifest.pack_id == "K4"
    assert caption_passage_id(asset) in {p.passage_id for p in pack.passages}


def test_a_label_that_two_papers_share_is_ambiguous_until_the_question_names_one():
    found = lookup(PACKS, parse("Figure 1"))
    assert found.status == "ambiguous" and "name the paper" in found.reason
    assert len({a.source_ref for _, a in found.matches}) > 1
    assert lookup(PACKS, parse("Figure 1 of PMID 25012808")).status == "found"


def test_a_figure_the_paper_does_not_have_is_not_found_and_not_replaced_by_a_similar_one():
    absent = lookup(PACKS, parse("Figure 9 of PMID 26811972"))
    assert absent.status == "not_found" and absent.matches == ()
    assert lookup(PACKS, parse("Figure 2 of PMID 99999999")).status == "not_found"


def test_a_table_is_not_a_figure_with_the_same_number():
    found = lookup(PACKS, parse("Table 1 of PMID 25012808"))
    assert [a.asset_ref for _, a in found.matches] == ["K4:PMID25012808:t1"]


def test_a_panel_is_not_invented_when_the_pack_holds_the_whole_figure():
    found = lookup(PACKS, parse("Figure 2b of PMID 26811972"))
    assert found.status == "found" and found.panel_not_held is True
    assert lookup(PACKS, parse("Figure 2 of PMID 26811972")).panel_not_held is False


def test_a_served_deployment_never_finds_a_figure_that_exists_only_to_be_refused():
    assert all("fixture" not in a.asset_ref for _, a in lookup(PACKS, parse("Figure 1")).matches)
    assert FigureRef("figure", "1").names_a_work is False


@pytest.mark.parametrize("query", [
    "Mô hình 2 dự đoán độc tính thế nào?", "Mô hình 2 dự đoán gì theo PMID 26811972?",
    "mo hinh 1 va mo hinh 2 khac nhau the nao"])
def test_the_vietnamese_word_for_a_model_is_not_a_figure(query):
    assert parse(query) is None


def test_a_label_alone_that_two_papers_share_does_not_take_the_question_over():
    from toxagent.tools.definitions.knowledge import _figure_lookup
    from toxagent.knowledge import Purpose

    bare = _figure_lookup(PACKS, Purpose.PRINCIPLE, "what does Figure 1 show about the screen")
    assert bare.outcome.status == "ambiguous" and bare.handled is False
    named = _figure_lookup(PACKS, Purpose.PRINCIPLE, "Figure 1 of PMID 25012808")
    assert named.handled is True
    absent = _figure_lookup(PACKS, Purpose.PRINCIPLE, "Figure 9 of PMID 26811972")
    assert absent.outcome.status == "not_found" and absent.handled is True
