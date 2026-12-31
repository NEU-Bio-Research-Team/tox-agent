"""The figures the server draws for an answer from the independent-evidence check.

Pure code: the payloads are the ones ``domain.standing`` produces, so a change to
the ladder's shape fails here rather than in a browser. Each test names one way a
figure could mislead a reader and shows the drawing refusing it.
"""
from __future__ import annotations

import asyncio
import re

import pytest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from xml.etree import ElementTree

from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.standing import Predicted, Record, Rung, SearchState, assess
from toxagent.domain.standing import SCHEMA_VERSION as DOMAIN_STANDING_SCHEMA
from toxagent.report.answer_visuals import (
    _WORDS,
    KIND_LADDER,
    KIND_NEIGHBOURS,
    KIND_STRIP,
    STANDING_SCHEMA,
    compose_answer_visuals,
    compose_standing_visuals,
    _reference_table,
    compose_summary,
    standing_observation,
    strip_data,
)

NS = "{http://www.w3.org/2000/svg}"
BLOCKER = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")
FOUND, EMPTY, UNAVAILABLE = SearchState.FOUND, SearchState.EMPTY, SearchState.UNAVAILABLE


def here(ref, number, unit="uM", comparator="="):
    return Record(ref=ref, same_molecule=True, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, unit, comparator=comparator),
                  origin=ref)


def nearby(ref, number, similarity=0.8, unit="uM", comparator="=", smiles=None):
    return Record(ref=ref, same_molecule=False, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, unit, comparator=comparator),
                  origin=ref, similarity=similarity, molecule=f"CHEMBL{ref}", smiles=smiles)


def statement(ref):
    return Record(ref=ref, same_molecule=True, comparability=Comparability.DIFFERENT,
                  constraint=NumericConstraint.not_assessed())


def payload(records, *, searched=None, probability=0.83):
    result = assess(BLOCKER, records, searched=searched)
    return {**result.to_dict(), "analysis_id": "ana_x",
            "predictor": {"label": "blocker", "probability_blocker": probability,
                          "model_id": "herg-test"}}


def visuals(records, **kw):
    return {v.kind: v for v in compose_standing_visuals(payload(records, **kw), "obs_x")}


def elements(svg: str, tag: str):
    return [e for e in ElementTree.fromstring(svg).iter() if e.tag == f"{NS}{tag}"]


def all_text(svg: str) -> str:
    return " ".join("".join(e.itertext()) for e in elements(svg, "text"))


# ── the ladder diagram ────────────────────────────────────────────────────────

def test_the_ladder_diagram_names_the_verdict_and_all_four_rungs():
    svg = visuals([here("a", "50")])[KIND_LADDER].svg
    text = all_text(svg)
    assert "defer" in text.lower()
    for label in ("measured for this molecule", "recorded about this molecule",
                  "measured for similar molecules", "mechanism"):
        assert label in text.lower()


def test_a_source_that_could_not_be_asked_does_not_look_like_one_that_was_empty():
    """Ladder rule 3: unavailable and empty mean opposite things afterwards."""
    searched = {Rung.MEASURED_HERE: UNAVAILABLE, Rung.RECORDED_HERE: EMPTY,
                Rung.MEASURED_NEARBY: EMPTY, Rung.MECHANISM: SearchState.NOT_RUN}
    text = all_text(visuals([], searched=searched)[KIND_LADDER].svg).lower()
    assert "could not be asked" in text
    assert "searched, nothing usable" in text
    assert "not run" in text


def test_an_undetermined_verdict_says_why():
    text = all_text(visuals([nearby("n", "5")])[KIND_LADDER].svg).lower()
    assert "undetermined" in text
    assert "no comparable measurement of this molecule" in text


# ── the strip ─────────────────────────────────────────────────────────────────

def test_values_sit_on_a_log_axis_in_the_order_of_their_size():
    svg = visuals([here("a", "0.2"), here("b", "50")])[KIND_STRIP].svg
    marks = [e for e in elements(svg, "circle") if e.get("class") == "this-molecule"]
    assert len(marks) == 2
    by_value = sorted(marks, key=lambda e: float(e.get("cx")))
    assert "0.2" in "".join(by_value[0].itertext())
    assert "50" in "".join(by_value[1].itertext())


def test_a_bound_is_drawn_as_a_triangle_not_as_a_point():
    svg = visuals([here("a", "30", comparator=">"), here("b", "2")])[KIND_STRIP].svg
    assert len(elements(svg, "polygon")) >= 1
    assert any(e.get("class") == "this-molecule-bound" for e in elements(svg, "polygon"))


def test_the_cutoff_is_drawn_where_the_declared_value_is():
    svg = visuals([here("a", "50")])[KIND_STRIP].svg
    cut = next(e for e in elements(svg, "line") if e.get("class") == "cutoff")
    assert cut.get("x1") == cut.get("x2")
    assert "10 µM" in all_text(svg)


def test_other_molecules_are_labelled_as_other_molecules():
    text = all_text(visuals([here("a", "1"), nearby("n", "40", 0.82)])[KIND_STRIP].svg).lower()
    assert "this molecule" in text and "similar molecules" in text


def test_a_neighbour_marker_is_hollow_and_this_molecules_is_not():
    svg = visuals([here("a", "1"), nearby("n", "40", 0.82)])[KIND_STRIP].svg
    mine = next(e for e in elements(svg, "circle") if e.get("class") == "this-molecule")
    other = next(e for e in elements(svg, "circle") if e.get("class") == "other-molecule")
    assert mine.get("fill") != "#ffffff" and other.get("fill") == "#ffffff"


def test_no_strip_is_drawn_when_there_is_no_number_to_draw():
    drawn = visuals([statement("label")])
    assert KIND_STRIP not in drawn and KIND_LADDER in drawn


def test_a_value_in_an_unknown_unit_is_left_out_and_the_caption_says_so():
    drawn = visuals([here("a", "5"), nearby("n", "40")])[KIND_STRIP]
    broken = payload([here("a", "5")])
    broken["rungs"]["measured_nearby"] = {"state": "found", "findings": [
        {"ref": "x", "side": "active", "relation": "=", "value": 3.0, "written": "3",
         "unit": "furlongs", "similarity": 0.9, "molecule": "CHEMBLx"}]}
    result = {v.kind: v for v in compose_standing_visuals(broken, "obs_x")}[KIND_STRIP]
    assert "1 value" in result.caption and "not drawn" in result.caption
    assert drawn.caption != result.caption


# ── what a figure must never do ───────────────────────────────────────────────

def test_no_figure_uses_the_toxic_safe_colours():
    for visual in compose_standing_visuals(payload([here("a", "1"), nearby("n", "40")]), "obs_x"):
        assert not re.search(r"#d73027|#1a9850", visual.svg, re.IGNORECASE)


def test_text_from_a_source_cannot_inject_markup():
    p = payload([here("a", "5")])
    p["rungs"]["measured_here"]["findings"][0]["written"] = "<script>alert(1)</script>"
    visual = {v.kind: v for v in compose_standing_visuals(p, "obs_x")}[KIND_STRIP]
    assert "<script" not in visual.svg
    assert elements(visual.svg, "script") == []


def test_a_drawing_is_identical_every_time_and_names_what_it_was_drawn_from():
    one = compose_standing_visuals(payload([here("a", "5")]), "obs_x")
    two = compose_standing_visuals(payload([here("a", "5")]), "obs_x")
    assert [v.visual_id for v in one] == [v.visual_id for v in two]
    assert all(v.observation_id == "obs_x" and v.content_sha256 for v in one)


def test_every_figure_has_alt_text_that_states_the_facts_not_the_colours():
    for visual in visuals([here("a", "50"), nearby("n", "4", 0.9)]).values():
        assert len(visual.alt_text) > 40
        assert not re.search(r"\b(red|green)\b", visual.alt_text, re.IGNORECASE)
    strip = visuals([here("a", "50")])[KIND_STRIP]
    assert "50" in strip.alt_text and "10 µM" in strip.alt_text


# ── choosing the observation ──────────────────────────────────────────────────

def _obs(oid, minutes, schema=STANDING_SCHEMA):
    base = datetime(2026, 12, 28, tzinfo=timezone.utc)
    return SimpleNamespace(id=oid, schema_version=schema, created_at=base + timedelta(minutes=minutes))


def test_the_observation_the_answer_cites_wins_over_a_later_one():
    chosen = standing_observation([_obs("o1", 1), _obs("o2", 5)], frozenset({"o1"}))
    assert chosen.id == "o1"


def test_without_a_citation_the_latest_check_of_the_run_is_used():
    assert standing_observation([_obs("o1", 1), _obs("o2", 5)], frozenset()).id == "o2"


def test_a_run_that_never_ran_the_check_has_no_figure():
    assert standing_observation([_obs("o1", 1, schema="other")], frozenset({"o1"})) is None


# ── language and drift ────────────────────────────────────────────────────────

def test_the_schema_this_module_reads_is_the_one_the_ladder_writes():
    assert STANDING_SCHEMA == DOMAIN_STANDING_SCHEMA


def test_both_languages_say_the_same_things_with_the_same_blanks():
    """A key missing from one table, or a blank one table fills and the other does not, would
    be a KeyError at the moment a reader of that language opens an answer."""
    assert set(_WORDS["en"]) == set(_WORDS["vi"])
    blank = re.compile(r"{(\w+)}")
    for key in _WORDS["en"]:
        assert set(blank.findall(_WORDS["en"][key])) == set(blank.findall(_WORDS["vi"][key])), key


def test_a_vietnamese_session_gets_vietnamese_figures_with_the_same_structure():
    records = [here("a", "50"), nearby("n", "4", 0.9)]
    en = {v.kind: v for v in compose_standing_visuals(payload(records), "obs_x", "en")}
    vi = {v.kind: v for v in compose_standing_visuals(payload(records), "obs_x", "vi")}
    assert set(en) == set(vi)
    text = all_text(vi[KIND_STRIP].svg)
    assert "Chính phân tử này" in text and "Phân tử tương tự" in text
    assert "50 uM" in text and "10 µM" in text
    assert "đi ngược dự đoán" in all_text(vi[KIND_LADDER].svg)
    assert len(elements(vi[KIND_STRIP].svg, "circle")) == len(elements(en[KIND_STRIP].svg, "circle"))
    assert vi[KIND_STRIP].alt_text != en[KIND_STRIP].alt_text


def test_an_unknown_language_falls_back_to_english_rather_than_failing():
    drawn = compose_standing_visuals(payload([here("a", "50")]), "obs_x", "fr")
    assert drawn and "This molecule" in all_text(drawn[-1].svg)


# ── the neighbour panel ───────────────────────────────────────────────────────

DRAWN = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:rdkit="http://www.rdkit.org/xml" '
         'width="300px" height="200px" viewBox="0 0 300 200">'
         '<rect style="fill:#FFFFFF;stroke:none" width="300" height="200" x="0" y="0"/>'
         '<path d="M 10,10 L 90,90" style="fill:none;stroke:#000000;stroke-width:2px"/></svg>')


def panel(records, *, drawer=None, query="CCO", language="en"):
    calls: list[str] = []

    async def depict(smiles):
        calls.append(smiles)
        return drawer(smiles) if drawer else DRAWN

    drawn = asyncio.run(compose_answer_visuals(
        payload(records), "obs_x", language, query_smiles=query, depict=depict))
    return {v.kind: v for v in drawn}.get(KIND_NEIGHBOURS), calls


def three_neighbours():
    return [nearby("1", "4", 0.91, smiles="CCN"), nearby("2", "60", 0.84, smiles="CCCN"),
            nearby("3", "0.4", 0.77, comparator="<", smiles="CCCCN")]


def test_each_neighbour_is_drawn_beside_the_molecule_with_its_value_and_similarity():
    visual, calls = panel(three_neighbours())
    assert sorted(calls) == ["CCCCN", "CCCN", "CCN", "CCO"]
    assert len(elements(visual.svg, "svg")) == 5  # the figure and four structures
    assert len([e for e in elements(visual.svg, "rect") if e.get("class") == "this-cell"]) == 1
    assert len([e for e in elements(visual.svg, "rect") if e.get("class") == "other-cell"]) == 3
    text = all_text(visual.svg)
    assert "similarity 0.91" in text and "CHEMBL1" in text and "4 uM" in text and "< 0.4 uM" in text
    assert "This molecule" in text


def test_the_closest_neighbour_comes_first():
    visual, _ = panel(three_neighbours())
    text = all_text(visual.svg)
    assert text.index("0.91") < text.index("0.84") < text.index("0.77")


def test_a_neighbour_is_never_outlined_in_this_molecules_colour():
    visual, _ = panel(three_neighbours())
    this = next(e for e in elements(visual.svg, "rect") if e.get("class") == "this-cell")
    other = next(e for e in elements(visual.svg, "rect") if e.get("class") == "other-cell")
    assert this.get("stroke") != other.get("stroke")


def test_a_structure_that_cannot_be_drawn_leaves_a_labelled_blank_and_the_rest_of_the_panel():
    visual, _ = panel(three_neighbours(), drawer=lambda s: None if s == "CCN" else DRAWN)
    text = all_text(visual.svg)
    assert text.count("structure not drawn") == 1 and "CCN" in text
    assert "similarity 0.84" in text


def test_no_panel_without_a_structure_for_any_neighbour_or_without_a_drawer():
    assert panel([nearby("1", "4", 0.9)])[0] is None
    assert panel([here("a", "1")])[0] is None
    assert asyncio.run(compose_answer_visuals(
        payload(three_neighbours()), "obs_x", query_smiles="CCO", depict=None))[-1].kind != KIND_NEIGHBOURS


def test_more_than_five_neighbours_are_cut_and_the_caption_says_how_many():
    many = [nearby(str(i), "5", 0.9 - i / 100, smiles="C" * (i + 1)) for i in range(7)]
    visual, _ = panel(many)
    assert len([e for e in elements(visual.svg, "rect") if e.get("class") == "other-cell"]) == 5
    assert "2 more" in visual.caption


def test_a_drawing_is_parsed_into_the_figure_and_nothing_executable_comes_with_it():
    hostile = ('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" onload="x()">'
               '<script>alert(1)</script><image href="https://evil.example/a.png"/>'
               '<path d="M 0,0 L 5,5" style="stroke:#000000"/></svg>')
    visual, _ = panel(three_neighbours(), drawer=lambda s: hostile)
    assert "script" not in visual.svg and "onload" not in visual.svg
    assert "evil.example" not in visual.svg and "<image" not in visual.svg
    assert elements(visual.svg, "path")


def test_a_drawing_with_no_viewbox_is_scaled_from_its_declared_size():
    plain = '<svg xmlns="http://www.w3.org/2000/svg" width="420" height="300"><rect width="10" height="10"/></svg>'
    visual, _ = panel(three_neighbours(), drawer=lambda s: plain)
    nested = [e for e in elements(visual.svg, "svg")][1:]
    assert nested and all(e.get("viewBox") == "0 0 420 300" for e in nested)


def test_the_panel_follows_the_session_language():
    visual, _ = panel(three_neighbours(), language="vi")
    text = all_text(visual.svg)
    assert "Chính phân tử này" in text and "độ tương đồng 0.91" in text


# ── layout on real data (found live, terfenadine, 2026-12-28) ─────────────────
#
# Mock data had one or two values. ChEMBL had fourteen within a decade, whose labels
# printed on top of each other; a Vietnamese side label ran past its band; the legend
# and a neighbour's caption ran off the figure. These guard the cases, not the pixels.

def crowded():
    values = ["8.9", "22", "23", "27", "31", "36", "44", "52", "75", "98", "130", "210", "320", "1200"]
    return [here(str(i), v, unit="nM") for i, v in enumerate(values)]


def test_a_crowd_of_values_is_summarised_instead_of_labelled_on_top_of_each_other():
    svg = visuals(crowded())[KIND_STRIP].svg
    labels = [e for e in elements(svg, "text") if e.get("fill") == "#1d4ed8"]
    assert len(labels) == 1
    assert "14 values, from 8.9 nM to 1200 nM" in all_text(svg)
    assert len([e for e in elements(svg, "circle") if e.get("class") == "this-molecule"]) == 14


def test_a_crowd_of_values_still_has_every_value_in_the_hover_text():
    svg = visuals(crowded())[KIND_STRIP].svg
    titles = [e.text for e in elements(svg, "title") if e.text]
    assert all(any(v in t for t in titles) for v in ("8.9 nM", "1200 nM", "75 nM"))


def _extent(text_element):
    size = float(text_element.get("font-size"))
    width = len("".join(text_element.itertext())) * size * 0.56
    x = float(text_element.get("x"))
    anchor = text_element.get("text-anchor", "start")
    return (x, x + width) if anchor == "start" else (
        (x - width / 2, x + width / 2) if anchor == "middle" else (x - width, x))


@pytest.mark.parametrize("language", ["en", "vi"])
def test_no_text_runs_off_the_figure(language):
    records = [*crowded(), *[nearby(str(100 + i), "5", 0.95 - i / 20, smiles="C" * (i + 2))
                             for i in range(6)]]
    drawn = asyncio.run(compose_answer_visuals(
        payload(records), "obs_x", language, query_smiles="CCO", depict=_nothing))
    assert {v.kind for v in drawn} == {KIND_LADDER, KIND_STRIP, KIND_NEIGHBOURS}
    for visual in drawn:
        for element in elements(visual.svg, "text"):
            left, right = _extent(element)
            assert left >= 0 and right <= 640 + 6, (
                visual.kind, "".join(element.itertext()), round(left), round(right))


async def _nothing(smiles):
    return None


def test_a_neighbours_lines_each_stand_on_their_own():
    visual, _ = panel([nearby("52832", "460", 0.89, unit="nM", smiles="CCN")])
    texts = ["".join(e.itertext()) for e in elements(visual.svg, "text")]
    assert "CHEMBL52832" in texts and "similarity 0.89" in texts


# ── the summary above the answer ──────────────────────────────────────────────

def test_the_summary_states_the_verdict_and_what_it_rests_on():
    summary = compose_summary(payload([here("a", "0.2"), here("b", "3")]), "obs_x", "en")
    assert summary.verdict == "corroborated" and summary.verdict_label == "corroborated"
    assert summary.sentence.startswith("A comparable measurement of this molecule is on the same side")
    assert summary.values == "2 value(s): 2 below the cut-off, 0 at or above, 0 unsettled"
    assert summary.observation_id == "obs_x"


def test_an_undetermined_summary_gives_the_reason_and_no_values():
    summary = compose_summary(payload([nearby("n", "60")]), "obs_x", "en")
    assert summary.verdict == "undetermined"
    # Only a neighbour was measured: said as a lead, not as "nothing found".
    assert summary.sentence == (
        "Undetermined: no comparable measurement of this molecule was found. There are leads from "
        "other molecules or other kinds of record; none of them verifies this molecule.")
    assert summary.values == ""


def test_the_summary_follows_the_sessions_language_and_names_no_machine_key():
    summary = compose_summary(payload([here("a", "50")]), "obs_x", "vi")
    assert summary.verdict == "defer" and summary.verdict_label == "đi ngược dự đoán (defer)"
    assert "phía bên kia ngưỡng" in summary.sentence
    text = " ".join([summary.verdict_label, summary.sentence, summary.values])
    assert not re.search(r"measured_here|not_run|no_direct_measurement|why_undetermined", text)


def test_an_unknown_language_gets_an_english_summary():
    assert compose_summary(payload([here("a", "0.2")]), "obs_x", "fr").verdict_label == "corroborated"


def test_the_summary_and_the_figure_say_the_same_thing():
    """One sentence helper: the banner under the ladder and the card above the answer cannot drift."""
    p = payload([here("a", "0.2")])
    ladder = {v.kind: v for v in compose_standing_visuals(p, "obs_x", "vi")}[KIND_LADDER]
    assert compose_summary(p, "obs_x", "vi").sentence in ladder.alt_text


# ── the chart as data ─────────────────────────────────────────────────────────

CHEMBL_ROWS = [
    {"ref": "evd_ac50", "kind": "chembl_ac50", "source": "chembl", "standard_type": "AC50",
     "standard_units": "nM", "standard_value": "30000.0", "standard_relation": ">"},
    {"ref": "evd_pot", "kind": "chembl_potency", "source": "chembl", "standard_type": "Potency",
     "standard_units": "nM", "standard_value": "7943.3", "standard_relation": "="},
    {"ref": "evd_ic50", "kind": "chembl_ic50", "source": "chembl", "standard_type": "IC50"},
    {"ref": "evd_label", "kind": "label_passage", "source": "openfda", "label_section": "warnings"},
]


def chart(records, language="en", *, extra=None, **kw):
    return strip_data({**payload(records, **kw), **(extra or {})}, language)


def lanes(data):
    return {lane["id"]: lane for lane in data["lanes"]}


def test_the_chart_data_holds_each_measured_value_as_a_point_with_its_source():
    data = chart([here("a", "0.2"), here("b", "3"), nearby("n", "60")])
    assert data["type"] == "log_strip" and data["cutoff"] == {"nm": 10000.0, "text": "10 µM"}
    assert [p["nm"] for p in lanes(data)["this"]["points"]] == [200.0, 3000.0]
    assert lanes(data)["this"]["points"][0]["ref"] == "a"
    near = lanes(data)["nearby"]["points"][0]
    assert near["nm"] == 60000.0 and near["similarity"] == 0.8
    assert data["prediction"]["active"] is True and data["prediction"]["label"] == "blocker"


def test_the_other_readouts_of_this_molecule_are_points_when_they_have_a_number_and_a_list_when_not():
    data = chart([nearby("n", "60")], extra={"recorded_here_detail": CHEMBL_ROWS})
    other = lanes(data)["other"]
    assert other["kind"] == "other_readout"
    assert [(p["readout"], p["relation"], p["nm"]) for p in other["points"]] == [
        ("Potency", "=", 7943.3), ("AC50", ">", 30000.0)]
    assert other["points"][1]["stated"] == "AC50 > 30 µM"
    assert [u["readout"] for u in other["unplaced"]] == ["IC50"]
    # an openFDA passage has no number and is not a ChEMBL readout: it is not drawn at all
    assert all("evd_label" != p["ref"] for p in other["points"])


def test_known_drugs_are_a_lane_and_the_molecule_is_never_its_own_reference():
    data = chart([here("a", "0.2")])
    names = [p["name"] for p in lanes(data)["reference"]["points"]]
    assert "Dofetilide" in names and names == sorted(names, key=lambda n: next(
        p["nm"] for p in lanes(data)["reference"]["points"] if p["name"] == n))
    terfenadine = next(c for c in _reference_table()["compounds"] if c["name"] == "Terfenadine")
    own = chart([here("a", "0.2")], extra={"identity": {"inchikey": terfenadine["inchikey"]}})
    assert "Terfenadine" not in [p["name"] for p in lanes(own)["reference"]["points"]]


def test_there_is_no_chart_without_a_cutoff_or_without_anything_about_this_molecule():
    assert chart([statement("s")]) is None
    broken = {**payload([here("a", "0.2")]), "prediction": {"endpoint": "herg"}}
    assert strip_data(broken) is None


def test_a_molecule_with_only_other_readouts_still_gets_a_figure_that_says_so():
    p = {**payload([nearby("n", "60")]), "recorded_here_detail": CHEMBL_ROWS}
    p["rungs"]["measured_nearby"] = {"state": "empty"}
    drawn = {v.kind: v for v in compose_standing_visuals(p, "obs_x", "en")}
    strip = drawn[KIND_STRIP]
    assert strip.data and lanes(strip.data)["this"]["points"] == []
    assert "no comparable measurement" in all_text(strip.svg)


def test_the_data_is_covered_by_the_hash_and_the_id():
    base = {v.kind: v for v in compose_standing_visuals(payload([here("a", "0.2")]), "obs_x", "en")}[KIND_STRIP]
    changed = {v.kind: v for v in compose_standing_visuals(
        {**payload([here("a", "0.2")]), "recorded_here_detail": CHEMBL_ROWS}, "obs_x", "en")}[KIND_STRIP]
    assert base.svg == changed.svg and base.content_sha256 != changed.content_sha256
    assert base.visual_id != changed.visual_id


def test_the_chart_words_follow_the_sessions_language_and_keep_the_templates_for_the_client():
    vi = chart([here("a", "0.2")], "vi")["words"]
    assert vi["side_below"] == "phía blocker" and "{below}" in vi["counts"] and "{cutoff}" in vi["counts"]
    assert vi["slider"].endswith("vẫn dùng 10 µM)") and vi["reset"] == "Về 10 µM"
    en = chart([here("a", "0.2")], "en")["words"]
    assert en["reset"] == "Back to 10 µM" and "{unsettled}" in en["counts"]


def test_the_reference_table_is_well_formed_and_says_where_it_came_from():
    table = _reference_table()
    assert table["schema_version"] == "reference-compounds-v1" and table["source"] == "ChEMBL"
    assert table["chembl_release"].startswith("ChEMBL_") and table["endpoint"] == "herg"
    compounds = table["compounds"]
    assert len(compounds) >= 6 and len({c["name"] for c in compounds}) == len(compounds)
    medians = [c["median_nM"] for c in compounds]
    assert medians == sorted(medians)
    for c in compounds:
        assert 0 < c["min_nM"] <= c["median_nM"] <= c["max_nM"] and c["documents"] >= 1
        assert c["chembl_id"].startswith("CHEMBL") and len(c["inchikey"]) == 27
