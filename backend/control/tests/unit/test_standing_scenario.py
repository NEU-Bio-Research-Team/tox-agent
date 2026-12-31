"""What the check says without a source, on a copy (M1, U31).

The six states of the audit's table, each reached with the stored check and
each tried with a source set aside. The stored check is never touched.
"""
from __future__ import annotations

import copy

from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.standing import Predicted, Record, SearchState, Rung, assess
from toxagent.domain.standing_scenario import LABEL, without

BLOCKER = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")


def own(ref, number, *, origin, comparator="="):
    return Record(ref=ref, same_molecule=True, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, "uM", comparator=comparator),
                  origin=origin)


def near(ref, number, *, origin, molecule):
    return Record(ref=ref, same_molecule=False, comparability=Comparability.COMPARABLE,
                  constraint=NumericConstraint.parse(number, "uM"), origin=origin,
                  molecule=molecule, similarity=0.8)


FOUND = {Rung.MEASURED_HERE: SearchState.FOUND, Rung.MEASURED_NEARBY: SearchState.FOUND}


def stored(*records, searched=None):
    return assess(BLOCKER, records, searched=searched or FOUND).to_dict()


def test_two_direct_measurements_that_disagree_are_resolved_by_setting_one_aside():
    d1, d2 = own("evd_d1", "50", origin="doc1"), own("evd_d2", "3", origin="doc2")
    payload = stored(d1, d2)
    assert payload["verdict"] == "undetermined"
    assert payload["why_undetermined"] == "direct_measurements_disagree"

    without_d1 = without(payload, ["evd_d1"])
    assert without_d1.what_if.verdict == "corroborated" and without_d1.what_if.mode == "direct"
    assert without_d1.what_if.why_undetermined is None
    assert "verdict" in without_d1.changed and "independent_origins" in without_d1.changed

    without_d2 = without(payload, ["evd_d2"])
    assert without_d2.what_if.verdict == "defer"


def test_setting_aside_the_only_direct_measurement_leaves_no_direct_measurement_not_an_empty_search():
    payload = stored(own("evd_d1", "50", origin="doc1"))
    assert payload["verdict"] == "defer"
    scenario = without(payload, ["evd_d1"])
    assert scenario.what_if.verdict == "undetermined"
    assert scenario.what_if.why_undetermined == "no_direct_measurement"
    assert scenario.what_if.mode == "none"
    assert scenario.what_if.independent_origins == 0
    assert any("comparable measurement of this molecule" in item for item in scenario.missing)


def test_with_a_neighbour_left_the_mode_is_indirect_and_the_verdict_stays_undetermined():
    payload = stored(own("evd_d1", "50", origin="doc1"),
                     near("evd_n1", "40", origin="docN", molecule="CHEMBL9"))
    scenario = without(payload, ["evd_d1"])
    assert (scenario.what_if.verdict, scenario.what_if.mode) == ("undetermined", "indirect")
    assert scenario.what_if.proposal_direction in {"opposes", "supports", "mixed", "silent"}


def test_a_source_that_changes_nothing_says_so():
    payload = stored(own("evd_d1", "50", origin="doc1"), own("evd_d2", "60", origin="doc2"))
    assert payload["verdict"] == "defer"
    scenario = without(payload, ["evd_d2"])
    assert scenario.what_if.verdict == "defer" and "verdict" not in scenario.changed
    assert scenario.what_if.independent_origins == 1 and "independent_origins" in scenario.changed
    assert "unchanged" in scenario.sentence


def test_another_row_of_the_same_document_is_set_aside_with_it():
    payload = stored(near("evd_n1", "40", origin="docN", molecule="CHEMBL9"),
                     near("evd_n2", "5", origin="docN", molecule="CHEMBL8"))
    scenario = without(payload, ["evd_n1"])
    assert dict(scenario.set_aside) == {"evd_n1": "named", "evd_n2": "same_document"}
    assert "same document" in scenario.sentence or "cùng tài liệu" in scenario.sentence


def test_a_source_the_check_does_not_hold_is_reported_and_changes_nothing():
    payload = stored(own("evd_d1", "50", origin="doc1"))
    scenario = without(payload, ["evd_nope"])
    assert scenario.unknown == ("evd_nope",) and scenario.is_empty
    assert scenario.what_if.verdict == scenario.base.verdict == "defer"
    assert scenario.changed == ()


def test_an_unreachable_source_stays_unreachable_in_the_scenario():
    payload = stored(searched={Rung.MEASURED_HERE: SearchState.UNAVAILABLE,
                               Rung.MEASURED_NEARBY: SearchState.FOUND})
    scenario = without(payload, [])
    assert scenario.what_if.why_undetermined == "source_unavailable"
    assert any("could not be asked" in item for item in scenario.missing)


def test_the_stored_check_is_never_changed_and_the_scenario_says_it_is_hypothetical():
    payload = stored(own("evd_d1", "50", origin="doc1"), own("evd_d2", "3", origin="doc2"))
    before = copy.deepcopy(payload)
    scenario = without(payload, ["evd_d1", "evd_d2"])
    assert payload == before
    body = scenario.to_dict()
    assert body["label"] == LABEL == "hypothetical" and body["record_changed"] is False
    assert "model_prediction" in body["unchanged"]
    assert body["base"]["verdict"] == "undetermined"
    assert {row["ref"] for row in body["sources"]} == {"evd_d1", "evd_d2"}
    assert all(row["set_aside"] for row in body["sources"])


def test_restoring_is_asking_again_with_nothing_set_aside():
    payload = stored(own("evd_d1", "50", origin="doc1"), own("evd_d2", "3", origin="doc2"))
    restored = without(payload, [])
    assert restored.what_if == restored.base and restored.changed == ()


def test_the_sentence_follows_the_language():
    payload = stored(own("evd_d1", "50", origin="doc1"))
    vi = without(payload, ["evd_d1"], language="vi").sentence
    assert "Đây là phép thử giả định" in vi and "điểm của mô hình" in vi


# PR D of the K1-K5 plan: a document that disagrees with itself is one source, whatever its row order.

def test_a_document_that_contradicts_itself_is_undetermined_and_setting_it_aside_removes_every_row():
    for rows in ([own("evd_a", "0.5", origin="doc1"), own("evd_b", "40", origin="doc1")],
                 [own("evd_b", "40", origin="doc1"), own("evd_a", "0.5", origin="doc1")]):
        payload = stored(*rows)
        assert payload["verdict"] == "undetermined"
        assert payload["why_undetermined"] == "direct_measurements_disagree"
        assert payload["independent_origins"] == 1
        scenario = without(payload, ["evd_a"])
        # One row named, the whole document set aside: its other row goes with it.
        assert scenario.what_if.verdict == "undetermined"
        assert scenario.what_if.why_undetermined == "no_direct_measurement"
        assert scenario.what_if.independent_origins == 0
        assert payload["rungs"]["measured_here"]["findings"][0]["ref"] in {"evd_a", "evd_b"}
