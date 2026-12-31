"""The ladder rules: which kind of evidence may say what about a prediction.

Each test names one way an agent over-claims and shows the rule refusing it.
Pure code: no model, no network, no database.
"""
from __future__ import annotations

import itertools

from toxagent.domain.deferral import Deferral
from toxagent.domain.evidence_relation import Comparability
from toxagent.domain.measurement_value import NumericConstraint
from toxagent.domain.standing import (
    Direction,
    Mode,
    Predicted,
    Record,
    Rung,
    SearchState,
    Why,
    assess,
    rung_of,
)

BLOCKER = Predicted(endpoint="herg", active=True, active_below="10", unit="µM")
NON_BLOCKER = Predicted(endpoint="herg", active=False, active_below="10", unit="µM")


def value(number, unit="uM", comparator="="):
    return NumericConstraint.parse(number, unit, comparator=comparator)


def here(ref, number, unit="uM", comparator="=", origin=None,
         comparability=Comparability.COMPARABLE):
    return Record(ref=ref, same_molecule=True, comparability=comparability,
                  constraint=value(number, unit, comparator), origin=origin or ref)


def nearby(ref, number, similarity=0.8, unit="uM", comparator="=", origin=None):
    return Record(ref=ref, same_molecule=False, comparability=Comparability.COMPARABLE,
                  constraint=value(number, unit, comparator), origin=origin or ref,
                  similarity=similarity, molecule=f"mol-{ref}")


def statement(ref):
    """A label or letter passage: about this molecule, no comparable number."""
    return Record(ref=ref, same_molecule=True, comparability=Comparability.DIFFERENT,
                  constraint=NumericConstraint.not_assessed())


# ── rule 1: only a measurement of this molecule yields a verdict ──────────────

def test_a_measured_value_on_the_other_side_of_the_cut_defers():
    result = assess(BLOCKER, [here("a", "50")])
    assert result.verdict is Deferral.DEFER and result.mode is Mode.DIRECT
    assert result.why_undetermined is None and result.proposal is None


def test_a_measured_value_on_the_same_side_corroborates():
    assert assess(BLOCKER, [here("a", "0.2")]).verdict is Deferral.CORROBORATED


def test_units_are_compared_in_one_scale_not_as_strings():
    # 300 nM and 0.3 µM are one value; both are below the 10 µM cut.
    assert assess(BLOCKER, [here("a", "300", unit="nM")]).verdict is Deferral.CORROBORATED


def test_a_neighbours_number_never_produces_a_verdict():
    result = assess(BLOCKER, [nearby("n1", "50"), nearby("n2", "80")])
    assert result.verdict is Deferral.UNDETERMINED
    assert result.why_undetermined is Why.NO_DIRECT_MEASUREMENT
    assert result.mode is Mode.INDIRECT


def test_a_clinical_statement_about_this_molecule_is_context_not_a_verdict():
    result = assess(BLOCKER, [statement("label")])
    assert result.verdict is Deferral.UNDETERMINED and result.mode is Mode.INDIRECT
    assert result.rung(Rung.RECORDED_HERE).statements == ("label",)


def test_a_value_of_this_molecule_on_a_different_readout_is_not_a_measurement_of_it():
    # Ki is not the IC50 the label is defined on: comparability decides, not the molecule.
    other_readout = here("ki", "0.1", comparability=Comparability.DIFFERENT)
    result = assess(BLOCKER, [other_readout])
    assert rung_of(other_readout) is Rung.RECORDED_HERE
    assert result.verdict is Deferral.UNDETERMINED


def test_a_different_endpoint_of_a_different_molecule_stands_on_no_rung():
    stray = Record(ref="x", same_molecule=False, comparability=Comparability.DIFFERENT,
                   constraint=value("1"))
    assert rung_of(stray) is None
    assert assess(BLOCKER, [stray]).mode is Mode.NONE


# ── the third value is not a polite zero ──────────────────────────────────────

def test_a_bound_that_does_not_settle_the_side_is_undetermined():
    # "< 30 µM" against "below 10 µM" permits both sides.
    result = assess(BLOCKER, [here("a", "30", comparator="<")])
    assert result.verdict is Deferral.UNDETERMINED
    assert result.why_undetermined is Why.BOUND_DOES_NOT_SETTLE
    assert result.mode is Mode.DIRECT


def test_a_bound_that_does_settle_it_is_determinate():
    # "> 30 µM" is a determinate no to "below 10 µM": the prediction of a blocker is deferred.
    assert assess(BLOCKER, [here("a", "30", comparator=">")]).verdict is Deferral.DEFER


def test_a_value_in_a_unit_the_product_cannot_place_is_named_not_swallowed():
    result = assess(BLOCKER, [here("a", "12", unit="mg/mL")])
    assert result.verdict is Deferral.UNDETERMINED
    assert result.why_undetermined is Why.UNIT_NOT_PLACED


# ── rule 2: disagreement between direct measurements is not settled by code ────

def test_direct_measurements_on_both_sides_are_undetermined_with_both_listed():
    result = assess(BLOCKER, [here("lo", "0.5", origin="doc1"), here("hi", "40", origin="doc2")])
    assert result.verdict is Deferral.UNDETERMINED
    assert result.why_undetermined is Why.DIRECT_MEASUREMENTS_DISAGREE
    assert {f.ref for f in result.rung(Rung.MEASURED_HERE).findings} == {"lo", "hi"}


def test_one_experiment_reported_twice_is_one_origin():
    rows = [here("r1", "0.5", origin="doc1"), here("r2", "0.5", origin="doc1")]
    result = assess(BLOCKER, rows)
    assert result.independent_origins == 1
    assert len(result.rung(Rung.MEASURED_HERE).findings) == 1


# ── rule 3: could not ask is not nothing there ────────────────────────────────

def test_an_empty_source_and_an_unreachable_one_are_different_answers():
    empty = assess(BLOCKER, [], searched={Rung.MEASURED_HERE: SearchState.EMPTY})
    down = assess(BLOCKER, [], searched={Rung.MEASURED_HERE: SearchState.UNAVAILABLE})
    assert empty.why_undetermined is Why.NO_DIRECT_MEASUREMENT
    assert down.why_undetermined is Why.SOURCE_UNAVAILABLE
    assert any("could not be asked" in m for m in down.missing)
    assert not any("could not be asked" in m for m in empty.missing)


def test_nothing_found_anywhere_is_mode_none_and_says_what_is_missing():
    result = assess(BLOCKER, [], searched={r: SearchState.EMPTY for r in Rung})
    assert result.mode is Mode.NONE and result.verdict is Deferral.UNDETERMINED
    assert result.missing and "10 µM" in result.missing[0]


def test_an_unrun_rung_is_reported_as_not_run_rather_than_omitted():
    result = assess(BLOCKER, [here("a", "0.2")])
    states = {r.rung: r.state for r in result.rungs}
    assert states[Rung.MEASURED_HERE] is SearchState.FOUND
    assert states[Rung.MEASURED_NEARBY] is SearchState.NOT_RUN
    assert len(result.rungs) == 4


# ── rule 4: a proposal never borrows a verdict's vocabulary ───────────────────

def test_neighbours_that_agree_with_the_prediction_support_it_and_do_not_corroborate():
    result = assess(BLOCKER, [nearby("n1", "0.3"), nearby("n2", "2")], similarity_floor=0.7)
    assert result.proposal.direction is Direction.SUPPORTS
    assert result.proposal.active == 2 and result.verdict is Deferral.UNDETERMINED


def test_neighbours_on_the_other_side_oppose_and_do_not_defer():
    result = assess(BLOCKER, [nearby("n1", "60"), nearby("n2", "90")])
    assert result.proposal.direction is Direction.OPPOSES
    assert result.verdict is Deferral.UNDETERMINED


def test_neighbours_that_split_are_mixed_not_a_majority_vote():
    result = assess(BLOCKER, [nearby("n1", "0.3"), nearby("n2", "60"), nearby("n3", "70")])
    assert result.proposal.direction is Direction.MIXED
    assert (result.proposal.active, result.proposal.inactive) == (1, 2)


def test_a_neighbours_reading_has_no_verdict_field():
    result = assess(BLOCKER, [nearby("n1", "60")])
    reading = result.rung(Rung.MEASURED_NEARBY).findings[0].to_dict()
    assert "verdict" not in reading and reading["side"] == "inactive"
    assert reading["similarity"] == 0.8 and reading["molecule"] == "mol-n1"


def test_a_determinate_direct_verdict_carries_no_proposal_but_keeps_the_neighbours_listed():
    result = assess(NON_BLOCKER, [here("a", "50"), nearby("n1", "0.3")])
    assert result.verdict is Deferral.CORROBORATED and result.proposal is None
    assert len(result.rung(Rung.MEASURED_NEARBY).findings) == 1


def test_the_wording_rules_follow_the_verdict_not_the_mode():
    determinate = assess(BLOCKER, [here("a", "50")]).to_dict()
    undetermined = assess(BLOCKER, [nearby("n1", "0.3")]).to_dict()
    assert determinate["must_not_say"] == []
    assert any("contradicts" in rule for rule in undetermined["must_not_say"])
    assert any("clinical QT" in rule for rule in undetermined["must_not_say"])


# ── the payload a claim cites ─────────────────────────────────────────────────

def test_the_payload_is_keyed_by_rung_so_a_claim_can_cite_a_stable_path():
    from toxagent.domain.fieldpath import resolve

    payload = assess(BLOCKER, [here("a", "50", origin="d")]).to_dict()
    assert payload["schema_version"] == "evidence-standing-v1"
    assert resolve(payload, "rungs.measured_here.findings.0.value") == 50.0
    assert resolve(payload, "rungs.measured_here.findings.0.written") == "50"
    assert resolve(payload, "rungs.measured_here.findings.0.unit") == "uM"
    assert resolve(payload, "verdict") == "defer"
    assert resolve(payload, "prediction.active_below") == 10.0


def test_the_mechanism_rung_records_that_theory_was_read_and_judges_nothing():
    result = assess(BLOCKER, [], theory_refs=("evid_1", "evid_2"))
    assert result.mode is Mode.INDIRECT and result.verdict is Deferral.UNDETERMINED
    assert result.rung(Rung.MECHANISM).refs == ("evid_1", "evid_2")
    assert result.proposal is None


def test_a_neighbour_measured_in_several_papers_is_one_vote_and_a_split_one_is_unsettled():
    rows = [nearby("a1", "0.3", origin="d1"), nearby("a2", "0.4", origin="d2")]
    rows = [Record(ref=r.ref, same_molecule=False, comparability=r.comparability,
                   constraint=r.constraint, origin=r.origin, similarity=0.9, molecule="mol-A")
            for r in rows]
    split = [Record(ref=f"b{i}", same_molecule=False, comparability=Comparability.COMPARABLE,
                    constraint=value(v), origin=f"e{i}", similarity=0.8, molecule="mol-B")
             for i, v in enumerate(("0.3", "60"))]
    result = assess(BLOCKER, rows + split)
    assert (result.proposal.active, result.proposal.inactive, result.proposal.unsettled) == (1, 0, 1)
    assert result.proposal.direction is Direction.SUPPORTS


def test_a_rung_summarises_every_finding_so_a_claim_about_the_extremes_cites_a_field():
    rows = [here(f"r{i}", v, unit="nM", origin=f"d{i}") for i, v in enumerate(("204", "56", "8.9", "312"))]
    payload = assess(BLOCKER, rows).to_dict()
    summary = payload["rungs"]["measured_here"]["summary"]
    assert summary == {"count": 4, "active": 4, "inactive": 0, "unsettled": 0,
                       "min_nM": 8.9, "max_nM": 312.0}
    assert "summary" not in payload["rungs"]["mechanism"]


def test_the_meaning_of_each_outcome_is_a_field_a_claim_can_cite():
    payload = assess(BLOCKER, [nearby("n1", "60")], searched={Rung.RECORDED_HERE: SearchState.EMPTY}).to_dict()
    assert payload["readings"]["verdict"].startswith("No comparable measurement")
    assert "another readout" in payload["readings"]["mode"]
    assert "coverage result" in payload["readings"]["states"]["empty"]
    assert set(payload["readings"]["states"]) == {"found", "empty", "not_run"}


def test_the_cut_off_is_quotable_with_its_unit_in_the_key():
    from toxagent.domain.fieldpath import resolve

    payload = assess(BLOCKER, [here("a", "50")]).to_dict()
    assert resolve(payload, "prediction.active_below_uM") == 10.0
    # 50 µM is 50000 nM: the canonical form is what a claim in nM cites.
    assert resolve(payload, "rungs.measured_here.findings.0.value_nM") == 50000.0


def test_a_source_that_answered_with_rows_none_usable_leaves_the_rung_empty_not_found():
    """Sotalol, live: ChEMBL returned four rows (a Potency, an AC50...), none an IC50. The
    source was found; the rung is empty, and the mode is not direct."""
    potency = Record(ref="p", same_molecule=True, comparability=Comparability.DIFFERENT,
                     constraint=value("7943", unit="nM"), origin="d")
    result = assess(NON_BLOCKER, [potency], searched={Rung.MEASURED_HERE: SearchState.FOUND})
    assert result.rung(Rung.MEASURED_HERE).state is SearchState.EMPTY
    assert result.rung(Rung.RECORDED_HERE).state is SearchState.FOUND
    assert result.mode is Mode.INDIRECT and result.why_undetermined is Why.NO_DIRECT_MEASUREMENT


def test_an_unavailable_rung_stays_unavailable_and_a_not_run_one_stays_not_run():
    result = assess(BLOCKER, [], searched={Rung.MEASURED_HERE: SearchState.UNAVAILABLE})
    assert result.rung(Rung.MEASURED_HERE).state is SearchState.UNAVAILABLE
    assert result.rung(Rung.MEASURED_NEARBY).state is SearchState.NOT_RUN


# ── PR D of the K1-K5 plan: the verdict does not depend on the order rows arrive in ─────────────
# docs/plans/agent-layer/knowledge-integration-k1-k5.md, defect 5. ``_dedupe`` kept the first row of an
# (origin, molecule) pair, so two readings of one document that point opposite ways were once
# "corroborated" and once "defer", depending only on which came first. They began as strict
# expected failures (PR A).


def _verdicts_in_every_order(rows, predicted=BLOCKER):
    return {assess(predicted, list(order)).verdict for order in itertools.permutations(rows)}


def _findings_in_every_order(rows, rung=Rung.MEASURED_HERE):
    return {frozenset(f.ref for f in assess(BLOCKER, list(order)).rung(rung).findings)
            for order in itertools.permutations(rows)}


def test_two_opposite_readings_of_one_origin_give_one_answer_in_either_order():
    rows = [here("lo", "0.5", origin="doc1"), here("hi", "40", origin="doc1")]
    assert len(_verdicts_in_every_order(rows)) == 1


def test_a_document_that_contradicts_itself_is_undetermined_and_lists_both_rows():
    rows = [here("lo", "0.5", origin="doc1"), here("hi", "40", origin="doc1")]
    assert _verdicts_in_every_order(rows) == {Deferral.UNDETERMINED}
    assert _findings_in_every_order(rows) == {frozenset({"lo", "hi"})}
    for order in itertools.permutations(rows):
        assert assess(BLOCKER, list(order)).why_undetermined is Why.DIRECT_MEASUREMENTS_DISAGREE


def test_a_document_that_contradicts_itself_still_counts_as_one_origin():
    rows = [here("lo", "0.5", origin="doc1"), here("hi", "40", origin="doc1")]
    assert assess(BLOCKER, rows).independent_origins == 1


def test_a_third_row_that_repeats_one_side_does_not_hide_the_conflict_in_any_order():
    rows = [here("a", "0.5", origin="doc1"), here("b", "0.5", origin="doc1"),
            here("c", "40", origin="doc1")]
    assert _verdicts_in_every_order(rows) == {Deferral.UNDETERMINED}


def test_opposite_readings_from_different_origins_are_undetermined_in_any_order():
    rows = [here("lo", "0.5", origin="doc1"), here("hi", "40", origin="doc2")]
    assert _verdicts_in_every_order(rows) == {Deferral.UNDETERMINED}


def test_the_same_reading_repeated_in_one_origin_is_one_finding_in_any_order():
    rows = [here("a", "0.5", origin="doc1"), here("b", "0.5", origin="doc1")]
    assert _findings_in_every_order(rows) == {frozenset({"a"})}
    for order in itertools.permutations(rows):
        assert assess(BLOCKER, list(order)).verdict is assess(BLOCKER, [rows[0]]).verdict


def test_a_row_that_settles_the_side_stands_for_its_document_before_one_that_does_not():
    settling, bound = here("z-exact", "0.5", origin="doc1"), here("a-bound", "100", comparator="<",
                                                                  origin="doc1")
    assert _findings_in_every_order([settling, bound]) == {frozenset({"z-exact"})}


def test_the_same_experiment_on_two_molecules_is_two_readings():
    rows = [nearby("a", "0.5", origin="doc1"), nearby("b", "40", origin="doc1")]
    assert _findings_in_every_order(rows, Rung.MEASURED_NEARBY) == {frozenset({"a", "b"})}


def test_neighbour_rows_of_one_molecule_in_one_document_that_disagree_are_both_kept():
    one = [nearby("a", "0.5", origin="doc1"), nearby("b", "40", origin="doc1")]
    same = [Record(ref=r.ref, same_molecule=False, comparability=r.comparability,
                   constraint=r.constraint, origin=r.origin, similarity=r.similarity,
                   molecule="mol-same", smiles=None) for r in one]
    assert _findings_in_every_order(same, Rung.MEASURED_NEARBY) == {frozenset({"a", "b"})}
