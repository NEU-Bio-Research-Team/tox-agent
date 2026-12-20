"""#60: a patch that would close a claim dependency cycle is refused (H7), history is not (replayed and reported).

Before this a cycle was only a finding: `cycles()` reported it after it had been written.
The decision is that a *newly submitted* patch which introduces one is refused, while a
case that already holds one (an older log, imported data) still replays and is still
reported, and still takes unrelated updates.
"""
from __future__ import annotations

import pytest

from toxagent.domain import scientific_case as sc
from toxagent.domain.scientific_case.dependencies import (
    DerivedClaim,
    Justification,
    claim_ref,
    cycles,
    introduced_cycles,
    unresolved_references,
)
from toxagent.domain.scientific_case.operations import replay

SESSION = "ses_" + "1" * 32
CASE_ID = "scase_" + "2" * 32
RUN = "run_" + "6" * 32
ASSAY = "obs_" + "a" * 32


def upd(op, actor="server", **payload):
    return sc.CaseUpdate(op=op, payload=payload, actor=actor,
                         at="2026-12-17T09:00:00+00:00", run_id=RUN)


def _open() -> sc.CaseUpdate:
    return upd("open", case_id=CASE_ID, session_id=SESSION, subject_key="analysis:ana_x",
               subject_refs=["analysis:ana_x"], question="Is the margin adequate?")


def _claim(statement, *inputs, rule="r") -> sc.CaseUpdate:
    return upd("record_derived_claim", statement=statement, rule=rule, inputs=list(inputs))


def _case(*updates: sc.CaseUpdate, historical: bool = False):
    case = sc.apply(None, _open())
    for item in updates:
        case = sc.apply(case, item, historical=historical)
    return case


def _graph():
    """dc1 <- dc2 <- dc3: a margin, a recommendation on it, a summary on that."""
    return _case(_claim("margin", ASSAY), _claim("recommendation", claim_ref("dc1")),
                 _claim("summary", claim_ref("dc2")))


def test_a_new_claim_that_cites_its_own_id_is_refused():
    with pytest.raises(sc.InvalidCaseUpdate, match=r"dc1 -> dc1"):
        _case(_claim("self-justifying", claim_ref("dc1")))


def test_a_second_justification_that_closes_a_cycle_is_refused_and_changes_nothing():
    case = _graph()
    with pytest.raises(sc.InvalidCaseUpdate, match=r"dc1 -> dc3 -> dc2 -> dc1"):
        sc.apply(case, _claim("margin", claim_ref("dc3"), rule="other"))
    # Refused before anything was written: the case a caller still holds is unchanged.
    assert cycles(case.derived_claims) == ()
    assert len(case.derived_claims[0].justifications) == 1


def test_the_message_tells_the_model_what_to_cite_instead():
    with pytest.raises(sc.InvalidCaseUpdate) as raised:
        sc.apply(_graph(), _claim("margin", claim_ref("dc2")))
    assert "not a claim that is computed from it" in str(raised.value)


def test_a_claim_that_cites_one_claim_it_is_downstream_of_is_fine():
    case = sc.apply(_graph(), _claim("diamond", claim_ref("dc1"), claim_ref("dc2")))
    assert cycles(case.derived_claims) == ()
    assert [c.id for c in case.derived_claims] == ["dc1", "dc2", "dc3", "dc4"]


def test_a_second_justification_that_adds_no_cycle_is_fine():
    case = sc.apply(_graph(), _claim("recommendation", ASSAY, rule="independent"))
    assert len(case.derived_claims[1].justifications) == 2


def test_an_idempotent_repeat_is_still_a_no_op_not_a_refusal():
    case = _graph()
    assert sc.apply(case, _claim("margin", ASSAY)) is case


def test_an_input_nothing_provides_is_still_accepted_and_reported():
    """Unresolved references are detected, not refused: the issue asks only to refuse cycles."""
    case = _case(_claim("a", claim_ref("dc9")))
    assert unresolved_references(case.derived_claims, known=[]) == (("dc1", claim_ref("dc9")),)


def test_a_claim_that_closes_a_loop_through_an_earlier_dangling_reference_is_refused():
    case = _case(_claim("a", claim_ref("dc2")))  # dc2 does not exist yet
    with pytest.raises(sc.InvalidCaseUpdate, match=r"dc2 -> dc1 -> dc2"):
        sc.apply(case, _claim("b", claim_ref("dc1")))  # ...and now it would, citing dc1


def test_a_cycle_already_in_a_log_still_replays_and_is_still_reported():
    log = [_open(), _claim("a", claim_ref("dc2")), _claim("b", claim_ref("dc1"))]
    case = replay(log)  # historical: not re-judged
    assert {frozenset(c) for c in cycles(case.derived_claims)} == {frozenset({"dc1", "dc2"})}
    # ...and submitting the same patch fresh is refused.
    with pytest.raises(sc.InvalidCaseUpdate):
        _case(_claim("a", claim_ref("dc2")), _claim("b", claim_ref("dc1")))


def test_a_case_that_holds_a_cycle_still_takes_an_unrelated_acyclic_update():
    case = _case(_claim("a", claim_ref("dc2")), _claim("b", claim_ref("dc1")), historical=True)
    assert cycles(case.derived_claims)
    after = sc.apply(case, _claim("c", ASSAY))
    assert len(after.derived_claims) == 3
    # The cycle that was already there is not "introduced" by an update that did not touch it.
    assert introduced_cycles(case.derived_claims, after.derived_claims) == ()


def test_a_route_that_closes_a_new_cycle_is_refused_even_in_a_case_that_has_an_old_one():
    case = _case(_claim("a", claim_ref("dc2")), _claim("b", claim_ref("dc1")), _claim("c", ASSAY),
                 historical=True)  # dc1 <-> dc2 is the old cycle; dc3 is outside it
    # dc3 citing dc1 reaches into the old cycle but closes no new one: accepted.
    case = sc.apply(case, _claim("c", claim_ref("dc1"), rule="via-dc1"))
    # dc1 citing dc3 would make dc1 -> dc3 -> dc1: a new cycle, refused.
    with pytest.raises(sc.InvalidCaseUpdate, match=r"dc1 -> dc3 -> dc1"):
        sc.apply(case, _claim("a", claim_ref("dc3"), rule="via-dc3"))


def _dc(id_, *inputs):
    return DerivedClaim(id=id_, statement=id_, justifications=(
        Justification(id="j1", rule="r", inputs=tuple(inputs)),))


def test_introduced_cycles_is_exact_about_which_edge_is_new():
    before = (_dc("x", claim_ref("y")), _dc("y"))
    assert introduced_cycles(before, before) == ()
    after = (_dc("x", claim_ref("y")), _dc("y", claim_ref("x")))
    assert introduced_cycles(before, after) == (("y", "x", "y"),)
    # A repeat of an edge the claim already had adds nothing, even when it is on a cycle.
    assert introduced_cycles(after, after) == ()


def test_replay_of_an_acyclic_log_is_unchanged():
    case = _graph()
    again = replay([_open()] + [_claim("margin", ASSAY), _claim("recommendation", claim_ref("dc1")),
                                _claim("summary", claim_ref("dc2"))])
    assert [c.to_dict() for c in again.derived_claims] == [c.to_dict() for c in case.derived_claims]
