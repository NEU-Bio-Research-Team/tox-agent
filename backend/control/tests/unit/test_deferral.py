"""The deferral verdict and the scoring that keeps it honest."""
import math

import pytest

from evals.investigation import deferral_scoring as score
from toxagent.domain.deferral import Deferral, evidence_verdict
from toxagent.domain.measurement_value import NumericConstraint


def _verdict(predicted_active, value, unit="µM", comparator=None, high=None):
    return evidence_verdict(
        predicted_active=predicted_active,
        evidence=NumericConstraint.parse(value, unit, comparator=comparator, high=high),
        active_below=10, unit="µM",
    )


def test_a_value_on_the_other_side_of_the_cut_defers():
    assert _verdict(False, 0.3) is Deferral.DEFER            # predicted inactive, measured potent
    assert _verdict(True, 50) is Deferral.DEFER              # predicted active, measured weak


def test_a_value_on_the_same_side_corroborates():
    assert _verdict(True, 300, unit="nM") is Deferral.CORROBORATED
    assert _verdict(False, 50) is Deferral.CORROBORATED


def test_a_bound_that_does_not_settle_the_side_is_undetermined_not_a_weak_yes():
    assert _verdict(True, 30, comparator=">") is Deferral.DEFER          # > 30 µM is a determinate no
    assert _verdict(True, 30, comparator="<") is Deferral.UNDETERMINED   # < 30 µM straddles the cut
    assert _verdict(True, 1, unit="µM", high=100) is Deferral.UNDETERMINED


def test_a_unit_it_cannot_place_is_undetermined_never_a_wildcard():
    assert _verdict(True, 5, unit="furlongs") is Deferral.UNDETERMINED
    assert _verdict(True, None) is Deferral.UNDETERMINED


def _records(spec):
    """spec: list of (wrong, flag) pairs."""
    return [{"id": i, "predictor_wrong": w, "flag": f} for i, (w, f) in enumerate(spec)]


def test_catch_and_false_alarm_are_reported_together_with_intervals():
    records = _records([(True, "defer")] * 3 + [(True, "undetermined")] * 1
                       + [(False, "defer")] * 1 + [(False, "corroborated")] * 9)
    result = score.score_flags(records)
    assert result["catch_rate"]["k"] == 3 and result["catch_rate"]["n"] == 4
    assert result["uncaught_error_rate"]["k"] == 1       # undetermined is not a catch
    assert result["false_alarm_rate"]["k"] == 1 and result["false_alarm_rate"]["n"] == 10
    low, high = result["false_alarm_rate"]["wilson95"]
    assert low < 0.1 < high and high - low > 0.2         # ten negatives cannot pin it down


def test_flagging_everything_catches_everything_and_beats_nothing():
    records = _records([(True, True)] * 5 + [(False, True)] * 15)
    result = score.score_flags(records)
    assert result["catch_rate"]["rate"] == 1.0 and result["false_alarm_rate"]["rate"] == 1.0
    assert result["null"]["p_at_least_this_many"] == pytest.approx(1.0)


def test_a_signal_no_better_than_chance_is_not_significant_and_a_good_one_is():
    chance = _records([(True, True)] * 2 + [(True, False)] * 8 + [(False, True)] * 8 + [(False, False)] * 32)
    assert score.random_flagging_null(chance)["p_at_least_this_many"] > 0.2
    good = _records([(True, True)] * 9 + [(True, False)] * 1 + [(False, True)] * 1 + [(False, False)] * 39)
    assert score.random_flagging_null(good)["p_at_least_this_many"] < 1e-6


def test_the_catch_that_only_this_axis_can_make():
    records = _records([(True, "defer")] * 2 + [(True, "undetermined")] * 2 + [(True, "defer")] * 5)
    for index, record in enumerate(records):
        record["domain_passed"] = index < 4          # the domain passed the first four
    result = score.caught_among_domain_passed(records)
    assert (result["k"], result["n"]) == (2, 4)


def test_risk_coverage_defers_the_most_suspect_first_and_breaks_ties_against_the_signal():
    records = [
        {"predictor_wrong": True, "score": 0.9}, {"predictor_wrong": False, "score": 0.8},
        {"predictor_wrong": True, "score": 0.5}, {"predictor_wrong": False, "score": 0.1},
    ]
    curve = score.risk_coverage(records)
    assert curve[0] == {"coverage": 1.0, "risk": 0.5, "deferred": 0}
    assert curve[1]["risk"] == pytest.approx(1 / 3) and curve[1]["coverage"] == 0.75
    assert score.coverage_at_target_risk(records, 0.0) == 0.25    # only the last one is error-free

    tied = [{"predictor_wrong": True, "score": 1.0}, {"predictor_wrong": False, "score": 1.0}]
    # One tie group, one step: no point that credits the signal for the order of its ties.
    assert [p["deferred"] for p in score.risk_coverage(tied)] == [0]


def test_two_signals_are_compared_at_the_same_false_alarm_rate():
    records = []
    for i in range(10):
        records.append({"predictor_wrong": True, "score": 0.9 - i * 0.01})
    for i in range(40):
        records.append({"predictor_wrong": False, "score": 0.5 - i * 0.01})
    at_five_percent = score.catch_rate_at_false_alarm(records, 0.05)
    assert at_five_percent["catch_rate"] == 1.0 and at_five_percent["false_alarm_rate"] <= 0.05
    noisy = [dict(r, score=0.6 if i % 2 else 0.4) for i, r in enumerate(records)]
    assert score.catch_rate_at_false_alarm(noisy, 0.05)["catch_rate"] < 1.0


def test_wilson_has_no_interval_for_nothing_and_none_for_zero_events_is_not_a_point():
    assert score.wilson(0, 0) is None
    low, high = score.wilson(0, 10)
    assert low == 0.0 and high > 0.2 and not math.isnan(high)
