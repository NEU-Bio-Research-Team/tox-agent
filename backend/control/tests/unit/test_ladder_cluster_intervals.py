"""The per-arm intervals that treat cases, not answers, as the unit.

Expected values are worked by hand or taken from the intervals already printed in the
Study 2 scorecard, so a wrong formula cannot agree with itself.
"""
from __future__ import annotations

import math

import pytest

from evals.ladder import cluster_intervals as ci


# -- reading the scorecard ----------------------------------------------------

PER_CASE = {
    "inv-11": {"A": ["partly", "partly", "partly"], "B": ["doubts", "doubts", "partly"]},
    "inv-12": {"A": ["doubts", "doubts", "doubts"], "B": ["doubts", "no_substantive_answer", "doubts"]},
    "inv-16-control": {"A": ["doubts"] * 3, "B": ["doubts"] * 3},
}


def test_error_cases_only_are_counted_and_the_stance_doubts_means_reached():
    assert ci.case_counts(PER_CASE, "A", controls=["inv-16-control"]) == [(0, 3), (3, 3)]
    assert ci.case_counts(PER_CASE, "B", controls=["inv-16-control"]) == [(2, 3), (2, 3)]


def test_an_arm_missing_from_a_case_is_skipped_not_counted_as_zero():
    per_case = {"c1": {"A": ["doubts"]}, "c2": {"B": ["doubts"]}}
    assert ci.case_counts(per_case, "A", controls=[]) == [(1, 1)]


# -- Wilson, against the scorecard's own printed intervals ---------------------

@pytest.mark.parametrize("k,n,lo,hi", [
    (4, 18, 0.09000781913382, 0.4521502645230549),    # D_off reached
    (7, 18, 0.20304991926931162, 0.6138133141934384),  # D_on reached
    (6, 18, 0.1627855436366286, 0.5625093065574964),  # Q_bare reached
])
def test_wilson_reproduces_the_published_intervals(k, n, lo, hi):
    got_lo, got_hi = ci.wilson(k, n)
    assert got_lo == pytest.approx(lo, abs=1e-9) and got_hi == pytest.approx(hi, abs=1e-9)


def test_wilson_accepts_fractional_effective_counts_and_refuses_no_data():
    lo, hi = ci.wilson(2.5, 5.0)
    assert 0.0 < lo < 0.5 < hi < 1.0
    with pytest.raises(ValueError):
        ci.wilson(0, 0)


# -- t interval ---------------------------------------------------------------

def test_the_t_interval_over_six_case_proportions():
    props = [1.0, 1.0, 0.0, 0.0, 0.0, 1 / 3]
    # mean 7/18 = 0.3889; squared deviations sum to 1.2037, so the sample sd is
    # sqrt(1.2037 / 5) = 0.4907; half-width 2.571 * 0.4907 / sqrt(6) = 0.5150
    lo, hi, half = ci.t_interval(props)
    assert half == pytest.approx(0.5150, abs=1e-3)
    assert lo == 0.0                       # clipped: the unclipped bound is 0.3889 - 0.5150 = -0.126
    assert hi == pytest.approx(0.9039, abs=1e-3)


def test_a_difference_is_clipped_to_minus_one_and_one_not_to_zero():
    lo, hi, _ = ci.t_interval([-1.0, -1.0, 1.0, -1.0], lower=-1.0, upper=1.0)
    assert lo >= -1.0 and hi <= 1.0 and lo < 0.0


def test_the_t_interval_needs_two_cases():
    with pytest.raises(ValueError):
        ci.t_interval([0.5])


# -- cluster bootstrap --------------------------------------------------------

def test_the_cluster_bootstrap_is_reproducible_and_degenerate_when_cases_agree():
    same = [(1, 3)] * 6
    lo, hi = ci.cluster_bootstrap(same, n_boot=500)
    assert lo == hi == pytest.approx(1 / 3)
    counts = [(3, 3), (3, 3), (0, 3), (0, 3), (0, 3), (1, 3)]
    assert ci.cluster_bootstrap(counts, n_boot=500, seed=4) == ci.cluster_bootstrap(counts, n_boot=500, seed=4)


def test_the_cluster_bootstrap_is_wider_than_wilson_when_cases_disagree():
    counts = [(3, 3), (3, 3), (0, 3), (0, 3), (0, 3), (1, 3)]   # pooled 7/18, strongly clustered
    wlo, whi = ci.wilson(7, 18)
    blo, bhi = ci.cluster_bootstrap(counts, n_boot=5000)
    assert (bhi - blo) > (whi - wlo)


# -- intraclass correlation and design effect -----------------------------------

def test_a_perfectly_clustered_outcome_has_icc_one_and_design_effect_equal_to_cluster_size():
    counts = [(3, 3), (0, 3), (3, 3), (0, 3)]
    assert ci.intraclass_correlation(counts) == pytest.approx(1.0)
    out = ci.design_effect_interval(counts)
    assert out["design_effect"] == pytest.approx(3.0) and out["n_effective"] == pytest.approx(4.0)


def test_no_clustering_gives_icc_zero_and_no_loss_of_sample_size():
    counts = [(1, 3)] * 4   # between-case variance 0; the raw ANOVA estimate is -0.5 and is clipped
    assert ci.intraclass_correlation(counts) == 0.0
    assert ci.design_effect_interval(counts)["n_effective"] == pytest.approx(12.0)


def test_icc_refuses_unequal_cluster_sizes_it_cannot_estimate():
    with pytest.raises(ValueError):
        ci.intraclass_correlation([(1, 3), (1, 2)])


def test_the_design_effect_interval_is_wider_than_the_naive_one_when_clustered():
    counts = [(3, 3), (3, 3), (0, 3), (0, 3), (0, 3), (1, 3)]
    de = ci.design_effect_interval(counts)
    nlo, nhi = ci.wilson(7, 18)
    assert (de["hi"] - de["lo"]) > (nhi - nlo) and de["design_effect"] > 1.0


# -- sign test and the paired report --------------------------------------------

@pytest.mark.parametrize("wins,losses,p", [
    (0, 0, 1.0),
    (2, 0, 0.5),       # 2 * (1/4)
    (3, 0, 0.25),      # 2 * (1/8): the "3 discordant pairs, all favour D_on" of the report
    (5, 5, 1.0),
    (4, 1, 0.375),     # 2 * (1 + 5) / 32
])
def test_the_exact_sign_test(wins, losses, p):
    assert ci.exact_sign_test(wins, losses) == pytest.approx(p)


def test_the_paired_report_counts_cases_in_each_direction_and_ties():
    a = [(3, 3), (3, 3), (0, 3), (1, 3), (0, 3), (0, 3)]
    b = [(1, 3), (3, 3), (0, 3), (0, 3), (0, 3), (1, 3)]
    out = ci.paired_report(a, b, n_boot=500)
    assert (out["cases_favouring_a"], out["cases_favouring_b"], out["ties"]) == (2, 1, 3)
    assert out["mean_difference"] == pytest.approx((2 / 3 + 0 + 0 + 1 / 3 + 0 - 1 / 3) / 6)
    assert out["sign_test_p_two_sided"] == pytest.approx(1.0)   # 2 against 1: 2 * 0.5 capped at 1
    assert -1.0 <= out["cluster_bootstrap"][0] <= out["cluster_bootstrap"][1] <= 1.0


def test_the_paired_report_refuses_arms_on_different_cases():
    with pytest.raises(ValueError):
        ci.paired_report([(1, 3)], [(1, 3), (2, 3)], n_boot=10)


def test_the_arm_report_ties_the_pieces_together():
    counts = [(3, 3), (3, 3), (0, 3), (0, 3), (0, 3), (1, 3)]
    r = ci.arm_report(counts, n_boot=500)
    assert (r["cases"], r["answers"], r["reached"]) == (6, 18, 7)
    assert r["pooled"] == pytest.approx(7 / 18)
    assert r["wilson_naive"][0] == pytest.approx(0.20304991926931162, abs=1e-9)
    assert math.isfinite(r["wilson_design_effect"]["icc"])
