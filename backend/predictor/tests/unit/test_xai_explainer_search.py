"""The arithmetic behind the explainer comparison. The model run is not tested here.

Expected values come from properties that hold by construction (a linear function must be
recovered exactly by KernelSHAP; attributions must sum to f(full) - f(empty)) or are worked by hand.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[2] / "evals" / "xai" / "explainer_search.py"


@pytest.fixture(scope="module")
def es():
    spec = importlib.util.spec_from_file_location("explainer_search_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the headline measure --------------------------------------------------------

def test_d_is_the_mean_over_k_of_top_drop_minus_bottom_drop(es):
    top = {1: 0.5, 2: 0.9}
    bottom = {1: -0.1, 2: 0.1}
    # (0.5 - -0.1) = 0.6 ; (0.9 - 0.1) = 0.8 ; mean 0.7
    assert es.d_score(top, bottom) == pytest.approx(0.7)


def test_d_is_zero_when_top_and_bottom_removals_do_the_same(es):
    same = {1: 0.3, 3: 0.4}
    assert es.d_score(same, dict(same)) == 0.0


def test_d_refuses_mismatched_or_empty_k(es):
    with pytest.raises(ValueError):
        es.d_score({1: 0.1}, {2: 0.1})
    with pytest.raises(ValueError):
        es.d_score({}, {})


def test_only_k_that_keep_top_and_bottom_disjoint_are_used(es):
    assert es.usable_ks(6) == [1, 2, 3]
    assert es.usable_ks(20) == [1, 2, 3, 5, 8]
    assert es.usable_ks(100, ks=(4, 60)) == [4]


def test_top_and_bottom_pick_opposite_ends_and_break_ties_by_position(es):
    top, bottom = es.top_and_bottom([0.1, 0.9, -5.0, 0.9, 0.3], 2)
    assert top == [1, 3]
    assert bottom == [2, 0]


def test_flipping_the_sign_of_an_attribution_flips_the_sign_of_d_exactly(es):
    """Top and bottom swap places, so D(a) = -D(-a); a random attribution therefore averages to 0."""
    rng = np.random.RandomState(0)
    weights = rng.randn(30)
    for _ in range(50):
        attribution = rng.randn(30)

        def score(a):
            top, bottom = es.top_and_bottom(a, 5)
            return es.d_score({5: weights[top].sum()}, {5: weights[bottom].sum()})

        assert score(attribution) == pytest.approx(-score(-attribution))


def test_the_true_weights_as_attribution_give_the_best_possible_d(es):
    rng = np.random.RandomState(1)
    weights = rng.randn(30)
    top, bottom = es.top_and_bottom(weights, 5)
    best = es.d_score({5: weights[top].sum()}, {5: weights[bottom].sum()})
    for _ in range(50):
        t, b = es.top_and_bottom(rng.randn(30), 5)
        assert es.d_score({5: weights[t].sum()}, {5: weights[b].sum()}) <= best + 1e-12


# -- KernelSHAP --------------------------------------------------------------------

def test_coalitions_come_in_complementary_pairs_and_never_empty_or_full(es):
    c = es.shapley_kernel_coalitions(12, 40, np.random.RandomState(2))
    assert c.shape == (80, 12)
    assert np.array_equal(c[0::2], ~c[1::2])
    sizes = c.sum(axis=1)
    assert sizes.min() >= 1 and sizes.max() <= 11


def test_small_and_large_coalitions_are_drawn_more_often_than_middle_ones(es):
    c = es.shapley_kernel_coalitions(10, 4000, np.random.RandomState(3))
    sizes = c[0::2].sum(axis=1)
    edge = np.mean((sizes == 1) | (sizes == 9))
    middle = np.mean(sizes == 5)
    assert edge > middle           # kernel weights 1/(s(n-s)): 0.111 per size at the edge, 0.04 in the middle


def test_kernel_shap_recovers_a_linear_function_exactly(es):
    rng = np.random.RandomState(4)
    n = 10
    w = rng.randn(n)
    coalitions = es.shapley_kernel_coalitions(n, 60, rng)
    f_empty, bias = 0.7, 0.7
    values = bias + coalitions.astype(float) @ w
    phi = es.kernel_shap_solve(coalitions, values, f_full=bias + w.sum(), f_empty=f_empty)
    assert np.allclose(phi, w, atol=1e-5)


def test_kernel_shap_attributions_sum_to_the_full_minus_empty_difference(es):
    rng = np.random.RandomState(5)
    n = 8
    coalitions = es.shapley_kernel_coalitions(n, 30, rng)
    values = rng.randn(len(coalitions))               # not linear at all
    phi = es.kernel_shap_solve(coalitions, values, f_full=2.5, f_empty=-1.0)
    assert phi.sum() == pytest.approx(3.5)


def test_kernel_shap_splits_a_pure_interaction_evenly(es):
    """f = 1 only when both players are present: each gets half of the credit."""
    coalitions = np.array([[True, False], [False, True]] * 10)
    values = np.zeros(len(coalitions))                # neither alone produces anything
    phi = es.kernel_shap_solve(coalitions, values, f_full=1.0, f_empty=0.0)
    assert phi == pytest.approx([0.5, 0.5])


def test_one_player_gets_the_whole_difference(es):
    phi = es.kernel_shap_solve(np.zeros((0, 1), dtype=bool), np.zeros(0), f_full=3.0, f_empty=1.0)
    assert phi.tolist() == [2.0]


def test_kernel_shap_needs_two_players_to_sample_coalitions(es):
    with pytest.raises(ValueError):
        es.shapley_kernel_coalitions(1, 5, np.random.RandomState(0))


# -- aggregation -----------------------------------------------------------------------

def _row(smiles, d_gxi, d_ig):
    def m(d):
        return {"D": d, "rho_mask": 0.1 + d, "rho_attn": 0.0, "top": {}, "bottom": {}}
    return {"smiles": smiles, "target": "herg", "n_tok": 20, "f0": 0.0, "ks": [1],
            "methods": {"gxi": m(d_gxi), "ig32": m(d_ig)}, "seconds": {"gxi": 0.01, "ig32": 0.2}}


def test_the_summary_reports_each_method_and_the_paired_difference_from_gxi(es):
    rows = [_row("a", 0.1, 0.5), _row("b", 0.2, 0.7), _row("c", 0.0, 0.3)]
    s = es.summarise_dev(rows, n_boot=200)["herg"]
    assert s["molecules"] == 3
    assert s["methods"]["ig32"]["D"]["mean"] == pytest.approx(0.5)
    assert s["methods"]["ig32"]["D_minus_reference"]["mean"] == pytest.approx((0.4 + 0.5 + 0.3) / 3)
    assert "D_minus_reference" not in s["methods"]["gxi"]
    assert s["methods"]["ig32"]["median_seconds"] == pytest.approx(0.2)


def test_a_method_missing_for_some_molecules_gets_no_paired_difference(es):
    rows = [_row("a", 0.1, 0.5), _row("b", 0.2, 0.7)]
    del rows[1]["methods"]["ig32"], rows[1]["seconds"]["ig32"]
    s = es.summarise_dev(rows, n_boot=100)["herg"]
    assert "D_minus_reference" not in s["methods"]["ig32"]
    assert s["methods"]["ig32"]["D"]["n"] == 1


# -- blends -------------------------------------------------------------------------------

def test_zscore_has_zero_mean_and_unit_sd_and_a_constant_vector_becomes_zeros(es):
    z = es.zscore([1.0, 2.0, 3.0, 10.0])
    assert z.mean() == pytest.approx(0.0) and z.std() == pytest.approx(1.0)
    assert es.zscore([5.0, 5.0, 5.0]).tolist() == [0.0, 0.0, 0.0]


def test_a_blend_puts_parts_on_one_scale_so_a_large_unit_cannot_dominate(es):
    small = [0.1, 0.2, 0.3, 0.4]
    large = [1000.0, 2000.0, 3000.0, 4000.0]            # the same ranking in other units
    assert es.blend([small, large]) == pytest.approx(es.zscore(small))


def test_a_blend_of_opposite_rankings_is_flat(es):
    assert es.blend([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]) == pytest.approx([0.0, 0.0, 0.0])


def test_a_blend_needs_at_least_one_part(es):
    with pytest.raises(ValueError):
        es.blend([])


def test_every_blend_names_methods_that_exist(es):
    for name, parts in es.BLENDS.items():
        assert name in es.ALL_METHODS
        assert all(p in es.ALL_METHODS for p in parts)


# -- sanity gate ------------------------------------------------------------------------------

def test_the_sanity_summary_keeps_target_scope_and_method_apart(es):
    def row(scope, a, b):
        return {"smiles": "x", "target": "herg", "scope": scope,
                "rho_trained": {"gxi": a, "occ": a / 2}, "rho_null": {"gxi": b, "occ": b}}
    s = es.summarise_sanity([row("head", 0.4, 0.0), row("head", 0.2, 0.0), row("all", 0.1, 0.0)], n_boot=100)
    assert s["herg"]["head"]["gxi"]["trained_vs_random"]["mean"] == pytest.approx(0.3)
    assert s["herg"]["head"]["occ"]["trained_vs_random"]["mean"] == pytest.approx(0.15)
    assert s["herg"]["all"]["gxi"]["trained_vs_random"]["n"] == 1


def test_an_unknown_randomisation_scope_is_refused(es):
    with pytest.raises(ValueError):
        es.randomized_probe(object(), "middle", 0)


# -- matched-pair summary ---------------------------------------------------------------------------

def _pair_row(right, za, zi, aa, ai):
    return {"active": "a", "inactive": "b", "target": "herg", "ordered_right": right,
            "methods": {"ig": {"z_active": za, "z_inactive": zi, "auc_active": aa, "auc_inactive": ai}}}


def test_the_pair_summary_averages_the_two_members_then_the_pairs_and_splits_by_model_order(es):
    rows = [_pair_row(True, 1.0, 0.5, 0.8, 0.6), _pair_row(True, 0.0, 0.0, 0.5, 0.5), _pair_row(False, -1.0, -1.0, 0.2, 0.2)]
    s = es.summarise_pairs(rows, n_boot=100)
    assert s["all"]["pairs"] == 3 and s["model_ordered_right"]["pairs"] == 2
    assert s["all"]["ig"]["z"]["mean"] == pytest.approx((0.75 + 0.0 - 1.0) / 3)
    assert s["model_ordered_right"]["ig"]["z"]["mean"] == pytest.approx(0.375)
    assert s["model_ordered_right"]["ig"]["auc"]["mean"] == pytest.approx((0.7 + 0.5) / 2)


def test_a_pair_with_one_undefined_member_still_counts_through_the_other(es):
    s = es.summarise_pairs([_pair_row(True, float("nan"), 0.4, float("nan"), 0.6)], n_boot=50)
    assert s["all"]["ig"]["z"]["mean"] == pytest.approx(0.4)
