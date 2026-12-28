"""The statistics behind the token-faithfulness report are pinned here, not the model run.

The harness (`evals/xai/token_faithfulness.py`) is only worth reading if its
arithmetic is right, and a wrong rank correlation or a leaky sample would not
announce itself in the numbers. Expected values below are worked by hand.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[2] / "evals" / "xai" / "token_faithfulness.py"


@pytest.fixture(scope="module")
def tf():
    spec = importlib.util.spec_from_file_location("token_faithfulness_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- Spearman ---------------------------------------------------------------

def test_spearman_of_a_monotone_pair_is_one_and_of_a_reversed_pair_minus_one(tf):
    assert tf.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert tf.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_matches_the_closed_form_without_ties(tf):
    # rank differences d = [-1, 1, -1, 1, 0], sum d^2 = 4, rho = 1 - 6*4 / (5*24) = 0.8
    assert tf.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)


def test_spearman_gives_tied_values_the_average_rank(tf):
    # ranks of a: [1, 2.5, 2.5, 4]; of b: [1, 2, 3, 4]; Pearson of the ranks = 4.5 / sqrt(4.5 * 5)
    assert tf.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / math.sqrt(22.5))


def test_spearman_is_undefined_for_a_constant_input_or_fewer_than_four_points(tf):
    assert math.isnan(tf.spearman([1, 1, 1, 1], [1, 2, 3, 4]))
    assert math.isnan(tf.spearman([1, 2, 3], [3, 2, 1]))


def test_spearman_refuses_unequal_lengths(tf):
    with pytest.raises(ValueError):
        tf.spearman([1, 2, 3, 4], [1, 2, 3])


def test_spearman_agrees_with_scipy_when_it_is_installed(tf):
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.RandomState(3)
    a, b = rng.randn(40), rng.randn(40) + 0.4 * rng.randn(40)
    a[:6] = a[0]  # force ties
    assert tf.spearman(a, b) == pytest.approx(float(stats.spearmanr(a, b).correlation))


# -- bootstrap --------------------------------------------------------------

def test_bootstrap_drops_nan_and_says_how_many(tf):
    out = tf.bootstrap_mean([1.0, 2.0, float("nan"), 3.0], n_boot=200)
    assert out["n"] == 3 and out["n_nan"] == 1 and out["mean"] == pytest.approx(2.0)


def test_bootstrap_of_constant_values_has_a_degenerate_interval(tf):
    out = tf.bootstrap_mean([0.5] * 20, n_boot=100)
    assert out["lo"] == out["hi"] == out["mean"] == pytest.approx(0.5)


def test_bootstrap_is_reproducible_for_one_seed_and_wider_with_less_data(tf):
    rng = np.random.RandomState(0)
    x = list(rng.randn(200))
    assert tf.bootstrap_mean(x, n_boot=300, seed=7) == tf.bootstrap_mean(x, n_boot=300, seed=7)
    wide = tf.bootstrap_mean(x[:20], n_boot=1000)
    narrow = tf.bootstrap_mean(x, n_boot=1000)
    assert (wide["hi"] - wide["lo"]) > (narrow["hi"] - narrow["lo"])


def test_bootstrap_of_nothing_is_nan_not_an_error(tf):
    out = tf.bootstrap_mean([float("nan")], n_boot=10)
    assert out["n"] == 0 and math.isnan(out["mean"])


def test_a_paired_difference_pairs_molecules_and_skips_a_pair_with_a_nan(tf):
    out = tf.paired_bootstrap_diff([1.3, 2.3, float("nan"), 4.3], [1.0, 2.0, 3.0, float("nan")], n_boot=100)
    assert out["n"] == 2 and out["mean"] == pytest.approx(0.3) and out["lo"] == pytest.approx(0.3)


def test_a_paired_difference_of_identical_series_is_zero(tf):
    x = [0.1, 0.5, -0.2, 0.9, 0.3]
    assert tf.paired_bootstrap_diff(x, x, n_boot=100)["mean"] == pytest.approx(0.0)


def test_a_paired_difference_refuses_unequal_lengths(tf):
    with pytest.raises(ValueError):
        tf.paired_bootstrap_diff([1.0, 2.0], [1.0], n_boot=10)


# -- sampling ---------------------------------------------------------------

def test_draw_sample_is_deterministic_and_independent_of_input_order(tf):
    pool = [f"mol{i}" for i in range(100)]
    a = tf.draw_sample(pool, n=20, seed=5)
    assert a == tf.draw_sample(list(reversed(pool)), n=20, seed=5)
    assert a != tf.draw_sample(pool, n=20, seed=6)


def test_draw_sample_never_returns_an_excluded_molecule_and_refuses_to_run_short(tf):
    pool = [f"mol{i}" for i in range(30)]
    banned = pool[:10]
    drawn = tf.draw_sample(pool, n=20, seed=1, exclude=banned)
    assert len(set(drawn)) == 20 and not set(drawn) & set(banned)
    with pytest.raises(ValueError):
        tf.draw_sample(pool, n=21, seed=1, exclude=banned)


def test_the_exploratory_sample_is_rebuilt_without_salts_or_panel_molecules(tf):
    panel = [f"panel{i}" for i in range(5)]
    test = [f"m{i}" for i in range(400)] + ["a.b", "c.d"] + panel
    rebuilt = tf.exploratory_sample(test, panel)
    assert rebuilt[:5] == panel
    extra = rebuilt[5:]
    assert len(extra) == tf.EXPLORATORY_N == 150
    assert not any("." in s for s in extra) and not set(extra) & set(panel)
    assert rebuilt == tf.exploratory_sample(test, panel)


# -- tokens and top-k -------------------------------------------------------

def test_atom_tokens_start_with_a_letter_or_a_bracket(tf):
    smiles = "C[nH]c1(=O)Cl"
    starts = {"C": 0, "[nH]": 1, "c": 5, "(": 7, "=": 8, "1": 6, "Cl": 11}
    assert tf.is_atom_token(smiles, starts["C"])
    assert tf.is_atom_token(smiles, starts["[nH]"])
    assert tf.is_atom_token(smiles, starts["c"])
    assert not tf.is_atom_token(smiles, starts["("])
    assert not tf.is_atom_token(smiles, starts["="])
    assert not tf.is_atom_token(smiles, starts["1"])
    assert tf.is_atom_token(smiles, starts["Cl"])


def test_top_k_picks_the_largest_signed_values_and_breaks_ties_by_position(tf):
    assert tf.top_k([0.1, 0.9, -5.0, 0.9, 0.3], 3) == [1, 3, 4]
    assert tf.top_k([1.0, 2.0], 5) == [1, 0]


def test_completeness_gap_is_relative_and_undefined_without_a_target(tf):
    assert tf.completeness_gap(1.9, f_x=2.0, f_baseline=0.0) == pytest.approx(0.05)
    assert tf.completeness_gap(2.0, f_x=2.0, f_baseline=0.0) == pytest.approx(0.0)
    assert math.isnan(tf.completeness_gap(0.3, f_x=1.0, f_baseline=1.0))


# -- aggregation ------------------------------------------------------------

def _method(rho_mask, topk_mask):
    block = {name: rho_mask for name in ("rho_mask_all", "rho_attn_all", "rho_mask_atoms",
                                          "rho_attn_atoms", "rho_mask_mag_all", "rho_attn_mag_all")}
    block["topk"] = {str(k): {"mask": topk_mask, "attn": topk_mask} for k in (1, 3, 5)}
    return block


def _row(smiles, ig_rho, gxi_rho, ig_topk):
    return {
        "smiles": smiles, "target": "herg", "n_tok": 20, "n_atom_tok": 12, "f0": 0.1,
        "methods": {"grad_x_input": _method(gxi_rho, 0.0), "integrated_gradients": _method(ig_rho, ig_topk),
                    "ig_pad": _method(ig_rho, ig_topk), "random": _method(0.0, 0.0)},
        "random_effect": {str(k): {"mask": 0.0, "attn": 0.0} for k in (1, 3, 5)},
        "ig_completeness_gap": {"integrated_gradients": 0.04, "ig_pad": 0.06},
    }


def test_the_summary_reports_the_paired_difference_and_the_win_rate_against_random(tf):
    rows = [_row("a", 0.5, 0.2, 0.3), _row("b", 0.6, 0.1, 0.2), _row("c", 0.4, 0.3, -0.1)]
    s = tf.summarise_rows(rows, n_boot=200)["herg"]
    assert s["molecules"] == 3
    assert s["integrated_gradients"]["rho_mask_all"]["mean"] == pytest.approx(0.5)
    diff = s["paired"]["integrated_gradients_minus_grad_x_input|rho_mask_all"]["mean"]
    assert diff == pytest.approx((0.3 + 0.5 + 0.1) / 3)
    assert s["integrated_gradients"]["topk3_minus_random_mask"]["mean"] == pytest.approx((0.3 + 0.2 - 0.1) / 3)
    assert s["integrated_gradients"]["topk3_win_rate_mask"] == pytest.approx(2 / 3)
    assert s["grad_x_input"]["topk3_win_rate_mask"] == 0.0  # zero is not a win
    assert s["ig_completeness_gap"]["ig_pad"]["mean"] == pytest.approx(0.06)


def test_the_summary_keeps_targets_apart(tf):
    a = _row("a", 0.5, 0.2, 0.3)
    b = _row("b", 0.1, 0.1, 0.0)
    b["target"] = "tox21:NR-AR"
    s = tf.summarise_rows([a, b], n_boot=50)
    assert set(s) == {"herg", "tox21:NR-AR"} and s["herg"]["molecules"] == 1
