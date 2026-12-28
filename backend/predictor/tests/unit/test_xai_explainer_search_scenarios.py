"""The scenario features added to the explainer search on 2026-12-28 (parametric method names,
window occlusion, stable random streams, shards, the second D). The model run is not tested here.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[2] / "evals" / "xai" / "explainer_search.py"


@pytest.fixture(scope="module")
def es():
    spec = importlib.util.spec_from_file_location("explainer_search_scenarios_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- method names ----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["gxi", "ig32", "eg256", "occ_eg", "kshap_mask", "occ_all", "occ_ig", "random",
                                  "eg512", "eg_perm128", "ig64", "ig256", "kshap512", "kshap16", "occ_span2",
                                  "occ_span6", "eg8192", "occ_span"])
def test_these_names_are_known_methods(es, name):
    assert es.is_known_method(name)


@pytest.mark.parametrize("name", ["", "foo", "ig4", "ig300", "ig", "eg0", "eg9000", "kshap513", "kshap8", "kshap",
                                  "occ_span1", "occ_span7", "eg_perm", "EG64", "eg64x"])
def test_these_names_are_not(es, name):
    assert not es.is_known_method(name)


def test_parametric_names_split_into_family_and_number(es):
    assert es.parse_parametric("eg256") == ("eg", 256)
    assert es.parse_parametric("eg_perm64") == ("eg_perm", 64)
    assert es.parse_parametric("ig32") == ("ig", 32)
    assert es.parse_parametric("kshap512") == ("kshap", 512)
    assert es.parse_parametric("kshap_mask") is None
    assert es.window_size("occ_span3") == 3 and es.window_size("occ_mask") is None


def test_every_part_of_every_blend_is_a_known_method(es):
    for blend, parts in es.BLENDS.items():
        assert es.is_known_method(blend)
        assert all(es.is_known_method(p) for p in parts), blend


# -- window occlusion ------------------------------------------------------------------

def test_a_window_of_one_returns_the_effects_themselves(es):
    eff = [0.3, -0.1, 0.5, 0.0]
    assert np.allclose(es.span_scores(eff, 4, 1), eff)


def test_window_two_gives_each_token_the_mean_of_the_windows_that_cover_it(es):
    # tokens 0..3, windows (0,1) (1,2) (2,3) with effects a, b, c
    a, b, c = 1.0, 3.0, 5.0
    s = es.span_scores([a, b, c], 4, 2)
    assert np.allclose(s, [a, (a + b) / 2, (b + c) / 2, c])


def test_window_three_on_five_tokens(es):
    a, b, c = 3.0, 6.0, 12.0  # windows (0-2) (1-3) (2-4)
    s = es.span_scores([a, b, c], 5, 3)
    assert np.allclose(s, [a, (a + b) / 2, (a + b + c) / 3, (b + c) / 2, c])


def test_constant_window_effects_give_constant_scores(es):
    assert np.allclose(es.span_scores([0.7] * 5, 7, 3), 0.7)


def test_window_effects_of_the_wrong_length_are_refused(es):
    with pytest.raises(ValueError):
        es.span_scores([1.0, 2.0], 4, 2)
    with pytest.raises(ValueError):
        es.span_scores([1.0], 2, 3)


# -- random streams ----------------------------------------------------------------------

def test_a_stream_depends_on_seed_molecule_and_tag_only(es):
    a = es.method_rng(20261229, 7, "eg64|herg").randn(5)
    b = es.method_rng(20261229, 7, "eg64|herg").randn(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, es.method_rng(20261229, 8, "eg64|herg").randn(5))
    assert not np.array_equal(a, es.method_rng(20261229, 7, "eg128|herg").randn(5))
    assert not np.array_equal(a, es.method_rng(20261230, 7, "eg64|herg").randn(5))


def test_a_large_molecule_index_still_gives_a_valid_seed(es):
    es.method_rng(2 ** 31, 10 ** 9, "draws").randn(2)


# -- shards ------------------------------------------------------------------------------

def test_merging_shards_keeps_the_first_row_for_each_molecule_and_target(es):
    r = lambda s, t, v: {"smiles": s, "target": t, "v": v}  # noqa: E731
    merged = es.merge_rows([[r("A", "herg", 1), r("B", "herg", 2)], [r("B", "herg", 99), r("C", "herg", 3)]])
    assert [(x["smiles"], x["v"]) for x in merged] == [("A", 1), ("B", 2), ("C", 3)]


def test_the_same_molecule_with_two_targets_is_kept_twice(es):
    r = lambda s, t: {"smiles": s, "target": t}  # noqa: E731
    assert len(es.merge_rows([[r("A", "tox21:NR-AR")], [r("A", "tox21:SR-MMP")]])) == 2


# -- chunked expected gradients ---------------------------------------------------------------

def test_chunking_expected_gradients_changes_nothing(es):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    W, v = torch.randn(6, 4, generator=g), torch.randn(4, generator=g)

    class Model:
        def zero_grad(self, set_to_none=True):
            pass

    class Probe:
        def __init__(self):
            self.torch, self.model = torch, Model()

        def cls(self, embeds, attention):
            return torch.tanh(embeds.sum(1) @ W)

        def logit(self, cls, head, task_index):
            return cls @ v

    T, S = 9, 50
    E = torch.randn(1, T, 6, generator=g)
    A = torch.ones(1, T, dtype=torch.long)
    base = torch.randn(S, T, 6, generator=g)
    alpha = torch.rand(S, 1, 1, generator=g)
    whole = es._eg_core(Probe(), E, A, "herg", None, base, alpha, chunk=1000)
    chunked = es._eg_core(Probe(), E, A, "herg", None, base, alpha, chunk=7)
    assert np.allclose(whole, chunked, atol=1e-6)
    assert whole.shape == (T,)


# -- the second D in the summary ----------------------------------------------------------------

def _row(smiles, d_gxi, d_x, dm_gxi=None, dm_x=None):
    m = {"gxi": {"D": d_gxi, "rho_mask": 0.1, "rho_attn": 0.1}, "x": {"D": d_x, "rho_mask": 0.2, "rho_attn": 0.2}}
    if dm_gxi is not None:
        m["gxi"]["D_mask"], m["x"]["D_mask"] = dm_gxi, dm_x
    return {"smiles": smiles, "target": "herg", "methods": m, "seconds": {"gxi": 0.01, "x": 0.1}}


def test_the_summary_reports_the_second_d_and_its_paired_difference_when_every_row_has_it(es):
    rows = [_row(f"M{i}", 0.2 + 0.01 * i, 1.0 + 0.01 * i, 0.3, 0.9) for i in range(12)]
    s = es.summarise_dev(rows, n_boot=200)["herg"]["methods"]
    assert s["x"]["D_mask"]["mean"] == pytest.approx(0.9)
    assert s["x"]["D_mask_minus_reference"]["mean"] == pytest.approx(0.6)


def test_the_summary_leaves_the_second_d_out_when_a_row_lacks_it(es):
    rows = [_row("A", 0.2, 1.0, 0.3, 0.9), _row("B", 0.2, 1.0)]
    s = es.summarise_dev(rows, n_boot=100)["herg"]["methods"]
    assert "D_mask" not in s["x"] and "D_mask" not in s["gxi"]


# -- the confirmation pool ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pool_module():
    path = MODULE.parent / "make_confirm_pool.py"
    spec = importlib.util.spec_from_file_location("make_confirm_pool_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_pool_drops_salts_banned_used_and_duplicates_and_keeps_order(pool_module):
    test = ["C", "CC", "CC.Cl", "CCC", "CCCC", "CC", "CCCCC"]
    assert pool_module.pool_after_exclusions(test, banned=["C"], used=["CCC"]) == ["CC", "CCCC", "CCCCC"]


def test_used_molecules_are_read_from_every_rows_file(pool_module, tmp_path):
    (tmp_path / "a.rows.jsonl").write_text('{"smiles": "CC", "target": "herg"}\n{"smiles": "CCC", "target": "herg"}\n')
    (tmp_path / "b.rows.jsonl").write_text('{"smiles": "CCCC", "target": "tox21:NR-AR"}\n\n')
    (tmp_path / "a.rows.meta.json").write_text('{"smiles": "IGNORED"}')
    assert pool_module.used_smiles(tmp_path) == {"CC", "CCC", "CCCC"}


# -- reading rounds -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rr():
    path = MODULE.parent / "read_rounds.py"
    spec = importlib.util.spec_from_file_location("read_rounds_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_which_references_a_method_is_built_from(rr):
    assert rr.uses("occ_mask") == {"mask"} and rr.uses("occ_attn") == {"attn"}
    assert rr.uses("kshap512") == {"mask"} and rr.uses("occ_span3") == {"mask"}
    assert rr.uses("occ_avg") == {"mask", "attn"} and rr.uses("occ_ig") == {"mask", "attn"}
    assert rr.uses("ig32") == set() and rr.uses("eg256") == set() and rr.uses("gxi") == set()


def test_only_expected_gradients_and_blends_with_them_are_aligned_with_d(rr):
    assert rr.d_aligned("eg64") and rr.d_aligned("eg512") and rr.d_aligned("occ_eg") and rr.d_aligned("occ_eg256")
    assert rr.d_aligned("eg_perm64") and rr.d_aligned("occ_egperm")
    assert not rr.d_aligned("ig128") and not rr.d_aligned("occ_avg") and not rr.d_aligned("occ_mask")
    assert not rr.d_aligned("gxi") and not rr.d_aligned("kshap512") and not rr.d_aligned("occ_ig")


def _write(tmp_path, name, method_values, stable=False, n=20):
    import json as _json
    rows = []
    for i in range(n):
        rows.append({"smiles": f"M{i}", "target": "herg",
                     "methods": {m: dict(v, D_mask=v["D"]) for m, v in method_values.items()}, "seconds": {}})
    path = tmp_path / f"{name}.rows.jsonl"
    path.write_text("".join(_json.dumps(r) + "\n" for r in rows))
    path.with_suffix(".meta.json").write_text(_json.dumps({"stable_draws": stable, "n": n, "seed": 1, "split_csv": "x"}))
    return str(path)


def test_the_circular_columns_are_not_read_and_the_others_are(rr, tmp_path):
    f = _write(tmp_path, "a", {"occ_mask": {"D": 1.0, "rho_mask": 1.0, "rho_attn": 0.7},
                               "ig32": {"D": 0.5, "rho_mask": 0.4, "rho_attn": 0.3}}, stable=True)
    c = rr.compare(rr.load_index([f], "herg"), "occ_mask", "ig32", paths=[f], n_boot=100)["columns"]
    assert c["rho_mask"] == {"circular": True}
    assert c["rho_attn"]["diff"]["mean"] == pytest.approx(0.4)
    assert c["D"]["diff"]["mean"] == pytest.approx(0.5) and c["D_mask"]["diff"]["mean"] == pytest.approx(0.5)


def test_d_from_two_files_is_not_read_unless_both_used_stable_draws_on_the_same_sample(rr, tmp_path):
    a = _write(tmp_path, "a", {"ig32": {"D": 0.5, "rho_mask": 0.4, "rho_attn": 0.3}})
    b = _write(tmp_path, "b", {"eg256": {"D": 0.9, "rho_mask": 0.5, "rho_attn": 0.5}})
    c = rr.compare(rr.load_index([a, b], "herg"), "eg256", "ig32", paths=[a, b], n_boot=100)["columns"]
    assert c["D"] == {"unpaired": True}
    assert c["rho_attn"]["diff"]["mean"] == pytest.approx(0.2)  # the draw-free columns are still compared
    a2 = _write(tmp_path, "a2", {"ig32": {"D": 0.5, "rho_mask": 0.4, "rho_attn": 0.3}}, stable=True)
    b2 = _write(tmp_path, "b2", {"eg256": {"D": 0.9, "rho_mask": 0.5, "rho_attn": 0.5}}, stable=True)
    c2 = rr.compare(rr.load_index([a2, b2], "herg"), "eg256", "ig32", paths=[a2, b2], n_boot=100)["columns"]
    assert c2["D"]["diff"]["mean"] == pytest.approx(0.4) and c2["D"]["note"] == "aligned"


def test_the_first_file_that_has_a_method_wins(rr, tmp_path):
    a = _write(tmp_path, "a", {"gxi": {"D": 0.1, "rho_mask": 0.1, "rho_attn": 0.1}})
    b = _write(tmp_path, "b", {"gxi": {"D": 9.9, "rho_mask": 9.9, "rho_attn": 9.9},
                               "ig32": {"D": 0.5, "rho_mask": 0.4, "rho_attn": 0.3}})
    idx = rr.load_index([a, b], "herg")
    assert idx["M0"]["gxi"][0]["D"] == 0.1 and idx["M0"]["gxi"][1] == 0


def test_too_few_shared_molecules_give_no_columns(rr, tmp_path):
    a = _write(tmp_path, "a", {"gxi": {"D": 0.1, "rho_mask": 0.1, "rho_attn": 0.1}}, n=3)
    assert rr.compare(rr.load_index([a], "herg"), "gxi", "gxi", paths=[a])["columns"] == {}
