"""Portable integrity check of aggregate CSV tables. No molecular data required."""
from pathlib import Path
import numpy as np
import pandas as pd


def check(root):
    if not __debug__:
        raise RuntimeError("Run without -O")
    gates = pd.read_csv(root / "v9_gates.csv")
    assert len(gates) == 10 and not gates.duplicated(["round","dataset","contrast"]).any()
    assert (gates.ci_low < 0).all() and (gates.ci_high > 0).all()
    positive = gates[gates.delta_auroc >= .005]
    assert positive[["dataset","contrast"]].values.tolist() == [["tox21","v9_M_C - v9_M_A"]]
    print("Original G1/G2: 10 contrasts, one point estimate >= 0.005, all CIs include 0.")
    all_scores = {}
    for prefix, nf, n in (("herg", 5, 9411), ("tox21", 3, 6258), ("transfer", 5, 9411),
                          ("mechanism_herg", 5, 9411), ("mechanism_tox21", 3, 6258), ("memory", 5, 9411)):
        folds, scores, contrasts = [pd.read_csv(root / f"{prefix}_{kind}.csv")
                                    for kind in ("folds", "scores", "contrasts")]
        assert set(folds.part) == {"p2", "p3"}
        assert not folds.duplicated(["part", "fold", "model"]).any()
        assert not scores.duplicated(["part", "model"]).any()
        assert not contrasts.duplicated(["part", "contrast"]).any()
        group = folds.groupby(["part", "model"])
        refs = scores.set_index(["part", "model"]).sort_index()
        assert len(folds) == nf * len(refs) and group.size().eq(nf).all()
        assert folds.fold.between(0, nf-1).all()
        if prefix != "transfer":
            assert group.n_hold.sum().eq(n).all() and (folds.n_hold + folds.n_train).eq(n).all()
        else:
            assert (folds.train_rows_touched <= folds.n_train).all() and (folds.inner_edges > 0).all()
            for r in folds.itertuples():
                base = folds[(folds.part == r.part) & (folds.fold == r.fold) & (folds.model == r.anchor)]
                assert len(base) == 1
                np.testing.assert_allclose(r.auroc - base.auroc.iloc[0], r.credit_gain - r.credit_loss, atol=2e-10)
        vals = group[["auroc", "ap"]].mean().sort_index()
        assert refs.index.equals(vals.index)
        np.testing.assert_allclose(vals.to_numpy(), refs[["auroc", "ap"]].to_numpy(), atol=2e-10, rtol=0)
        assert ((vals >= 0) & (vals <= 1)).all().all()
        for r in contrasts.itertuples():
            l, h = r.contrast.split(" - ")
            a = folds[folds.part == r.part].pivot(index="fold", columns="model", values="auroc")
            assert (a[l] > a[h]).sum() == r.fold_wins
            np.testing.assert_allclose(vals.loc[r.part, l] - vals.loc[r.part, h],
                                       [r.delta_auroc, r.delta_ap], atol=2e-10, rtol=0)
            assert -1 <= r.ci_low <= r.ci_high <= 1
            if hasattr(r, "valid_draws"):
                assert 0 < r.valid_draws <= r.draws
        all_scores[prefix] = vals
        print(prefix, len(folds), "fold rows,", len(refs), "means,", len(contrasts), "contrasts: OK")
    overlap = all_scores["herg"].index.intersection(all_scores["transfer"].index)
    assert len(overlap) >= 10
    np.testing.assert_allclose(all_scores["herg"].loc[overlap], all_scores["transfer"].loc[overlap], atol=2e-10, rtol=0)
    # Two mathematically identical encodings differ in the summation order
    # of norms at machine precision. Tied positives can change AP, not AUROC.
    pcheck = pd.read_csv(root / "precision.csv")
    assert len(pcheck) == 10 and not pcheck.duplicated(["part","fold"]).any()
    assert (pcheck.max_kernel_diff < 1e-12).all() and (pcheck.max_score_diff < 1e-11).all()
    assert (pcheck.changed_cross_label == 0).all() and (pcheck.delta_ap_round9.abs() < 1e-12).all()
    print("Independent encoders, maximum absolute score difference:", pcheck.max_score_diff.max())
    for p in ("p2", "p3"):
        for arm, ref, alt in (("GP","herg","GP2"), ("C_GP","mechanism_herg","C8_GP2"),
                              ("KD_C_GP","transfer","KD8_GP2")):
            observed = all_scores[ref].loc[p, alt] - all_scores["memory"].loc[p, arm]
            measured = pcheck[pcheck.part == p][["delta_auc","delta_ap"]].mean().values if arm == "GP" else [0,0]
            np.testing.assert_allclose(observed, measured, atol=2e-10, rtol=0)
        np.testing.assert_allclose(all_scores["mechanism_herg"].loc[p, "GP_raw_equal"],
                                   all_scores["transfer"].loc[p, "KD8_GP2"], atol=2e-10, rtol=0)
        np.testing.assert_allclose(all_scores["mechanism_herg"].loc[p, "N"],
                                   all_scores["herg"].loc[p, "C8"], atol=2e-10, rtol=0)
        np.testing.assert_allclose(all_scores["mechanism_tox21"].loc[p, "comp"],
                                   all_scores["tox21"].loc[p, "comp"], atol=2e-10, rtol=0)
    diag = pd.read_csv(root / "mechanism_tox21_solves.csv")
    assert len(diag) == 12 and not diag.duplicated(["part", "fold", "kernel"]).any()
    assert (diag.min_eig > 0).all() and (diag.relative_error < 2e-8).all()
    print("12 masked ICM solves: OK. Max relative residual:", diag.relative_error.max())
    memseeds = pd.read_csv(root / "memory_seeds.csv")
    assert len(memseeds) == 2*5*3*12 and not memseeds.duplicated(["part", "fold", "seed", "model"]).any()
    byseed = memseeds.groupby(["part","seed","model"]).auroc.mean().unstack()
    for r in pd.read_csv(root / "memory_contrasts.csv").itertuples():
        l, h = r.contrast.split(" - ")
        assert ((byseed.loc[r.part, l] - byseed.loc[r.part, h]) > 0).sum() == r.seeds_pos
    seeds = pd.read_csv(root / "herg_seeds.csv")
    assert len(seeds) == 2*5*3*4 and not seeds.duplicated(["part", "fold", "seed", "model"]).any()
    assert set(seeds.seed) == {0, 1, 2}
    d = seeds.groupby(["part", "seed", "model"]).auroc.mean().unstack()
    print("KD8_GPD minus KD8 by individual seed:")
    print((d.KD8_GPD - d.KD8).round(6).to_string())
    print("Aggregate consistency only; no refitting, no new test claims.")


if __name__ == "__main__":
    check(Path(__file__).resolve().parent / "tables")
