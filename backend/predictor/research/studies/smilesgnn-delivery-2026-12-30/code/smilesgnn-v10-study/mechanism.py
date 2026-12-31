"""Matched controls for the similarity gate, post-processing and real masked ICM.

Names with 'batch' in them are transductive diagnostics, never deployment scores.
The 'raw' predictor for one row uses no other holdout molecule. All fits are
within p2 or p3 train rows. No global class statistics, no test labels.
"""
from kernel_audit import (WS, V3, V8, HERE, inputs, graph_kernels, ridge, rbf, v8, np, pd,
                   linalg, sparse, time, argparse, Path, threadpool_limits, graph_arrays)
from scipy.sparse.linalg import LinearOperator, cg
from scipy.stats import rankdata
from sklearn.preprocessing import QuantileTransformer


def task_cov(y):
    k = y.shape[1]
    c = np.eye(k)
    for a in range(k):
        for b in range(a):
            ok = np.isfinite(y[:, a]) & np.isfinite(y[:, b])
            if ok.sum() > 20:
                v = np.corrcoef(y[ok, a], y[ok, b])[0, 1]
                if np.isfinite(v):
                    c[a, b] = c[b, a] = max(0, v)
    omega = 0.5 * np.eye(k) + 0.5 * c
    if np.linalg.eigvalsh(omega).min() <= 0:
        raise ValueError("Task matrix not positive definite. Inspect before using.")
    return omega


def weights(y):
    """Each observed class gets total weight n_obs/2 per task."""
    obs = np.isfinite(y)
    p = np.nanmean(y, 0)
    assert ((p > 0) & (p < 1)).all()
    w = np.where(y == 1, .5/p, .5/(1-p))
    np.testing.assert_allclose((w*obs).sum(0), obs.sum(0))
    return w


def solve_observed(k, v, y, omega, *, joint=True):
    """Both ST and ICM use exactly the same K, masks, centered y and weights.

    P selects observed label positions in molecule-major order. The product
    P (K kron Omega) P.T is implemented by (K @ filled_coeff) @ Omega.T.
    ST is an exact block preconditioner, not mean imputation. Only alpha's
    unobserved entries are zero, never the missing labels.
    """
    assert k.shape == (len(y), len(y)) and v.shape[1] == len(y)
    w, mask = weights(y), np.isfinite(y)
    d = 1 / w[mask]
    rhs = y[mask] - .5
    factors = []
    for j in range(y.shape[1]):
        ix = np.flatnonzero(mask[:, j])
        gram = k[np.ix_(ix, ix)].T
        gram[np.diag_indices_from(gram)] += 1 / w[ix, j]
        factors.append((ix, linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)))

    def embed(a):
        x = np.zeros_like(y, dtype=float)
        x[mask] = a
        return x

    def precond(a):
        x = embed(a)
        for j, (ix, factor) in enumerate(factors):
            x[ix, j] = linalg.cho_solve(factor, x[ix, j], check_finite=False)
        return x[mask]

    def op(a):
        return ((k @ embed(a)) @ omega.T)[mask] + d*a

    initial = precond(rhs)
    st = v @ embed(initial)
    if not joint:
        return st
    ev = np.linalg.eigvalsh(omega)
    np.testing.assert_allclose(omega, omega.T)
    assert ev.min() > 0
    shape = (len(rhs), len(rhs))
    a = LinearOperator(shape, matvec=op, dtype=float)
    m = LinearOperator(shape, matvec=precond, dtype=float)
    steps = []
    coef, status = cg(a, rhs, x0=initial, M=m, rtol=1e-8, atol=0., maxiter=150,
                      callback=lambda _: steps.append(1))
    rel = np.linalg.norm(op(coef)-rhs) / np.linalg.norm(rhs)
    if status != 0 or rel > 2e-8:
        raise ArithmeticError((status, rel))
    joint_score = (v @ embed(coef)) @ omega.T
    return st, joint_score, dict(observed=len(rhs), min_eig=ev[0], max_eig=ev[-1],
                                 iters=len(steps), relative_error=rel)


def ranks(z):
    return rankdata(z, axis=0) / len(z)


def tan(x):
    x = np.asarray(x, dtype=float)
    a = np.einsum("ij,ij->i", x, x)
    dot = x @ x.T
    for j in range(0, len(x), 256):
        sl = slice(j, j+256)
        dot[sl] /= np.maximum(a[sl, None] + a[None, :] - dot[sl], 1e-12)
    return dot


def hashed_wl(ds):
    """Repeat the member's finite-bucket representation, not an injective WL hash."""
    n, nodes, adj, _ = graph_arrays(ds)
    row = np.repeat(np.arange(len(n)), n)
    x = np.zeros((len(n), 2048), dtype=float)
    h = [hash(tuple(r)) for r in nodes[:, [0, 2, 3, 4, 5, 6]].tolist()]
    for r in range(3):
        if r:
            h = [hash((r, h[i], tuple(sorted((b[0], h[j]) for j, b in nb)))) for i, nb in enumerate(adj)]
        np.add.at(x, (row, np.asarray(h, dtype=np.int64) % 2048), 1.)
    np.testing.assert_array_equal(x.sum(1), n*3)
    return tan(np.log1p(x))


def tox_kernels():
    """Counts and MACCS are label-free. CDF, medians are fit in a fold."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.warning")
    x = pd.read_csv(V3 / "data/splits/tox21_train.csv", usecols=["smiles"])
    canon = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in x.smiles]
    with np.load(WS / "checkpoint-eval-2026-12-28/out/feats.npz", allow_pickle=False) as z:
        assert z["tox21_train_ok"].all()
        np.testing.assert_array_equal(canon, z["tox21_train_can"])
        k = 0.45*tan(np.log1p(z["tox21_train_cnt"].astype(float)))
        k += 0.15*tan(z["tox21_train_maccs"])
        desc = np.clip(z["tox21_train_desc"].astype(float), -1e6, 1e6)
    return k, desc


def qrbf(x, tr):
    med = np.nanmedian(x[tr], 0)
    values = np.where(np.isnan(x), med, x)
    z = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=0)
    h = z.fit(values[tr]).transform(values)
    assert np.isfinite(h).all()
    diag = np.einsum("ij,ij->i", h, h)
    mat = h @ h.T
    mat *= -2.
    mat += diag[:, None]
    mat += diag[None, :]
    np.maximum(mat, 0., out=mat)
    mat /= -2 * h.shape[1]
    return np.exp(mat, out=mat)


def gate_models(out, tag, net, ker, sim):
    w = 0.5*sim[:, None]**2
    assert w.min() >= 0 and w.max() <= .50000001
    for variant, a, b in (("batch", ranks(net), ranks(ker)), ("raw", net, ker)):
        out[tag+"_"+variant+"_gate"] = (1.-w)*a + w*b
        out[tag+"_"+variant+"_equal"] = (a + b) / 2


def fold_models(ds, f, cache, tr, ev, y, desc, gp, wh, mk, raw):
    net = cache.spec(ds, "dist_C_hard" if ds=="herg" else "ft_joint_TRcnn", f)[1].astype(float)
    out = {"N": net}
    diagnostics = []
    if ds == "herg":
        wl = ridge(wh, tr, ev, y, .5)
    else:
        wl = solve_observed(wh[np.ix_(tr, tr)], wh[np.ix_(ev, tr)], y[tr], None, joint=False) + .5
    out["WL"] = wl
    gate_models(out, "WL", net, wl, wh[np.ix_(ev, tr)].max(1))
    if ds == "herg":
        kd = cache.spec(ds, "dist_C_ens", f)[1].astype(float)
        gp2 = ridge(gp, tr, ev, y, 2)
        out["KD8"] = kd
        gate_models(out, "GP", kd, gp2, gp[np.ix_(ev, tr)].max(1)/2.)
        out["C8_GP2"] = (net+gp2)/2
        return out, diagnostics
    omega = task_cov(y[tr])
    comp = cache.spec(ds, "ft_joint_comp_TRcnn", f)[1].astype(float)
    rf = cache.spec(ds, "RF", f)[1].astype(float)
    out["comp"], out["RF_comp"] = comp, (comp+rf)/2
    out["RF_N"] = (net+rf)/2
    for name in ("MK", "GPD"):
        k = (mk + .40*qrbf(raw, tr)) if name == "MK" else (gp + rbf(desc, tr))/3.
        st, icm, diag = solve_observed(k[np.ix_(tr, tr)], k[np.ix_(ev, tr)], y[tr], omega)
        del k
        diagnostics.append(dict(kernel=name, **diag))
        out[name+"_ST"] = st + .5
        out[name+"_ICM"] = icm + .5
        out[name+"_ICM_comp"] = .65*comp + .35*(icm+.5)
        if name == "MK":
            post = ((st-st.mean(0))/(st.std(0)+1e-8)) @ omega.T
            out["MK_post_batch"] = post
            out["MK_post_raw"] = st @ omega.T
            out["MK_post_N_batch"] = .65*ranks(net) + .35*ranks(post)
            out["MK_ST_N_batch"] = .65*ranks(net) + .35*ranks(st)
            out["MK_ICM_N_batch"] = .65*ranks(net) + .35*ranks(icm)
            out["MK_ICM_N"] = .65*net + .35*(icm+.5)
            out["MK_ST_comp"] = .65*comp + .35*(st+.5)
    return out, diagnostics


COMMON = [("WL_batch_gate", "N"), ("WL_batch_gate", "WL_batch_equal"), ("WL_raw_gate", "N"),
          ("WL_raw_gate", "WL_raw_equal")]
CONTRASTS = {
    "herg": [("GP_raw_gate", "GP_raw_equal"), ("GP_raw_gate", "KD8"),
             ("GP_batch_gate", "GP_batch_equal"), ("C8_GP2", "N"), ("WL_batch_gate", "KD8")],
    "tox21": [("MK_post_batch", "MK_ST"), ("MK_post_raw", "MK_ST"), ("MK_post_N_batch", "N"),
              ("MK_post_N_batch", "MK_ST_N_batch"), ("MK_ICM", "MK_ST"), ("GPD_ICM", "GPD_ST"),
              ("MK_ICM_N_batch", "MK_post_N_batch"), ("MK_ICM_N", "N"),
              ("MK_ICM_comp", "comp"), ("MK_ICM_comp", "MK_ST_comp"),
              ("MK_ICM_comp", "RF_comp"), ("GPD_ICM_comp", "comp"), ("GPD_ICM_comp", "RF_comp")],
}


def run(ds, args):
    t0 = time.monotonic()
    y, group, parent, desc, _ = inputs(ds)
    gp, wh = graph_kernels(ds), hashed_wl(ds)
    mk, raw = tox_kernels() if ds == "tox21" else (None, None)
    print(ds, "kernels ready", round(time.monotonic()-t0, 1), flush=True)
    data, summary, diffs, solves = [], [], [], []
    pairs = COMMON + CONTRASTS[ds]
    boot_names = {k for p in pairs for k in p}
    for part in ("p2", "p3"):
        fold = v8.meta()[ds+"_"+part]
        cache = v8.Cache(V8 / "runs" / part / "pred", part)
        point, boot = {}, {}
        for f in range(v8.NFOLDS[ds]):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            assert set(group[tr]).isdisjoint(group[ev]) and set(parent[tr]).isdisjoint(parent[ev])
            out, checks = fold_models(ds, f, cache, tr, ev, y, desc, gp, wh, mk, raw)
            for q in checks:
                solves.append(dict(part=part, fold=f, **q))
            w = v8.scaffold_weights(group[ev], args.draws, 2718+f)
            for name, s in out.items():
                assert s.shape == y[ev].shape and np.isfinite(s).all()
                m = v8.task_metrics(y[ev], s).mean(0)
                point.setdefault(name, []).append(m[:2])
                data.append(dict(dataset=ds, part=part, fold=f, n_train=len(tr), n_hold=len(ev),
                                 model=name, auroc=m[0], ap=m[1]))
                if name in boot_names:
                    boot.setdefault(name, []).append(v8.weighted_auc(y[ev], s, w).mean(0))
            print(ds, part, f, "s", round(time.monotonic()-t0, 1), "CG", [q["iters"] for q in checks], flush=True)
        for name, rows in point.items():
            auc, ap = np.mean(rows, 0)
            summary.append(dict(dataset=ds, part=part, model=name, auroc=auc, ap=ap))
        for left, right in pairs:
            delta = np.subtract(point[left], point[right])
            vals = np.subtract(boot[left], boot[right]).mean(0)
            ok = np.isfinite(vals)
            lo, hi = np.quantile(vals[ok], [.025, .975])
            diffs.append(dict(dataset=ds, part=part, contrast=left+" - "+right,
                              delta_auroc=delta[:, 0].mean(), delta_ap=delta[:, 1].mean(),
                              fold_wins=int((delta[:, 0] > 0).sum()), ci_low=lo, ci_high=hi,
                              valid_draws=ok.sum(), draws=len(ok)))
        print(pd.DataFrame(diffs).query("part == @part").round(6).to_string(index=False), flush=True)
    for name, rows in (("scores", summary), ("contrasts", diffs), ("folds", data), ("solves", solves)):
        if rows:
            pd.DataFrame(rows).to_csv(args.out / f"mechanism_{ds}_{name}.csv", float_format="%.12g", index=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable input checks with -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", nargs="+", choices=["herg", "tox21"], default=["herg", "tox21"])
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=HERE / "tables")
    args = p.parse_args()
    if args.draws < 100 or not (1 <= args.threads <= 8):
        p.error("Use at least 100 draws, 1-8 CPU threads")
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        for ds in args.dataset:
            run(ds, args)
