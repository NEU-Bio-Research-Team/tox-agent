"""Pair-disagreement distillation into a frozen-encoder linear head. hERG train only.

No neural training or tuning. Inputs to the projected heads at inference are
the existing A8 prediction and the frozen joint encoder, never the teacher.
"""
from kernel_audit import (HERE, V8, inputs, graph_kernels, rbf, ridge, frozen, mean_oof, v8,
                   np, pd, sparse, linalg, time, argparse, Path, threadpool_limits)
from sklearn.metrics import roc_auc_score

CONTRASTS = [
    ("A8_GPD", "A8"), ("ctx_pair", "A8"), ("ctx_pair", "atom_pair"),
    ("ctx_pair", "ctx_point"), ("ctx_pair", "ctx_shuffle"), ("ctx_pair", "A8_GPD"),
    ("ctx_point", "A8"), ("atom_pair", "A8"),
    ("KD8_GP2", "KD8"), ("KD8_GP3", "KD8"), ("KD8_GPD", "KD8_GP3"),
    ("KD8_GPD", "KD8_GP2"), ("C8_GPD", "C8"), ("C8_GPD", "KD8_GPD"),
]


def inner_targets(part, fold, train, gp, desc, y, group, parents):
    """Rebuild GPD from scratch within each authorized v8 inner partition."""
    ids = np.full(len(y), -1, dtype=int)
    scores = np.full(len(y), np.nan)
    for k in range(4):
        with np.load(V8 / "runs" / part / "teachers" / f"rf_herg_f{fold}_k{k}.npz") as z:
            rows, fit = z["row"], z["train"]
        np.testing.assert_array_equal(np.sort(np.r_[rows, fit]), train)
        assert set(group[rows]).isdisjoint(group[fit]) and set(parents[rows]).isdisjoint(parents[fit])
        assert (ids[rows] == -1).all()
        ids[rows] = k
        # No interactions with the outer holdout, even in the unlabelled transforms.
        it, ih = np.searchsorted(train, fit), np.searchsorted(train, rows)
        kernel = rbf(desc[train], it)
        kernel += gp[np.ix_(train, train)]
        scores[rows] = ridge(kernel, it, ih, y[train], 3)[:, 0]
        del kernel
    np.testing.assert_array_equal(np.flatnonzero(ids >= 0), train)
    assert np.isfinite(scores[train]).all()
    return ids[train], scores[train]


def disagreement_laplacian(y, inner, a, t):
    """One unit per discordant positive-negative pair from the same inner fit."""
    edges = []
    for k in np.unique(inner):
        pos = np.flatnonzero((inner == k) & (y == 1))
        neg = np.flatnonzero((inner == k) & (y == 0))
        f = (a[pos, None] - a[None, neg]) * (t[pos, None] - t[None, neg])
        i, j = np.where(f < 0)
        edges.append((pos[i], neg[j]))
    ii, jj = (np.concatenate(v) for v in zip(*edges))
    if not len(ii):
        raise ValueError("Cannot estimate a correction without disagreement pairs")
    w = sparse.csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(y), len(y)))
    w = w + w.T
    degree = np.asarray(w.sum(axis=1)).ravel()
    lap = (sparse.diags(degree) - w) * (len(y) / degree.sum())
    np.testing.assert_allclose(lap.diagonal().sum(), len(y))
    np.testing.assert_allclose(lap @ np.ones(len(y)), 0, atol=1e-10)
    return lap, len(ii), int((degree > 0).sum())


def standardize(x, tr):
    center = x[tr].mean(0)
    scale = x[tr].std(0)
    scale[scale < 1e-12] = 1
    return np.clip((x - center) / scale, -5, 5) / np.sqrt(x.shape[1])


def project(x, q, lap=None):
    """Closed-form fit, equivalent at prediction to a single affine layer."""
    if lap is None:
        shift = q.mean()
        z, b = x, q - shift
    else:
        shift = 0.
        z, b = lap @ x, lap @ q
    gram, rhs = x.T @ z, x.T @ b
    gram[np.diag_indices_from(gram)] += 1
    beta = linalg.solve(gram, rhs, assume_a="pos")
    np.testing.assert_allclose(gram @ beta, rhs, atol=1e-7, rtol=1e-7)
    return beta, shift


def flips(y, before, after):
    """Exact signed credit, with half for ties. Denominator is all pairs."""
    def h(p):
        return 0.5 + 0.5*np.sign(p[y == 1, None] - p[None, y == 0])
    change = h(after) - h(before)
    gain, loss = np.maximum(change, 0).mean(), np.maximum(-change, 0).mean()
    np.testing.assert_allclose(gain - loss, roc_auc_score(y, after)-roc_auc_score(y, before), atol=1e-10)
    return gain, loss, change.size


def run(args):
    ds = "herg"
    y, group, parent, desc, _ = inputs(ds)
    assert y.shape == (9411, 1) and np.isfinite(y).all()
    t0 = time.monotonic()
    gp = graph_kernels(ds)
    reps = frozen(ds, y)
    summaries, folds, deltas = [], [], []
    for part in ("p2", "p3"):
        cache = v8.Cache(V8 / "runs" / part / "pred", part)
        fold = v8.meta()[ds + "_" + part]
        scores, draws = {}, {}
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            assert set(group[tr]).isdisjoint(group[ev]) and set(parent[tr]).isdisjoint(parent[ev])
            a8, kd, c8 = (cache.spec(ds, arm, f)[1][:, 0].astype(float)
                          for arm in ("dist_A_hard", "dist_C_ens", "dist_C_hard"))
            a = mean_oof(part, f, tr, ev, group, parent, a8[:, None])[tr, 0]
            inner, t = inner_targets(part, f, tr, gp, desc, y, group, parent)
            lap, n_pairs, touched = disagreement_laplacian(y[tr, 0], inner, a, t)
            perm = t.copy()
            gen = np.random.default_rng(20261230 + f)
            for k in range(4):
                perm[inner == k] = gen.permutation(t[inner == k])
            lap_neg, _, _ = disagreement_laplacian(y[tr, 0], inner, a, perm)
            pred = {"A8": a8, "KD8": kd, "C8": c8}
            for label, key, target, L in (("ctx_pair", "Nctx", t, lap), ("atom_pair", "Natom", t, lap),
                                           ("ctx_point", "Nctx", t, None), ("ctx_shuffle", "Nctx", perm, lap_neg)):
                z = standardize(reps[key], tr)
                coeff, bias = project(z[tr], target - a, L)
                pred[label] = a8 + 0.5 * (z[ev] @ coeff + bias)
            # All neural-head fits are now complete. Direct kernel scores are for comparison.
            t_hold = ridge(gp + rbf(desc, tr), tr, ev, y, 3)[:, 0]
            gp2, gp3 = (ridge(gp, tr, ev, y, d)[:, 0] for d in (2, 3))
            pred.update(A8_GPD=(a8+t_hold)/2, KD8_GPD=(kd+t_hold)/2, C8_GPD=(c8+t_hold)/2,
                        KD8_GP2=(kd+gp2)/2, KD8_GP3=(kd+gp3)/2)
            weights = v8.scaffold_weights(group[ev], args.draws, 2718+f)
            for key, z in pred.items():
                m = v8.task_metrics(y[ev], z[:, None])[0, :2]
                scores.setdefault(key, []).append(m)
                draws.setdefault(key, []).append(v8.weighted_auc(y[ev], z[:, None], weights)[0])
                base = "KD8" if key.startswith("KD8") else ("C8" if key.startswith("C8") else "A8")
                gain, cost, npair = flips(y[ev, 0], pred[base], z)
                folds.append(dict(part=part, fold=f, model=key, auroc=m[0], ap=m[1],
                                  anchor=base, eval_pairs=npair, credit_gain=gain, credit_loss=cost,
                                  n_train=len(tr), inner_edges=n_pairs, train_rows_touched=touched))
            print(part, f, "pairs", n_pairs, "touched", touched, "time", round(time.monotonic()-t0, 1), flush=True)
        for key, metrics in scores.items():
            auc, ap = np.mean(metrics, axis=0)
            rows = [r for r in folds if r["part"] == part and r["model"] == key]
            summaries.append(dict(part=part, model=key, auroc=auc, ap=ap, anchor=rows[0]["anchor"],
                                  credit_gain=np.mean([r["credit_gain"] for r in rows]),
                                  credit_loss=np.mean([r["credit_loss"] for r in rows])))
        for left, right in CONTRASTS:
            d = np.subtract(scores[left], scores[right])
            samples = np.subtract(draws[left], draws[right]).mean(0)
            assert np.isfinite(samples).all()
            low, high = np.quantile(samples, [0.025, 0.975])
            deltas.append(dict(part=part, contrast=left+" - "+right, delta_auroc=d[:, 0].mean(),
                               delta_ap=d[:, 1].mean(), fold_wins=int((d[:, 0] > 0).sum()),
                               ci_low=low, ci_high=high, draws=len(samples)))
        print(pd.DataFrame(deltas).query("part == @part").round(6).to_string(index=False), flush=True)
    for name, data in (("folds", folds), ("scores", summaries), ("contrasts", deltas)):
        pd.DataFrame(data).to_csv(args.out / f"transfer_{name}.csv", float_format="%.12g", index=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=HERE / "tables")
    args = p.parse_args()
    if args.draws < 100 or not (1 <= args.threads <= 8):
        p.error("Use at least 100 draws, 1-8 CPU threads")
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        run(args)
