"""Replicate GP2 using the inference implementation, plus context and seed controls."""
from kernel_audit import WS, V8, HERE, inputs, v8, np, pd, json, sha, threadpool_limits
from v10_memory import GraphMemory, encode, kernel, fit_coeff

PAIRS = [("C_GP", "C"), ("C_GP", "A_GP"), ("C_GP", "KD_C"), ("C_GP", "RF_AC"),
         ("C_GP", "RF_C"), ("KD_C_GP", "KD_C"), ("KD_C_GP", "KD_A_GP"),
         ("KD_C_GP", "C_GP"), ("KD_C_GP", "RF_AC"), ("KD_C_GP", "KD_C_RF")]


def run(out):
    y, groups, parents, _, _ = inputs("herg")
    path = WS / "smilesgnn-v7/data/herg_train.npz"
    assert sha(path) == json.loads(path.with_suffix(".json").read_text())["sha"]
    with np.load(path, allow_pickle=False) as f:
        nodes, edges, n = (f[k] for k in ("nodes", "edges", "n"))
    assert len(y) == len(n) == 9411
    # Lossless shared relabeling for speed. No frequency cutoff, scaling or label used.
    _, full = encode(zip(nodes, edges, n))
    gram = kernel(full, full)
    print("GP2 ready", gram.shape, flush=True)
    result, means, contrast, indiv = [], [], [], []
    for part in ("p2", "p3"):
        cache = v8.Cache(V8 / "runs" / part / "pred", part)
        fold = v8.meta()["herg_"+part]
        store, boots = {}, {}
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            assert set(groups[tr]).isdisjoint(groups[ev]) and set(parents[tr]).isdisjoint(parents[ev])
            mu, alpha = fit_coeff(gram[np.ix_(tr, tr)], y[tr])
            gp = mu + gram[np.ix_(ev, tr)] @ alpha
            if part == "p2" and f == 0:
                # Strict induction check: refit the vocabulary only on the train
                # and score unseen graphs with the native one-query interface.
                def graphs(ids):
                    return ((nodes[i], edges[i], n[i]) for i in ids)
                mem = GraphMemory.fit(graphs(tr), y[tr])
                np.testing.assert_allclose(mem.predict(graphs(ev)), gp, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(mem.predict(graphs(ev[:1])), gp[:1], atol=1e-10)
                print("p2 fold 0 strict train-only dictionary, full holdout and singleton: OK", flush=True)
                del mem
            w = v8.scaffold_weights(groups[ev], 4000, 2718+f)
            for seed in (None, 0, 1, 2):
                cc = cache if seed is None else cache.with_seed(seed)
                a, c, ka, kc, rf = (cc.spec("herg", tag, f)[1][:, 0].astype(float)
                                     for tag in ("dist_A_hard", "dist_C_hard", "dist_A_ens", "dist_C_ens", "RF"))
                models = dict(GP=gp, A=a, C=c, KD_A=ka, KD_C=kc, A_GP=(a+gp)/2, C_GP=(c+gp)/2,
                              KD_A_GP=(ka+gp)/2, KD_C_GP=(kc+gp)/2, RF_AC=.5*rf+.25*a+.25*c,
                              RF_C=(rf+c)/2, KD_C_RF=(kc+rf)/2)
                for k, z in models.items():
                    m = v8.task_metrics(y[ev], z[:, None])[0, :2]
                    if seed is not None:
                        indiv.append(dict(part=part, fold=f, model=k, seed=seed, auroc=m[0], ap=m[1]))
                        continue
                    result.append(dict(part=part, fold=f, model=k, n_train=len(tr), n_hold=len(ev),
                                       auroc=m[0], ap=m[1]))
                    store.setdefault(k, []).append(m)
                    boots.setdefault(k, []).append(v8.weighted_auc(y[ev], z[:, None], w)[0])
        per_seed = pd.DataFrame(indiv).query("part == @part").groupby(["seed","model"]).auroc.mean().unstack()
        for k, vals in store.items():
            auc, ap = np.mean(vals, 0)
            means.append(dict(part=part, model=k, auroc=auc, ap=ap, mean_seed_auroc=per_seed[k].mean()))
        for left, right in PAIRS:
            d = np.subtract(store[left], store[right])
            lo, hi = np.quantile(np.subtract(boots[left], boots[right]).mean(0), [.025,.975])
            contrast.append(dict(part=part, contrast=left+" - "+right, delta_auroc=d[:,0].mean(),
                                 delta_ap=d[:,1].mean(), fold_wins=int((d[:,0]>0).sum()),
                                 seeds_pos=int((per_seed[left]>per_seed[right]).sum()), ci_low=lo, ci_high=hi,
                                 valid_draws=4000, draws=4000))
        print(pd.DataFrame(contrast).query("part == @part").round(6).to_string(index=False), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("folds", result), ("scores", means), ("contrasts", contrast), ("seeds", indiv)):
        pd.DataFrame(rows).to_csv(out/f"memory_{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with threadpool_limits(limits=4):
        run(HERE / "tables")
