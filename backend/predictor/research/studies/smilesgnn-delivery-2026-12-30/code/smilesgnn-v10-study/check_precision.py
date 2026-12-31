"""Check two independent encodings before rounding any scores; no raw scores exported."""
from kernel_audit import WS, HERE, inputs, graph_kernels, ridge, v8, np, pd, threadpool_limits
from v10_memory import encode, kernel, fit_coeff


def run():
    y = inputs("herg")[0]
    a = graph_kernels("herg")
    with np.load(WS / "smilesgnn-v7/data/herg_train.npz", allow_pickle=False) as f:
        _, features = encode(zip(f["nodes"], f["edges"], f["n"]))
    b = kernel(features, features)
    err = max(float(np.abs(a[i:i+128]-b[i:i+128]).max()) for i in range(0, len(y), 128))
    print("max abs difference in all GP kernel entries", err, flush=True)
    assert err < 1e-12
    audit = []
    for part in ("p2","p3"):
        fold = v8.meta()["herg_"+part]
        for f in range(5):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            first = ridge(a, tr, ev, y, 2)[:, 0]
            mu, alpha = fit_coeff(b[np.ix_(tr, tr)], y[tr])
            second = mu + b[np.ix_(ev, tr)] @ alpha
            calc = lambda p: v8.task_metrics(y[ev], p[:, None])[0, :2]
            d = calc(first) - calc(second)
            prec = abs(first-second).max()
            assert prec < 1e-11
            # Every changed comparison must be a near tie. Also count those
            # affecting AUROC (opposite labels), as distinct from AP ties.
            i, j = np.triu_indices(len(ev), 1)
            delta = first[i] - first[j]
            change = np.sign(delta) != np.sign(second[i] - second[j])
            assert np.all(abs(delta[change]) <= 2*prec + 1e-14)
            n_cross = int((y[ev[i[change]], 0] != y[ev[j[change]], 0]).sum())
            # Diagnostic only. The original tables report unrounded scores.
            d_round = calc(first.round(9)) - calc(second.round(9))
            np.testing.assert_allclose(d_round, 0, atol=1e-12)
            audit.append(dict(part=part, fold=f, max_kernel_diff=err, max_score_diff=prec,
                              changed_order_or_tie=int(change.sum()), changed_cross_label=n_cross,
                              delta_auc=d[0], delta_ap=d[1], delta_ap_round9=d_round[1]))
    t = pd.DataFrame(audit)
    print(t.to_string(index=False))
    (HERE / "tables").mkdir(exist_ok=True)
    t.to_csv(HERE / "tables/precision.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with threadpool_limits(limits=4):
        run()
