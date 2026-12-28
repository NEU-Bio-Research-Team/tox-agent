"""Case C: late blend of two independently trained cases (no joint training, so no modality competition).

    python -m sgnn3.blend --stage z_herg --a e --b A_n --dataset herg --seeds 0,1,2
    python -m sgnn3.blend --stage a_cts5_f{f} --folds 0,1,2,3,4 --a e --b A_n --dataset clintox

For each seed (and fold) it reports test AUROC of: A alone, B alone, the mean of logits, and a two-weight logistic blend
fitted on the VALIDATION predictions (2 weights + intercept, L2; falls back to the mean if validation has one class).
The validation set was also used for early stopping, so the fitted blend is mildly optimistic; cross-fitting on
out-of-fold training predictions is the stricter variant (not implemented here, noted in PROTOCOL.md).
"""
import argparse, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE); R = f"{BUNDLE}/results"
COLS = {"herg": [0], "tox21": list(range(1, 13)), "clintox": [13]}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def stack(z, split, ds, cols):
    sel = z["ds" + split] == ds
    P, Y = z["P" + split][sel][:, cols], z["Y" + split][sel][:, cols]
    return lg(P), Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--folds", default="")
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(); cols = COLS[a.dataset]
    folds = [int(f) for f in a.folds.split(",")] if a.folds else [None]
    res = {k: [] for k in ("A", "B", "mean", "fitted")}
    for s in map(int, a.seeds.split(",")):
        pooled = {k: ([], []) for k in res}
        for f in folds:
            st = a.stage.format(f=f) if f is not None else a.stage
            za = np.load(f"{R}/preds/{st}/{a.a}_s{s}.npz", allow_pickle=True); zb = np.load(f"{R}/preds/{st}/{a.b}_s{s}.npz", allow_pickle=True)
            va, Yv = stack(za, "v", a.dataset, cols); vb, _ = stack(zb, "v", a.dataset, cols)
            ta, Yt = stack(za, "t", a.dataset, cols); tb, _ = stack(zb, "t", a.dataset, cols)
            ok = ~np.isnan(Yv)
            try:
                lr = LogisticRegression(C=1.0).fit(np.stack([va[ok], vb[ok]], 1), Yv[ok].astype(int)); w = lr.coef_[0]; b0 = lr.intercept_[0]
            except ValueError:
                w, b0 = np.array([0.5, 0.5]), 0.0
            outs = {"A": ta, "B": tb, "mean": (ta + tb) / 2, "fitted": w[0] * ta + w[1] * tb + b0}
            for k, v in outs.items():
                pooled[k][0].append(v); pooled[k][1].append(Yt)
        for k in res:
            P = np.concatenate([p.reshape(len(p), -1) for p in pooled[k][0]]); Y = np.concatenate([y.reshape(len(y), -1) for y in pooled[k][1]])
            per = [roc_auc_score(Y[~np.isnan(Y[:, j]), j], P[~np.isnan(Y[:, j]), j]) for j in range(Y.shape[1]) if len(set(Y[~np.isnan(Y[:, j]), j])) > 1]
            res[k].append(float(np.mean(per)))
    print(f"{a.dataset}: blend of A={a.a} and B={a.b} ({a.stage}, folds={a.folds or '-'})")
    for k, v in res.items():
        print(f"  {k:7s} {np.mean(v):.3f} ± {np.std(v):.3f}   per seed {', '.join(f'{x:.3f}' for x in v)}")
    print(f"  gain of fitted blend over A: {np.mean(res['fitted']) - np.mean(res['A']):+.3f} ; over the better single model: {np.mean(res['fitted']) - max(np.mean(res['A']), np.mean(res['B'])):+.3f}")


if __name__ == "__main__":
    main()
