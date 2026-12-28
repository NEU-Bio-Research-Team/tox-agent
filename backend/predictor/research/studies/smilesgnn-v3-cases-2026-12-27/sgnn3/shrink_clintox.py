"""Case E: low-capacity ClinTox heads on frozen embeddings (the 59-positive problem), CTS5 folds.

    python -m sgnn3.shrink_clintox --emb p            # Hu GIN, released pretrained weights  (overlap-unknown, exploratory)
    python -m sgnn3.shrink_clintox --emb q --pt ckpt/hu_ecfp.pt     # encoder from pretrain_ecfp.py (decontaminated)
    python -m sgnn3.shrink_clintox --emb r            # same architecture, random weights (control)

Features: [frozen graph embedding (300), ECFP4 counts (2048)] -> standardise -> L2 logistic regression; C picked on the
fold's validation split from {0.001, 0.003, 0.01, 0.03, 0.1}. Compared with ECFP-only logistic regression and a forest.
"""
import argparse, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE); sys.path.insert(0, BUNDLE)
from sgnn3 import core as C  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


@torch.no_grad()
def embed(enc, pool):
    enc.eval(); out = np.zeros((pool.n, C.HU_DIM), np.float32)
    for b in DataLoader(pool.graphs, batch_size=256):
        b = b.to(C.DEV); out[b.idx.view(-1).cpu().numpy()] = enc(b).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--emb", choices=["p", "q", "r"], default="p"); ap.add_argument("--pt", default="")
    a = ap.parse_args(); tok = C.build_tokenizer(); torch.manual_seed(0)
    enc = C.HuEnc(a.emb, 0.0, os.path.join(BUNDLE, a.pt) if a.pt else "").to(C.DEV)
    res = {k: ([], []) for k in ("ECFP-LR", "emb-LR", "emb+ECFP-LR", "RF-ECFP")}; per = {k: [] for k in res}
    for f in range(5):
        data = C.load_data(f, ("clintox",))
        pools = [C.Pool(C.make_items(data, sp, ["clintox"])[0], tok) for sp in ("train", "val", "test")]
        E = [embed(enc, p) for p in pools]; X = [p.ECFP.float().cpu().numpy() for p in pools]; Y = [p.Y.cpu().numpy()[:, 13] for p in pools]
        feats = {"ECFP-LR": X, "emb-LR": E, "emb+ECFP-LR": [np.concatenate([e, x], 1) for e, x in zip(E, X)]}
        for k, F_ in feats.items():
            sc = StandardScaler().fit(F_[0]); best, bp = -1, None
            for c in (0.001, 0.003, 0.01, 0.03, 0.1):
                m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(sc.transform(F_[0]), Y[0])
                v = roc_auc_score(Y[1], m.predict_proba(sc.transform(F_[1]))[:, 1])
                if v > best:
                    best, bp = v, m
            p = bp.predict_proba(sc.transform(F_[2]))[:, 1]; res[k][0].append(Y[2]); res[k][1].append(p); per[k].append(roc_auc_score(Y[2], p))
        rf = RandomForestClassifier(500, class_weight="balanced_subsample", random_state=0, n_jobs=4).fit(np.concatenate([X[0], X[1]]), np.concatenate([Y[0], Y[1]]))
        p = rf.predict_proba(X[2])[:, 1]; res["RF-ECFP"][0].append(Y[2]); res["RF-ECFP"][1].append(p); per["RF-ECFP"].append(roc_auc_score(Y[2], p))
    print(f"CTS5, frozen embedding '{a.emb}' ({'released weights' if a.emb == 'p' else 'ECFP-distilled' if a.emb == 'q' else 'random init'}):")
    for k, (ys, ps) in res.items():
        print(f"  {k:12s} pooled {roc_auc_score(np.concatenate(ys), np.concatenate(ps)):.3f} | per-fold mean {np.mean(per[k]):.3f} ({', '.join(f'{x:.2f}' for x in per[k])})")


if __name__ == "__main__":
    main()
