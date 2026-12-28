"""Summaries of screening/final runs. Usage: python3 analyze.py s2_herg [s3_tox21 ...] | cts5 [stage_prefix]"""
import sys, os, json, glob, numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); R = f"{HERE}/results"

def ci_boot(y, p, B=2000, seed=0):
    r = np.random.RandomState(seed); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max(): a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

def single(stage):
    rows = [json.loads(l) for l in open(f"{R}/{stage}.jsonl")]
    ds = rows[0]["datasets"]
    print(f"\n== {stage}  datasets={ds}  seeds per config: " + str(sorted({(r['cfg']['name'], 0) for r in rows}).__len__()) + " configs")
    print(f"{'config':16s} {'n':>2s} {'params':>9s} {'ep':>5s} {'val mean±sd':>14s} {'test mean±sd':>14s}  " + "  ".join(f"{d}-test" for d in ds) + "  sec")
    by = {}
    for r in rows: by.setdefault(r["cfg"]["name"], []).append(r)
    for name, rs in by.items():
        v = np.array([r["val"] for r in rs]); t = np.array([np.mean(list(r["test"].values())) for r in rs])
        per = {d: np.array([r["test"][d] for r in rs]) for d in ds}
        print(f"{name:16s} {len(rs):2d} {rs[0]['params']:9d} {np.mean([r['best_epoch'] for r in rs]):5.1f} {v.mean():7.3f}±{v.std():.3f} {t.mean():7.3f}±{t.std():.3f}  "
              + "  ".join(f"{per[d].mean():.3f}±{per[d].std():.3f}" for d in ds) + f"  {np.mean([r['seconds'] for r in rs]):.0f}")
        if any(r.get("dead") for r in rs): print("   DEAD PARAMS:", [r["dead"] for r in rs if r.get("dead")][0])

def cts5(prefix="s1_cts5"):
    cfgs = sorted({os.path.basename(f).rsplit("_s", 1)[0] for f in glob.glob(f"{R}/preds/{prefix}_f0/*.npz")})
    print(f"\n== CTS5 (standardised ClinTox, 5-fold scaffold CV): pooled out-of-fold AUROC, 59 positives")
    print(f"{'config':16s} {'per-seed pooled AUROC':>26s}   {'seed-ensemble [95% CI]':>28s}   mean val")
    for c in cfgs:
        per_seed, ens_P, ens_Y = [], {}, {}
        for s in (0, 1, 2):
            P, Y = [], []
            for f in range(5):
                z = np.load(f"{R}/preds/{prefix}_f{f}/{c}_s{s}.npz", allow_pickle=True); P.append(z["P"][:, 13]); Y.append(z["Y"][:, 13])
                ens_P.setdefault(f, []).append(z["P"][:, 13]); ens_Y[f] = z["Y"][:, 13]
            per_seed.append(roc_auc_score(np.concatenate(Y), np.concatenate(P)))
        P = np.concatenate([np.mean(ens_P[f], 0) for f in range(5)]); Y = np.concatenate([ens_Y[f] for f in range(5)])
        lo, hi = ci_boot(Y, P)
        vals = [json.loads(l)["val"] for f in range(5) for l in open(f"{R}/{prefix}_f{f}.jsonl") if json.loads(l)["cfg"]["name"] == c]
        print(f"{c:16s} {np.mean(per_seed):.3f}±{np.std(per_seed):.3f} ({', '.join(f'{x:.3f}' for x in per_seed)})   {roc_auc_score(Y, P):.3f} [{lo:.3f},{hi:.3f}]   {np.mean(vals):.3f}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "cts5": cts5(*(a[1:2] or ["s1_cts5"]))
    else:
        for s in a: single(s)
