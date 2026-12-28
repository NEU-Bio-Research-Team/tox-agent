"""Summaries of stage results.

  python -m sgnn3.analyze single z_herg [--ref e]          mean +- sd over seeds, paired difference to --ref
  python -m sgnn3.analyze cts5 a_cts5 [--ref e]            ClinTox CTS5: pooled out-of-fold AUROC over the 5 folds (stage names a_cts5_f0..f4)
  python -m sgnn3.analyze joint j_f [--ref e]              joint runs split by dataset, folds averaged (stage names j_f0..f4)
"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE)
R = f"{BUNDLE}/results"
from sklearn.metrics import roc_auc_score  # noqa: E402


def load(stage):
    return [json.loads(l) for l in open(f"{R}/{stage}.jsonl")]


def boot_ci(y, p, B=2000, seed=0):
    r = np.random.RandomState(seed); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


def single(stage, ref=None):
    rows = load(stage); by = {}
    for r in rows:
        by.setdefault(r["cfg"]["name"], {})[r["seed"]] = r
    ds = rows[0]["datasets"]
    print(f"\n== {stage} datasets={ds}")
    print(f"{'case':16s} {'n':>2s} {'params':>9s} {'ep':>5s} {'val':>13s}  " + "  ".join(f"{d:>13s}" for d in ds) + (f"   Δtest vs {ref}" if ref else "") + "  dead")
    for name, rs in by.items():
        v = np.array([r["val"] for r in rs.values()])
        t = {d: np.array([r["test"][d] for r in rs.values()]) for d in ds}
        line = f"{name:16s} {len(rs):2d} {next(iter(rs.values()))['params']:9d} {np.mean([r['best_epoch'] for r in rs.values()]):5.1f} {v.mean():6.3f}±{v.std():.3f}  " + "  ".join(f"{t[d].mean():6.3f}±{t[d].std():.3f}" for d in ds)
        if ref and ref in by and name != ref:
            common = sorted(set(rs) & set(by[ref]))
            if common:
                diffs = {d: np.array([rs[s]["test"][d] - by[ref][s]["test"][d] for s in common]) for d in ds}
                line += "   " + " ".join(f"{d}:{diffs[d].mean():+.3f}±{diffs[d].std():.3f}" for d in ds)
        dead = next((r["dead"] for r in rs.values() if r.get("dead")), None)
        print(line + (f"  DEAD={dead}" if dead else ""))


def cts5(prefix, ref=None):
    cases = sorted({os.path.basename(f).rsplit("_s", 1)[0] for f in glob.glob(f"{R}/preds/{prefix}_f0/*.npz")})
    print(f"\n== CTS5 {prefix}: pooled out-of-fold AUROC (5 folds) and mean of per-fold AUROCs")
    out = {}
    for c in cases:
        seeds = sorted({int(os.path.basename(f).rsplit("_s", 1)[1][:-4]) for f in glob.glob(f"{R}/preds/{prefix}_f0/{c}_s*.npz")})
        pooled, perfold, ens = [], [], {}
        for s in seeds:
            P, Y, pf = [], [], []
            for f in range(5):
                z = np.load(f"{R}/preds/{prefix}_f{f}/{c}_s{s}.npz", allow_pickle=True); sel = z["dst"] == "clintox"
                P.append(z["Pt"][sel, 13]); Y.append(z["Yt"][sel, 13]); pf.append(roc_auc_score(Y[-1], P[-1]))
                ens.setdefault(f, []).append(P[-1])
            pooled.append(roc_auc_score(np.concatenate(Y), np.concatenate(P))); perfold.append(np.mean(pf))
        Pe = np.concatenate([np.mean(ens[f], 0) for f in range(5)]); lo, hi = boot_ci(np.concatenate(Y), Pe)
        out[c] = (pooled, Pe, np.concatenate(Y))
        print(f"{c:16s} seeds={len(seeds)} pooled {np.mean(pooled):.3f}±{np.std(pooled):.3f} | per-fold mean {np.mean(perfold):.3f} | seed-ensemble {roc_auc_score(np.concatenate(Y), Pe):.3f} [{lo:.3f},{hi:.3f}]")
    if ref in out:
        print(f"paired bootstrap of the seed-ensemble AUROC difference vs {ref} (molecules resampled):")
        for c, (_, P, Y) in out.items():
            if c == ref:
                continue
            r = np.random.RandomState(1); d = []
            for _ in range(2000):
                i = r.randint(0, len(Y), len(Y))
                if Y[i].min() != Y[i].max():
                    d.append(roc_auc_score(Y[i], P[i]) - roc_auc_score(Y[i], out[ref][1][i]))
            print(f"  {c:16s} {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f},{np.percentile(d, 97.5):+.3f}]")


def joint(prefix, ref=None):
    rows = [r for f in sorted(glob.glob(f"{R}/{prefix}[0-9].jsonl")) for r in map(json.loads, open(f))]
    ds = rows[0]["datasets"]; by = {}
    for r in rows:
        by.setdefault(r["cfg"]["name"], []).append(r)
    print(f"\n== joint {prefix}*: test AUROC mean±sd over folds x seeds; ClinTox = per-fold test AUROC")
    for name, rs in by.items():
        print(f"{name:16s} n={len(rs):2d} " + "  ".join(f"{d}: {np.mean([r['test'][d] for r in rs]):.3f}±{np.std([r['test'][d] for r in rs]):.3f}" for d in ds))
    print("(pooled CTS5 for the joint runs: python -m sgnn3.analyze cts5 <prefix>)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("stage", nargs="+"); ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    {"single": single, "cts5": cts5, "joint": joint}[a.mode](*a.stage, ref=a.ref) if a.mode != "single" or len(a.stage) == 1 else [single(s, a.ref) for s in a.stage]
