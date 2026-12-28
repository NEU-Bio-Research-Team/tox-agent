"""Fair non-neural baselines on exactly the same splits, trained on train only AND on train+val.

    python -m sgnn3.baselines --datasets herg,tox21,cts5 --n_jobs 4

Models: random forest (500 trees), extra trees, logistic regression on ECFP4 counts, SVM with a Tanimoto kernel on ECFP4
bits, 5-NN with Tanimoto similarity. All untuned except the SVM's C (fixed at 1) - a tuned forest/kernel is the honest
yardstick for any positive claim, so `--tune 1` adds a small validation-selected grid for the forest and the SVM.
Writes results/baselines.json.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE); sys.path.insert(0, BUNDLE)
from sgnn3 import core as C  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.svm import SVC  # noqa: E402


def bits(smiles):
    return np.stack([C._ECFP.GetFingerprintAsNumPy(C.Chem.MolFromSmiles(s)) for s in smiles]).astype(np.float32)


def counts(smiles):
    return np.stack([np.log1p(C._ECFP.GetCountFingerprintAsNumPy(C.Chem.MolFromSmiles(s)).astype(np.float32)) for s in smiles])


def tanimoto(A, B):
    inter = A @ B.T
    return inter / (A.sum(1)[:, None] + B.sum(1)[None, :] - inter).clip(min=1.0)


def fit_predict(kind, Xb_tr, Xc_tr, y, Xb_te, Xc_te, n_jobs, seed=0, tune=None):
    if kind == "RF":
        return RandomForestClassifier(500, n_jobs=n_jobs, random_state=seed, class_weight="balanced_subsample", **(tune or {})).fit(Xb_tr, y).predict_proba(Xb_te)[:, 1]
    if kind == "ExtraTrees":
        return ExtraTreesClassifier(500, n_jobs=n_jobs, random_state=seed, class_weight="balanced_subsample").fit(Xb_tr, y).predict_proba(Xb_te)[:, 1]
    if kind == "LR-ECFP":
        return LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced").fit(Xc_tr, y).predict_proba(Xc_te)[:, 1]
    if kind == "SVM-Tanimoto":
        svm = SVC(kernel="precomputed", C=(tune or {}).get("C", 1.0), class_weight="balanced").fit(tanimoto(Xb_tr, Xb_tr), y)
        return svm.decision_function(tanimoto(Xb_te, Xb_tr))
    if kind == "5NN-Tanimoto":
        S = tanimoto(Xb_te, Xb_tr); idx = np.argsort(-S, 1)[:, :5]
        w = np.take_along_axis(S, idx, 1)
        return (w * y[idx]).sum(1) / np.maximum(w.sum(1), 1e-9)
    raise ValueError(kind)


KINDS = ["RF", "ExtraTrees", "LR-ECFP", "SVM-Tanimoto", "5NN-Tanimoto"]
RF_GRID = [dict(max_features=mf, min_samples_leaf=ml) for mf in ("sqrt", 0.1, 0.3) for ml in (1, 3)]
SVM_GRID = [dict(C=c) for c in (0.3, 1.0, 3.0, 10.0)]


def pick_params(kind, tr_s, tr_Y, va_s, va_Y, cols, n_jobs):
    """Validation-selected hyper-parameters (fit on train only, score on val); one setting per dataset."""
    Xb_tr, Xb_va, Xc_tr, Xc_va = bits(tr_s), bits(va_s), counts(tr_s), counts(va_s)
    best, best_p = -1, None
    for params in (RF_GRID if kind == "RF" else SVM_GRID):
        sc = []
        for c in cols:
            m = ~np.isnan(tr_Y[:, c]); ok = ~np.isnan(va_Y[:, c])
            if len(set(tr_Y[m, c])) < 2 or ok.sum() == 0 or len(set(va_Y[ok, c])) < 2:
                continue
            p = fit_predict(kind, Xb_tr[m], Xc_tr[m], tr_Y[m, c], Xb_va, Xc_va, n_jobs, tune=params)
            sc.append(roc_auc_score(va_Y[ok, c], p[ok]))
        if sc and np.mean(sc) > best:
            best, best_p = float(np.mean(sc)), params
    return best_p


def ci(y, p, B=1000):
    r = np.random.RandomState(0); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def run_dataset(ds, fold, pool_name, n_jobs, res, tune=False):
    data = C.load_data(fold, (ds,))[ds]
    tr_s, tr_Y = data["train"]; va_s, va_Y = data["val"]; te_s, te_Y = data["test"]
    tuned = {}
    if tune:
        for kind in ("RF", "SVM-Tanimoto"):
            tuned[kind + "-tuned"] = (kind, pick_params(kind, tr_s, tr_Y, va_s, va_Y, C.COLS[ds], n_jobs))
    if pool_name == "trainval":
        tr_s, tr_Y = tr_s + va_s, np.concatenate([tr_Y, va_Y])
    Xb_tr, Xb_te, Xc_tr, Xc_te = bits(tr_s), bits(te_s), counts(tr_s), counts(te_s)
    cols = C.COLS[ds]
    for kind in KINDS + list(tuned):
        per = []; P = np.full((len(te_s), C.T_ALL), np.nan)
        base, params = tuned.get(kind, (kind, None))
        for c in cols:
            m = ~np.isnan(tr_Y[:, c]); ok = ~np.isnan(te_Y[:, c])
            if len(set(tr_Y[m, c])) < 2:
                continue
            P[:, c] = fit_predict(base, Xb_tr[m], Xc_tr[m], tr_Y[m, c], Xb_te, Xc_te, n_jobs, tune=params)
            if ok.sum() and len(set(te_Y[ok, c])) > 1:
                per.append(roc_auc_score(te_Y[ok, c], P[ok, c]))
        key = f"{ds}{'' if fold < 0 or ds != 'clintox' else f'_f{fold}'}|{pool_name}|{kind}"
        res[key] = {"auroc": float(np.mean(per)), "per_task": [float(x) for x in per], "n_test": len(te_s), "params": params}
        if ds != "tox21":
            ok = ~np.isnan(te_Y[:, cols[0]]); res[key]["ci"] = ci(te_Y[ok, cols[0]], P[ok, cols[0]])
            res[key]["_P"] = P[:, cols[0]].tolist(); res[key]["_Y"] = te_Y[:, cols[0]].tolist()
        print(f"{key:40s} {res[key]['auroc']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="herg,tox21,cts5"); ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--tune", type=int, default=0, help="1: add RF-tuned and SVM-Tanimoto-tuned (validation-selected grid)")
    a = ap.parse_args(); res = {}; t0 = time.time()
    for pool_name in ("train", "trainval"):
        for ds in a.datasets.split(","):
            if ds == "cts5":
                for f in range(5):
                    run_dataset("clintox", f, pool_name, a.n_jobs, res, bool(a.tune))
            else:
                run_dataset(ds, 0, pool_name, a.n_jobs, res, bool(a.tune))
    # pooled CTS5 numbers
    for pool_name in ("train", "trainval"):
        for kind in KINDS + (["RF-tuned", "SVM-Tanimoto-tuned"] if a.tune else []):
            ks = [f"clintox_f{f}|{pool_name}|{kind}" for f in range(5)]
            if all(k in res for k in ks):
                Y = np.concatenate([res[k]["_Y"] for k in ks]); P = np.concatenate([res[k]["_P"] for k in ks])
                ok = ~np.isnan(Y)
                res[f"cts5_pooled|{pool_name}|{kind}"] = {"auroc": float(roc_auc_score(Y[ok], P[ok])), "ci": ci(Y[ok], P[ok]),
                                                         "per_fold_mean": float(np.mean([res[k]["auroc"] for k in ks]))}
                print(f"cts5 pooled {pool_name:9s} {kind:14s} {res[f'cts5_pooled|{pool_name}|{kind}']['auroc']:.3f} {res[f'cts5_pooled|{pool_name}|{kind}']['ci']}")
    os.makedirs(f"{BUNDLE}/results", exist_ok=True)
    json.dump({k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()}, open(f"{BUNDLE}/results/baselines.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s -> results/baselines.json")


if __name__ == "__main__":
    main()
