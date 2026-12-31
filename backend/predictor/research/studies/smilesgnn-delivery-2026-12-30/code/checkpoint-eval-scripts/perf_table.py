"""Performance of every dual-head checkpoint on the frozen hERG / Tox21 splits, with paired bootstrap intervals.

Same protocol as explainer-run/investigation-2026-12-28 (analysisC.py): frozen scaffold splits (hERG 9411/1344/2690,
Tox21 6258/782/783), RF on ECFP4 counts + MACCS + RDKit descriptors, 95% bootstrap over test molecules.
Combos are fixed in this file BEFORE the numbers are read: they are descriptive, nothing is selected with them.
Never touches the external hERG set or the explainer confirmation molecules.

usage: python -I perf_table.py
"""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

W = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/checkpoint-eval-2026-12-28")
INV = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/explainer-run/investigation-2026-12-28")
SPL = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/explainer-run/explainer-handoff-2026-12-28/backend/predictor/research/studies/smilesgnn-v3-cases-2026-12-27/data/splits")
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
B_H, B_T = 2000, 1000

F = np.load(W / "out/feats.npz", allow_pickle=True)
P = np.load(INV / "preds.npz")
M = np.load(W / "out/preds_molformer.npz")
lab = lambda ep, sp: pd.read_csv(SPL / f"{ep}_{sp}.csv")


def X(ep, sp, med):
    d = np.clip(F[f"{ep}_{sp}_desc"], -1e6, 1e6)
    d = np.where(np.isnan(d), med, d)
    return np.hstack([F[f"{ep}_{sp}_cnt"], F[f"{ep}_{sp}_maccs"], d]).astype(np.float32)


# ---------------------------------------------------------------- RF baselines (same recipe as the investigation)
t0 = time.time()
med_h = np.nanmedian(np.clip(F["herg_train_desc"], -1e6, 1e6), axis=0)
Xtr, Xva, Xte = (X("herg", s, med_h) for s in ("train", "val", "test"))
ytr, yva, yte = (lab("herg", s)["y"].values for s in ("train", "val", "test"))
rf = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0).fit(Xtr, ytr)
RF = {"herg_val": rf.predict_proba(Xva)[:, 1], "herg_test": rf.predict_proba(Xte)[:, 1]}
print(f"RF hERG done ({time.time()-t0:.0f}s): test AUC {roc_auc_score(yte, RF['herg_test']):.4f}", flush=True)

med_t = np.nanmedian(np.clip(F["tox21_train_desc"], -1e6, 1e6), axis=0)
Xt = {s: X("tox21", s, med_t) for s in ("train", "val", "test")}
dt = {s: lab("tox21", s) for s in ("train", "val", "test")}
for sp in ("val", "test"):
    RF[f"tox_{sp}"] = np.zeros((len(dt[sp]), 12))
for j, t in enumerate(TASKS):
    m = dt["train"][t].notna().values
    clf = RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight="balanced_subsample").fit(Xt["train"][m], dt["train"][t].values[m])
    for sp in ("val", "test"):
        RF[f"tox_{sp}"][:, j] = clf.predict_proba(Xt[sp])[:, 1]
print(f"RF Tox21 done ({time.time()-t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- collect predictions
def pk(mid, ep, sp): return P[f"herg-tox21-{mid}|{ep}|{sp}"]
def mk(name, mode, ep, sp): return M[f"{name}|{mode}|{ep}|{sp}"]
R = {}   # name -> dict(herg_val, herg_test, tox_val, tox_test)
for label, mid in (("ChemBERTa-v1", "chemberta-v1"), ("ChemBERTa-quick", "chemberta-quick-v1"), ("PubChem-v1", "pubchem-v1")):
    R[label] = {f"{'herg' if ep=='herg' else 'tox'}_{sp}": pk(mid, ep, sp) for ep in ("herg", "tox21") for sp in ("val", "test")}
for label, nm in (("MolFormer-full", "molformer-full"), ("MolFormer-quick", "molformer-quick")):
    R[label] = {f"{'herg' if ep=='herg' else 'tox'}_{sp}": mk(nm, "det", ep, sp) for ep in ("herg", "tox21") for sp in ("val", "test")}
    R[f"{label} (mean of 5 random-feature draws)"] = {
        "herg_test": np.mean([mk(nm, f"sto{k}", "herg", "test") for k in range(5)], axis=0),
        "tox_test": np.mean([mk(nm, f"sto{k}", "tox21", "test") for k in range(5)], axis=0)}
R["RF (ECFP4 counts+MACCS+descriptors)"] = RF

rk = lambda a: rankdata(a, axis=0) / len(a)
def combo(names, how):
    out = {}
    for key in ("herg_val", "herg_test", "tox_val", "tox_test"):
        if all(key in R[n] for n in names):
            arrs = [R[n][key] for n in names]
            out[key] = np.mean(arrs, axis=0) if how == "prob" else np.mean([rk(a) for a in arrs], axis=0)
    return out
R["ENS ChemBERTa-v1 + MolFormer-full (prob mean)"] = combo(["ChemBERTa-v1", "MolFormer-full"], "prob")
R["ENS ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean)"] = combo(["ChemBERTa-v1", "MolFormer-full", "PubChem-v1"], "prob")
RFN = "RF (ECFP4 counts+MACCS+descriptors)"
R["RF + ChemBERTa-v1 (rank mean)"] = combo([RFN, "ChemBERTa-v1"], "rank")
R["RF + MolFormer-full (rank mean)"] = combo([RFN, "MolFormer-full"], "rank")
R["RF + ChemBERTa-v1 + MolFormer-full (rank mean)"] = combo([RFN, "ChemBERTa-v1", "MolFormer-full"], "rank")

# ---------------------------------------------------------------- metrics + paired bootstrap
yt = lab("tox21", "test")[TASKS].values.astype(float)
yv = lab("tox21", "val")[TASKS].values.astype(float)
rng = np.random.default_rng(20261228)
IH = rng.integers(0, len(yte), (B_H, len(yte)))
IT = rng.integers(0, len(yt), (B_T, len(yt)))

def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan

def macro(y, p):
    v = []
    for j in range(12):
        m = ~np.isnan(y[:, j])
        if m.sum() and len(set(y[m, j])) == 2:
            v.append(roc_auc_score(y[m, j], p[m, j]))
    return float(np.mean(v))

def boot_h(p): return np.array([auc(yte[i], p[i]) for i in IH])
def boot_t(p): return np.array([macro(yt[i], p[i]) for i in IT])
ci = lambda a: (np.nanpercentile(a, 2.5), np.nanpercentile(a, 97.5))

rows = []
BH, BT = {}, {}
t1 = time.time()
for name, d in R.items():
    if "herg_test" not in d:
        continue
    BH[name] = boot_h(d["herg_test"]); BT[name] = boot_t(d["tox_test"])
print(f"bootstraps done ({time.time()-t1:.0f}s)", flush=True)
ref_cb = "ChemBERTa-v1"
for name, d in R.items():
    if "herg_test" not in d:
        continue
    h, t = auc(yte, d["herg_test"]), macro(yt, d["tox_test"])
    hv = auc(yva, d["herg_val"]) if "herg_val" in d else np.nan
    tv = macro(yv, d["tox_val"]) if "tox_val" in d else np.nan
    dh_rf, dt_rf = BH[name] - BH[RFN], BT[name] - BT[RFN]
    dh_cb, dt_cb = BH[name] - BH[ref_cb], BT[name] - BT[ref_cb]
    rows.append(dict(model=name, herg_val=hv, herg_test=h, herg_lo=ci(BH[name])[0], herg_hi=ci(BH[name])[1],
                     d_rf=h - auc(yte, R[RFN]["herg_test"]), d_rf_lo=ci(dh_rf)[0], d_rf_hi=ci(dh_rf)[1],
                     d_cb=h - auc(yte, R[ref_cb]["herg_test"]), d_cb_lo=ci(dh_cb)[0], d_cb_hi=ci(dh_cb)[1],
                     tox_val=tv, tox_test=t, tox_lo=ci(BT[name])[0], tox_hi=ci(BT[name])[1],
                     td_rf=t - macro(yt, R[RFN]["tox_test"]), td_rf_lo=ci(dt_rf)[0], td_rf_hi=ci(dt_rf)[1],
                     td_cb=t - macro(yt, R[ref_cb]["tox_test"]), td_cb_lo=ci(dt_cb)[0], td_cb_hi=ci(dt_cb)[1]))
df = pd.DataFrame(rows)
df.to_csv(W / "out/perf_table.csv", index=False)

f = lambda x: f"{x:.3f}"
pm = lambda d, lo, hi: f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
lines = ["| model | hERG val | hERG test AUROC [95% CI] | vs RF | vs ChemBERTa-v1 | Tox21 val | Tox21 macro test [95% CI] | vs RF | vs ChemBERTa-v1 |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['model']} | {f(r['herg_val']) if r['herg_val']==r['herg_val'] else '-'} | {f(r['herg_test'])} [{f(r['herg_lo'])}, {f(r['herg_hi'])}] | "
                 f"{pm(r['d_rf'], r['d_rf_lo'], r['d_rf_hi']) if r['model']!=RFN else '-'} | {pm(r['d_cb'], r['d_cb_lo'], r['d_cb_hi']) if r['model']!=ref_cb else '-'} | "
                 f"{f(r['tox_val']) if r['tox_val']==r['tox_val'] else '-'} | {f(r['tox_test'])} [{f(r['tox_lo'])}, {f(r['tox_hi'])}] | "
                 f"{pm(r['td_rf'], r['td_rf_lo'], r['td_rf_hi']) if r['model']!=RFN else '-'} | {pm(r['td_cb'], r['td_cb_lo'], r['td_cb_hi']) if r['model']!=ref_cb else '-'} |")
table = "\n".join(lines)

# ---------------------------------------------------------------- per-task Tox21 (test)
pt = {n: [auc(yt[~np.isnan(yt[:, j]), j], R[n]["tox_test"][~np.isnan(yt[:, j]), j]) for j in range(12)]
      for n in ("RF (ECFP4 counts+MACCS+descriptors)", "ChemBERTa-v1", "MolFormer-full", "PubChem-v1", "ENS ChemBERTa-v1 + MolFormer-full (prob mean)")}
tl = ["| task (test positives) | RF | ChemBERTa-v1 | MolFormer-full | PubChem-v1 | ENS CB+MF |", "|---|---|---|---|---|---|"]
for j, t in enumerate(TASKS):
    tl.append(f"| {t} ({int(np.nansum(yt[:, j]))}) | " + " | ".join(f"{pt[n][j]:.3f}" for n in pt) + " |")
pertask = "\n".join(tl)

# ---------------------------------------------------------------- hERG AUC by similarity to training set
bits = lambda sp: (F[f"herg_{sp}_cnt"] > 0).astype(np.float32)
A, Bm = bits("test"), bits("train")
inter = A @ Bm.T
sim = inter / np.maximum(A.sum(1)[:, None] + Bm.sum(1)[None, :] - inter, 1)
ms = sim.max(1)
edges = [0, 0.35, 0.45, 0.55, 0.7, 1.01]
cols = [("RF", RFN), ("ChemBERTa-v1", "ChemBERTa-v1"), ("MolFormer-full", "MolFormer-full"), ("PubChem-v1", "PubChem-v1"), ("ENS CB+MF", "ENS ChemBERTa-v1 + MolFormer-full (prob mean)")]
sl = ["| max Tanimoto to train | n | pos rate | " + " | ".join(c for c, _ in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (ms >= lo) & (ms < hi)
    if s.sum() < 30 or len(set(yte[s])) < 2:
        continue
    sl.append(f"| {lo:.2f}-{min(hi,1):.2f} | {s.sum()} | {yte[s].mean():.2f} | " + " | ".join(f"{auc(yte[s], R[n]['herg_test'][s]):.3f}" for _, n in cols) + " |")
simtab = "\n".join(sl)

# ---------------------------------------------------------------- recorded vs reproduced (MolFormer) and recorded ensemble check
summ = json.load(open(W / "out/molformer_summary.json"))
ens_h = auc(yte, R["ENS ChemBERTa-v1 + MolFormer-full (prob mean)"]["herg_test"])
rep = [f"MolFormer-full: hERG {summ['molformer-full']['det']['herg_test_auc']:.4f} vs recorded {summ['molformer-full']['recorded']['herg_test_auc']:.4f}; "
       f"Tox21 {summ['molformer-full']['det']['tox21_test_macro']:.4f} vs recorded {summ['molformer-full']['recorded']['tox21_test_macro']:.4f}",
       f"MolFormer-quick: hERG {summ['molformer-quick']['det']['herg_test_auc']:.4f} vs recorded {summ['molformer-quick']['recorded']['herg_test_auc']:.4f}; "
       f"Tox21 {summ['molformer-quick']['det']['tox21_test_macro']:.4f} vs recorded {summ['molformer-quick']['recorded']['tox21_test_macro']:.4f}",
       f"ENS ChemBERTa-v1 + MolFormer-full hERG test {ens_h:.4f} vs recorded dualhead_ensemble3/5/6 hERG 0.8691 (mean of the same two dual-head hERG outputs)"]
sto = "\n".join(f"- {k}: random-feature draws hERG {v['sto']['herg_mean']:.4f} ± {v['sto']['herg_sd']:.4f} (sd of 5), Tox21 {v['sto']['tox21_mean']:.4f} ± {v['sto']['tox21_sd']:.4f}; "
                f"mean per-molecule sd of the hERG probability between draws {v['sto']['herg_prob_sd_between_draws_mean']:.4f}; mean |p_draw - p_det| {v['sto']['herg_prob_absdiff_vs_det_mean']:.4f}"
                for k, v in summ.items())

out = "\n\n".join([
    "## Performance on the frozen splits (test; paired bootstrap over test molecules; hERG B=2000, Tox21 B=1000)", table,
    "## Reproduction of recorded numbers", "\n".join("- " + r for r in rep),
    "## MolFormer random-feature noise (deterministic_eval=False)", sto,
    "## Tox21 per task (test AUROC)", pertask,
    "## hERG test AUROC by similarity to the training set", simtab])
(W / "out/PERF_TABLES.md").write_text(out)
print(out)
