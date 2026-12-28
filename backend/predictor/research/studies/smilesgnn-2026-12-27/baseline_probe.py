import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
man = json.load(open("/home/minhquang/tox-agent/backend/predictor/evals/benchmark/manifests/eval-split-v1.json"))["datasets"]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def canon(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m else None
def fp(s):
    m = Chem.MolFromSmiles(s); a = np.zeros(2048, np.uint8); DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a); return a
def boot(y, p, B=1000):
    r = np.random.RandomState(0); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max(): a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

# ---------------- hERG
h = pd.read_csv("/home/minhquang/tox-agent/data/herg_karim.tab", sep="\t")
h["c"] = [canon(s) for s in h.Drug]; h = h.dropna(subset=["c", "Y"])
test = man["herg"]["test"]; tc = {canon(e["canonical_smiles"]): e["label"] for e in test}
te = h[h.c.isin(tc)].drop_duplicates("c"); tr = h[~h.c.isin(tc)].drop_duplicates("c")
yte = np.array([tc[c] for c in te.c]); ytr = tr.Y.astype(int).values
print(f"hERG: train {len(tr)} (all rows outside the frozen test) | test matched {len(te)} of {len(test)}")
tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, lowercase=False).fit(tr.c)
p = LogisticRegression(max_iter=3000, C=3).fit(tf.transform(tr.c), ytr).predict_proba(tf.transform(te.c))[:, 1]
lo, hi = boot(yte, p); print(f"  LR on SMILES char 1-3gram tf-idf   AUROC {roc_auc_score(yte,p):.3f} [{lo:.3f},{hi:.3f}]")
Xtr = np.array([fp(s) for s in tr.c]); Xte = np.array([fp(s) for s in te.c])
p = RandomForestClassifier(300, random_state=0, n_jobs=2).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
lo, hi = boot(yte, p); print(f"  Random forest on ECFP4 (r=2,2048)  AUROC {roc_auc_score(yte,p):.3f} [{lo:.3f},{hi:.3f}]")
print("  served ChemBERTa dual head          AUROC 0.837 [0.821,0.851] (frozen report)")

# ---------------- Tox21
d = pd.read_csv("/home/minhquang/tox-agent/data/tox21.csv.gz"); tasks = list(man["tox21"]["tasks"])
d["c"] = [canon(s) for s in d.smiles]; d = d.dropna(subset=["c"])
tt = man["tox21"]["test"]; tmap = {canon(e["canonical_smiles"]): e["labels"] for e in tt}
te = d[d.c.isin(tmap)].drop_duplicates("c"); tr = d[~d.c.isin(tmap)].drop_duplicates("c")
print(f"\nTox21: train {len(tr)} | test matched {len(te)} of {len(tt)}")
tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, lowercase=False).fit(tr.c)
Ttr, Tte = tf.transform(tr.c), tf.transform(te.c)
Xtr = np.array([fp(s) for s in tr.c]); Xte = np.array([fp(s) for s in te.c])
res = {"char-ngram LR": [], "ECFP4 RF": []}; rows = []
for t in tasks:
    mtr = tr[t].notna().values; yt = tr[t].values[mtr].astype(int)
    yv = np.array([tmap[c][t] if tmap[c][t] is not None and not (isinstance(tmap[c][t], float) and np.isnan(tmap[c][t])) else np.nan for c in te.c], float)
    mte = ~np.isnan(yv)
    if yv[mte].min() == yv[mte].max(): continue
    a = roc_auc_score(yv[mte], LogisticRegression(max_iter=3000, C=1, class_weight="balanced").fit(Ttr[mtr], yt).predict_proba(Tte[mte])[:, 1])
    b = roc_auc_score(yv[mte], RandomForestClassifier(200, random_state=0, n_jobs=2, class_weight="balanced_subsample").fit(Xtr[mtr], yt).predict_proba(Xte[mte])[:, 1])
    res["char-ngram LR"].append(a); res["ECFP4 RF"].append(b); rows.append((t, int(mte.sum()), a, b))
for t, n, a, b in rows: print(f"  {t:14s} n={n:3d}  char-ngram LR {a:.3f}   ECFP4 RF {b:.3f}")
for k, v in res.items(): print(f"Tox21 macro AUROC ({len(v)} tasks), {k:14s}: {np.mean(v):.3f}")
print("Tox21 served ChemBERTa dual head: 0.759 (frozen report)")
