"""Which part of ClinTox's string leakage is writing style, charge, salts or true duplicates?
Normalisation ladder on the paper's scaffold split, plus the same style check on hERG and Tox21."""
import sys, os, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2lib as L
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

def ci(y, p, B=2000):
    r = np.random.RandomState(0); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max(): a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])
def lowercase_aromatic(s): return int(bool(re.search(r"(?<![A-Za-z])c|\[nH\]|(?<![A-Za-z])n(?![a-z])|(?<![A-Za-z])o(?![a-z])|(?<![A-Za-z])s(?![a-z])", s)))
def largest(smi):
    m = Chem.MolFromSmiles(smi); f = Chem.GetMolFrags(m, asMols=True); return Chem.MolToSmiles(max(f, key=lambda x: x.GetNumHeavyAtoms()))
def neutral(smi):
    from rdkit.Chem.MolStandardize import rdMolStandardize as R
    m = Chem.MolFromSmiles(smi); m = R.Uncharger().uncharge(m); return Chem.MolToSmiles(m)

# ---- ClinTox ladder (same rows, same split assignment; only the string/molecule representation changes)
d = L.load_clintox(False, print); tr, va, te = d["train"], d["val"], d["test"]
ytr, yte = tr[1][:, 13], te[1][:, 13]
allr = tr[0] + va[0] + te[0]; yall = np.concatenate([tr[1][:, 13], va[1][:, 13], te[1][:, 13]])
la = np.array([lowercase_aromatic(s) for s in allr])
print(f"ClinTox raw: share of rows written with lowercase aromatic atoms: toxic {la[yall==1].mean():.3f} | non-toxic {la[yall==0].mean():.3f}")
print(f"  one-feature AUROC of 'written aromatic-lowercase' on test: {roc_auc_score(yte, [lowercase_aromatic(s) for s in te[0]]):.3f}")
steps = [("0 raw string", lambda s: s), ("1 RDKit canonical only", L.canon), ("2 canonical + largest fragment", largest),
         ("3 + neutralise charges", lambda s: neutral(largest(s))), ("4 full standardise (no row filtering)", L.standardise)]
print("\nchar 1-3gram LR, test AUROC (rows unchanged, 10 test positives):")
for name, f in steps:
    a, b = [f(s) for s in tr[0]], [f(s) for s in te[0]]
    tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, lowercase=False).fit(a)
    p = LogisticRegression(max_iter=3000, class_weight="balanced", C=3).fit(tf.transform(a), ytr).predict_proba(tf.transform(b))[:, 1]
    lo, hi = ci(yte, p); print(f"  {name:40s} {roc_auc_score(yte, p):.3f} [{lo:.3f},{hi:.3f}]")

# ---- does hERG / Tox21 carry the same style signal?
print("\nhERG (frozen split): style share by label and raw-vs-canonical probe")
h = L.load_herg(); a, ya = h["train"][0], h["train"][1][:, 0]; b, yb = h["test"][0], h["test"][1][:, 0]
la = np.array([lowercase_aromatic(s) for s in a])
print(f"  train rows with lowercase aromatic: blockers {la[ya==1].mean():.3f} | non-blockers {la[ya==0].mean():.3f}")
for nm, f in (("raw", lambda s: s), ("canonical", L.canon)):
    A, B = [f(s) for s in a], [f(s) for s in b]
    tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, lowercase=False).fit(A)
    p = LogisticRegression(max_iter=3000, C=3).fit(tf.transform(A), ya).predict_proba(tf.transform(B))[:, 1]
    lo, hi = ci(yb, p); print(f"  char 1-3gram LR on {nm:9s} test AUROC {roc_auc_score(yb, p):.3f} [{lo:.3f},{hi:.3f}]")
print("\nTox21 (frozen split): style share, macro char-ngram LR on raw vs canonical")
t = L.load_tox21(); a, Ya = t["train"]; b, Yb = t["test"]
for nm, f in (("raw", lambda s: s), ("canonical", lambda s: L.canon(s) or s)):
    A, B = [f(s) for s in a], [f(s) for s in b]
    tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, lowercase=False).fit(A)
    Xa, Xb = tf.transform(A), tf.transform(B); sc = []
    for c in L.COLS["tox21"]:
        m = ~np.isnan(Ya[:, c]); mb = ~np.isnan(Yb[:, c])
        if len(set(Yb[mb, c])) < 2: continue
        sc.append(roc_auc_score(Yb[mb, c], LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xa[m], Ya[m, c]).predict_proba(Xb[mb])[:, 1]))
    print(f"  {nm:9s} macro AUROC {np.mean(sc):.3f}")
