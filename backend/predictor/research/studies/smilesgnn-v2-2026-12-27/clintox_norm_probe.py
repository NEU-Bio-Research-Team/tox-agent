"""ClinTox before/after standardisation: what the conflicts are, and what string/fingerprint probes score.

Uses the paper's scaffold split (1184/148/148). Standardisation = normalise, largest organic fragment,
neutralise; rows whose standardised parent has conflicting labels are dropped, cross-split duplicates are
kept only in the strongest split (test > val > train).
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2lib as L
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

def ci(y, p, B=2000):
    r = np.random.RandomState(0); a = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if y[i].min() != y[i].max(): a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])

df = pd.read_csv(f"{L.ROOT}/data/clintox.csv.gz"); df["std"] = [L.standardise(s) for s in df.smiles]
g = df.groupby("std")
conf = [(k, grp) for k, grp in g if grp.CT_TOX.nunique() > 1]
print(f"rows={len(df)} parents={df['std'].nunique()} | parents with conflicting CT_TOX: {len(conf)} covering {sum(len(x) for _, x in conf)} rows "
      f"| positives inside conflicting groups: {int(sum(x.CT_TOX.sum() for _, x in conf))} of {int(df.CT_TOX.sum())}")
print("FDA_APPROVED pattern inside conflicting groups (tox row FDA, non-tox row FDA):")
pat = pd.Series([(int(x[x.CT_TOX == 1].FDA_APPROVED.iloc[0]), int(x[x.CT_TOX == 0].FDA_APPROVED.iloc[0])) for _, x in conf]).value_counts()
print(pat.to_string())
print("examples (toxic row | non-toxic row):")
for k, x in conf[:6]:
    print("  ", x[x.CT_TOX == 1].smiles.iloc[0][:70], "|", x[x.CT_TOX == 0].smiles.iloc[0][:70])

def feats(smi):
    m = Chem.MolFromSmiles(smi)
    return [len(smi), smi.count(".") + 1, sum(a.GetFormalCharge() != 0 for a in m.GetAtoms()), int("*" in smi), m.GetNumHeavyAtoms(), smi.count("["), int("@" in smi)]
for norm in (0, 1):
    d = L.load_clintox(bool(norm), print)
    tr, va, te = d["train"], d["val"], d["test"]; ytr, yte = tr[1][:, 13], te[1][:, 13]
    print(f"\n=== ClinTox {'standardised' if norm else 'raw'}: train {len(ytr)} (pos {int(ytr.sum())}) test {len(yte)} (pos {int(yte.sum())})")
    def rep(name, p):
        lo, hi = ci(yte, p); print(f"  {name:38s} AUROC {roc_auc_score(yte, p):.3f} [{lo:.3f},{hi:.3f}]  AUPRC {average_precision_score(yte, p):.3f}")
    tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, lowercase=False).fit(tr[0])
    rep("LR char 1-3gram tf-idf", LogisticRegression(max_iter=3000, class_weight="balanced", C=3).fit(tf.transform(tr[0]), ytr).predict_proba(tf.transform(te[0]))[:, 1])
    from sklearn.preprocessing import StandardScaler
    A, B = np.array([feats(s) for s in tr[0]], float), np.array([feats(s) for s in te[0]], float)
    sc = StandardScaler().fit(A)
    rep("LR 7 format features", LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(A), ytr).predict_proba(sc.transform(B))[:, 1])
    gen = L._GEN
    X = lambda ss: np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in ss])
    rep("RF ECFP4", RandomForestClassifier(500, class_weight="balanced_subsample", random_state=0, n_jobs=2).fit(X(tr[0]), ytr).predict_proba(X(te[0]))[:, 1])
    print("  mean charged atoms: tox %.2f | non-tox %.2f ; multi-component share: tox %.3f | non-tox %.3f" % (
        B[yte == 1, 2].mean() if False else np.mean([feats(s)[2] for s, y in zip(tr[0], ytr) if y == 1]),
        np.mean([feats(s)[2] for s, y in zip(tr[0], ytr) if y == 0]),
        np.mean([feats(s)[1] > 1 for s, y in zip(tr[0], ytr) if y == 1]), np.mean([feats(s)[1] > 1 for s, y in zip(tr[0], ytr) if y == 0])))
