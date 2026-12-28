"""Non-neural baselines on the same CTS5 folds (trained on train+val folds, a slight advantage over the models)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2lib as L
from rdkit import Chem
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from analyze import ci_boot
out = {"ECFP4 RF": ([], []), "char 1-3gram LR": ([], []), "ECFP4 LR": ([], [])}; Yall = []
for f in range(5):
    d = L.load_clintox_cv(f, 5, lambda *a: None); trs = d["train"][0] + d["val"][0]; ytr = np.concatenate([d["train"][1][:, 13], d["val"][1][:, 13]])
    te, yte = d["test"][0], d["test"][1][:, 13]; Yall.append(yte)
    X = lambda ss: np.array([L._GEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in ss])
    Xtr, Xte = X(trs), X(te)
    out["ECFP4 RF"][0].append(RandomForestClassifier(500, class_weight="balanced_subsample", random_state=0, n_jobs=2).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    out["ECFP4 LR"][0].append(LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, lowercase=False).fit(trs)
    out["char 1-3gram LR"][0].append(LogisticRegression(max_iter=3000, class_weight="balanced", C=3).fit(tf.transform(trs), ytr).predict_proba(tf.transform(te))[:, 1])
Y = np.concatenate(Yall)
print(f"CTS5 baselines, pooled out-of-fold AUROC over {len(Y)} molecules, {int(Y.sum())} positives")
for k, (P, _) in out.items():
    P = np.concatenate(P); lo, hi = ci_boot(Y, P); print(f"  {k:18s} {roc_auc_score(Y, P):.3f} [{lo:.3f},{hi:.3f}]")
