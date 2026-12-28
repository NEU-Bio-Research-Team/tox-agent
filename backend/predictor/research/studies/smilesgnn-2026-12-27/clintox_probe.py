import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, re
from collections import defaultdict
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

df = pd.read_csv("/home/minhquang/tox-agent/data/clintox.csv.gz")
df["y"] = df["CT_TOX"].astype(int)
mols = [Chem.MolFromSmiles(s) for s in df.smiles]
df = df[[m is not None for m in mols]].reset_index(drop=True); mols = [m for m in mols if m is not None]
print("parsed", len(df), "positives", int(df.y.sum()))

# DeepChem-style scaffold split: scaffold sets sorted by size (desc), 80/10/10
sc = defaultdict(list)
for i, m in enumerate(mols):
    try: s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception: s = ""
    sc[s].append(i)
sets = sorted(sc.values(), key=lambda x: (len(x), x[0]), reverse=True)
n = len(df); tr, va, te = [], [], []
for s in sets:
    if len(tr) + len(s) > 0.8 * n:
        if len(tr) + len(va) + len(s) > 0.9 * n: te += s
        else: va += s
    else: tr += s
tr, va, te = map(np.array, (tr, va, te))
print("split sizes", len(tr), len(va), len(te), "| test positives", int(df.y[te].sum()), "train positives", int(df.y[tr].sum()))

def feats_simple(smi, m):
    ncomp = smi.count(".") + 1
    charged = sum(1 for a in m.GetAtoms() if a.GetFormalCharge() != 0)
    chir = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
    spec = sum(1 for _, t in chir if t != "?")
    return [len(smi), ncomp, charged, int("*" in smi), len(chir), spec, spec / max(1, len(chir)), m.GetNumHeavyAtoms(),
            Descriptors.MolWt(m), rdMolDescriptors.CalcNumRings(m), int("@" in smi), smi.count("["),
            sum(1 for a in m.GetAtoms() if a.GetSymbol() not in "CNOSFPH" and a.GetSymbol() not in ("Cl","Br","I"))]
S = np.array([feats_simple(s, m) for s, m in zip(df.smiles, mols)], float)
names = ["smiles_len","n_components","n_charged_atoms","has_star","n_chiral_centres","n_stereo_specified","frac_stereo_specified","heavy_atoms","mol_wt","rings","has_@","n_brackets","n_exotic_atoms"]
y = df.y.values
def ci(yt, p, B=2000, seed=0):
    r = np.random.RandomState(seed); a = []
    for _ in range(B):
        idx = r.randint(0, len(yt), len(yt))
        if yt[idx].min() == yt[idx].max(): continue
        a.append(roc_auc_score(yt[idx], p[idx]))
    return np.percentile(a, [2.5, 97.5])
def report(name, p):
    lo, hi = ci(y[te], p)
    print(f"{name:46s} test AUROC {roc_auc_score(y[te], p):.3f} [{lo:.3f},{hi:.3f}]  AUPRC {average_precision_score(y[te], p):.3f}")

print("\n== single hand-made feature, AUROC on the test split (sign-agnostic: max(a,1-a) shown as raw a) ==")
for j, nm in enumerate(names):
    a = roc_auc_score(y[te], S[te, j]); print(f"  {nm:24s} {a:.3f}")
from sklearn.preprocessing import StandardScaler
sc_ = StandardScaler().fit(S[tr]); 
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc_.transform(S[tr]), y[tr])
report("LR on 13 string/format features", lr.predict_proba(sc_.transform(S[te]))[:, 1])
tf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, lowercase=False).fit(df.smiles[tr])
lr2 = LogisticRegression(max_iter=3000, class_weight="balanced", C=3).fit(tf.transform(df.smiles[tr]), y[tr])
report("LR on SMILES char 1-3gram tf-idf", lr2.predict_proba(tf.transform(df.smiles[te]))[:, 1])
def ecfp(m, r=2, nb=2048):
    v = AllChem.GetMorganFingerprintAsBitVect(m, r, nBits=nb); return np.array(v, dtype=np.uint8)
X = np.array([ecfp(m) for m in mols])
rf = RandomForestClassifier(500, class_weight="balanced_subsample", random_state=0, n_jobs=2).fit(X[tr], y[tr])
report("Random forest on ECFP4", rf.predict_proba(X[te])[:, 1])
lr3 = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1).fit(X[tr], y[tr])
report("LR on ECFP4", lr3.predict_proba(X[te])[:, 1])

print("\n== class-conditional format statistics over the whole file (CT_TOX = 1 vs 0) ==")
for j, nm in enumerate(["smiles_len","n_components","n_charged_atoms","has_star","frac_stereo_specified","n_brackets"]):
    k = names.index(nm); print(f"  {nm:24s} tox mean {S[y==1,k].mean():.2f} | non-tox mean {S[y==0,k].mean():.2f}")
print("  fraction multi-component: tox %.3f | non-tox %.3f" % ((S[y==1,1]>1).mean(), (S[y==0,1]>1).mean()))
fda = df.FDA_APPROVED.values
print("  CT_TOX=1 split by FDA_APPROVED: FDA=0 ->", int(((y==1)&(fda==0)).sum()), "| FDA=1 ->", int(((y==1)&(fda==1)).sum()), "| FDA=0 & CT_TOX=0 ->", int(((y==0)&(fda==0)).sum()))
print("  test split: positives with FDA=0:", int(((y[te]==1)&(fda[te]==0)).sum()), "of", int(y[te].sum()))

# canonical duplicates (stripped of salts, stereo)
def core(m):
    frags = Chem.GetMolFrags(m, asMols=True); big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    return Chem.MolToSmiles(big, isomericSmiles=False)
cores = pd.Series([core(m) for m in mols]); dup = cores.duplicated(keep=False)
print("\n  molecules sharing a salt-stripped, stereo-free parent with another row:", int(dup.sum()))
tr_cores = set(cores[tr]); leak = [i for i in te if cores[i] in tr_cores]
print("  test rows whose parent also occurs in train:", len(leak), "of", len(te), "| positives among them:", int(y[leak].sum()) if leak else 0)
