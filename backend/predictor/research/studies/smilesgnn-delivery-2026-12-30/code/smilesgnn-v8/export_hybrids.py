"""Fit and save the non-neural parts of the hybrids on ALL training rows (same recipes as the evaluated runs): RandomForest and GP2 graph
memory for hERG, Tox21 (12 forests; GP2 independent-task and multi-task ICM, class-weighted) and ClinTox (standardised strings).
Output export/hybrid/{herg,tox21,clintox}/{rf,gp2}.joblib, VERSIONS.txt. Verification (export/hybrid_verify.py) reproduces the frozen-test scores."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.ensemble import RandomForestClassifier

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
sys.path.insert(0, str(HERE / 'export'))
import final_test as F
import final_test_clintox as C
from mechanism import solve_observed, task_cov
from v10_memory import GraphMemory, encode, kernel
import hybrid_models as H

OUT = HERE / 'export/hybrid'


def forest_binary(strings, y, n_trees, balanced):
    x = H.featurize(strings)
    med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    xf = np.where(np.isfinite(x), x, med)
    kw = dict(class_weight='balanced_subsample') if balanced else {}
    return {'kind': 'binary', 'median': med, 'model': RandomForestClassifier(n_estimators=n_trees, n_jobs=10, random_state=0, **kw).fit(xf, y.astype(int))}


def graphs_of(strings):
    return H._graphs(strings)


def main():
    P.verify_environment()
    for d in ('herg', 'tox21', 'clintox'):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    # ---- hERG
    tr = pd.read_csv(F.SPLITS / 'herg_train.csv')
    s, y = tr.smiles.str.strip().tolist(), tr.y.values.astype(float)
    joblib.dump(forest_binary(s, y, 500, False), OUT / 'herg/rf.joblib', compress=3)
    g = GraphMemory.fit(graphs_of(s), y)
    joblib.dump({'kind': 'binary', 'vocab': g.vocab, 'reference': g.reference, 'mean': g.mean, 'alpha': g.alpha}, OUT / 'herg/gp2.joblib', compress=3)
    print('hERG done', flush=True)
    # ---- Tox21
    tr = pd.read_csv(F.SPLITS / 'tox21_train.csv')
    s, y = tr.smiles.str.strip().tolist(), tr[F.TASKS].values.astype(float)
    x = H.featurize(s)
    med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
    xf = np.where(np.isfinite(x), x, med)
    models = []
    for j in range(12):
        m = np.isfinite(y[:, j])
        models.append(RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight='balanced_subsample').fit(xf[m], y[m, j].astype(int)))
    joblib.dump({'kind': 'multi', 'median': med, 'model': models}, OUT / 'tox21/rf.joblib', compress=3)
    vocab, ref = encode(graphs_of(s))
    n = len(s)
    st, icm_post, info = solve_observed(kernel(ref, ref), np.eye(n), y, task_cov(y))
    joblib.dump({'kind': 'multi', 'vocab': vocab, 'reference': ref, 'coef_st': st.astype(np.float64), 'coef_icm': icm_post.astype(np.float64)},
                OUT / 'tox21/gp2.joblib', compress=3)
    print('Tox21 done', info, flush=True)
    # ---- ClinTox (all 1,459 standardised molecules of the Tox_pred list)
    tab, _ = C.toxpred_dataset()
    std = [C.standardise(x_) for x_ in tab.smiles]
    y = tab.y.values.astype(float)
    joblib.dump(forest_binary(std, y, 500, True), OUT / 'clintox/rf.joblib', compress=3)
    g = GraphMemory.fit(graphs_of(std), y)
    joblib.dump({'kind': 'binary', 'vocab': g.vocab, 'reference': g.reference, 'mean': g.mean, 'alpha': g.alpha}, OUT / 'clintox/gp2.joblib', compress=3)
    (OUT / 'VERSIONS.txt').write_text(f'python {sys.version.split()[0]}\nnumpy {np.__version__}\nscipy {scipy.__version__}\nscikit-learn {sklearn.__version__}\n'
                                      f'joblib {joblib.__version__}\nRDKit descriptor list length {len(H.Descriptors.descList)}\n')
    print('ClinTox done', flush=True)


if __name__ == '__main__':
    main()
