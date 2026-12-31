"""Calibration (Platt) and decision thresholds for the deployable models, in the style of the production artifacts
(Youden J threshold; per-task thresholds on a 0.01 grid for Tox21).
hERG / Tox21: fitted on the VALIDATION split (1,344 / 782 molecules). None of the exported networks, RF or GP2 objects was trained on it.
ClinTox: no held-out split exists for the exported models (they use every molecule), so calibration comes from the pooled out-of-fold scores of
the cts5 5-fold CV (59 positives): low confidence, treat the ClinTox threshold as indicative.
Output export/decision/{herg,tox21,clintox}.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE / 'export'))
import final_test as F
import hybrid_models as H

OUT = HERE / 'export/decision'
OUT.mkdir(parents=True, exist_ok=True)


def platt(score, y):
    z = np.asarray(score, float).reshape(-1, 1)
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(z, y.astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def sig(a, b, s):
    return 1 / (1 + np.exp(-(a * np.asarray(s, float) + b)))


def youden(prob, y, grid):
    best = (-1, None, None, None)
    for t in grid:
        pred = prob >= t
        sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best[0]:
            best = (sens + spec - 1, float(t), float(sens), float(spec))
    return best


def entry(score, y, grid):
    a, b = platt(score, y)
    p = sig(a, b, score)
    j, t, sens, spec = youden(p, y, grid)
    # threshold on the raw score that corresponds to the calibrated threshold
    ts = (np.log(t / (1 - t)) - b) / a if a != 0 else None
    return dict(platt_coef=a, platt_intercept=b, threshold_probability=t, threshold_score=ts, youden_j=j, sensitivity=sens, specificity=spec,
                auroc=float(roc_auc_score(y, score)), n=int(len(y)), n_pos=int(y.sum()))


def main():
    h = H.Hybrid(HERE / 'export/hybrid', heads=HERE / 'export/checkpoints')
    grid = np.arange(0.01, 0.96, 0.01)
    # ---- hERG (validation split)
    va = pd.read_csv(F.SPLITS / 'herg_val.csv')
    s = h.herg(va.smiles.str.strip().tolist())
    y = va.y.values.astype(float)
    herg = {'fit': 'validation split (1,344 molecules), not used by any exported model', 'models': {m: entry(s[m], y, grid) for m in ['C8', 'KD8', 'RF', 'GP2', 'RF + C8', 'C8 + GP2', 'KD8 + GP2']}}
    json.dump(herg, open(OUT / 'herg.json', 'w'), indent=1)
    # ---- Tox21 (validation split), per task
    va = pd.read_csv(F.SPLITS / 'tox21_val.csv')
    s = h.tox21(va.smiles.str.strip().tolist())
    y = va[F.TASKS].values.astype(float)
    models = {}
    for m in ['TRcnn', 'RF', 'RF + TRcnn', 'GP2_ICM']:
        per = {}
        for j, t in enumerate(F.TASKS):
            ok = np.isfinite(y[:, j])
            if ok.sum() and 0 < y[ok, j].sum() < ok.sum():
                per[t] = entry(s[m][ok, j], y[ok, j], grid)
        models[m] = per
    json.dump({'fit': 'validation split (782 molecules), per task', 'models': models}, open(OUT / 'tox21.json', 'w'), indent=1)
    # ---- ClinTox: pooled out-of-fold scores of cts5 CV
    zs = [np.load(F.OUT / f'clintox_cv_f{f}.npz') for f in range(5)]
    y = np.concatenate([z['y'] for z in zs])
    cl = {}
    for name, key in (('P1d_joint_comp_aug', 'aug|P1d_joint_comp'), ('P1d_joint_std', 'std|P1d_joint'), ('RF', 'std|RF'), ('GP2', 'std|GP2')):
        cl[name] = entry(np.concatenate([z[key] for z in zs]), y, grid)
    json.dump({'fit': 'pooled out-of-fold scores of the cts5 5-fold CV (1,380 molecules, 59 positives); indicative only', 'models': cl}, open(OUT / 'clintox.json', 'w'), indent=1)
    for f, d in (('herg', herg['models']), ('clintox', cl)):
        for m, e in d.items():
            print(f, m, 'thr %.2f sens %.2f spec %.2f J %.2f AUROC %.3f' % (e['threshold_probability'], e['sensitivity'], e['specificity'], e['youden_j'], e['auroc']))
    print('tox21 RF + TRcnn thresholds', {t: e['threshold_probability'] for t, e in models['RF + TRcnn'].items()})


if __name__ == '__main__':
    main()
