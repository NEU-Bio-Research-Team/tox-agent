"""Tox21 thresholds and calibration the way the production artifacts were made: 3-fold scaffold CV over train + val (7,040 molecules),
out-of-fold predictions of every deployable Tox21 model, then per-task Platt calibration and a Youden-optimal threshold on a 0.01 grid, with the
per-fold thresholds and holdout Youden J mean/std (cv_thresholds, cv_holdout_youden_j_mean/std as in production's tox21_task_thresholds.json).
Models retrained per fold on 2/3 of the rows: TRcnn (v7 joint init, balanced loss, 8 epochs, seeds 0-2 averaged), RF (300 trees/task), GP2 ICM, RF + TRcnn.
Final deployed models are trained on the train split only, slightly more data than a fold model; the calibration is therefore mildly conservative.
Output: export/decision/tox21.json (replaces the validation-split version)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
sys.path.insert(0, str(HERE / 'export'))
import final_test as F
import final_test_clintox as C
import hybrid_models as H
import s8pre
from batches import DEVICE, Pool
from mechanism import solve_observed, task_cov
from s8models import MODELS
from s8parts import assignment
from s8recipe import fit_net, to_rows
from v10_memory import encode, kernel

OUT = HERE / 'export/decision'
GRID = np.arange(0.01, 0.96, 0.01)


def scaffold_groups(strings):
    out = []
    for s in strings:
        m = Chem.MolFromSmiles(s)
        try:
            sc = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
        except Exception:
            sc = ''
        out.append(sc if sc else '__acyclic__')
    return np.array(out)


def folds_for(groups, y, k=3):
    for seed in range(20270501, 20270501 + 200):
        f = assignment(groups, k, seed)
        ok = all((np.nansum(y[f != i] == 1, 0) > 0).all() and (np.nansum(y[f == i] == 1, 0) > 0).all() and
                 (np.nansum(y[f != i] == 0, 0) > 0).all() and (np.nansum(y[f == i] == 0, 0) > 0).all() for i in range(k))
        if ok:
            return f, seed
    raise ValueError('no label-complete fold assignment')


def platt(score, y):
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(np.asarray(score, float).reshape(-1, 1), y.astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def youden(p, y):
    best = (-1, 0.5, 0, 0)
    for t in GRID:
        pred = p >= t
        sens = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
        spec = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
        if sens + spec - 1 > best[0]:
            best = (sens + spec - 1, float(t), float(sens), float(spec))
    return best


def main():
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    tr = pd.read_csv(F.SPLITS / 'tox21_train.csv')
    va = pd.read_csv(F.SPLITS / 'tox21_val.csv')
    df = pd.concat([tr, va], ignore_index=True)
    strings = df.smiles.str.strip().tolist()
    y = df[F.TASKS].values.astype(float)
    n = len(strings)
    groups = scaffold_groups(strings)
    fold, seed = folds_for(groups, y)
    print('rows', n, 'scaffold groups', len(set(groups)), 'fold sizes', np.bincount(fold), 'fold seed', seed, flush=True)
    # ---- shared inputs
    arrays = C.encode_strings(strings)
    pool = object.__new__(Pool)
    pool.x = {k: torch.as_tensor(v, device=DEVICE) for k, v in arrays.items()}
    pool.n = n
    pool.tasks = F.TASKS
    pool.y = torch.as_tensor(y, dtype=torch.float32, device=DEVICE)
    pool.axes = torch.arange(pool.x['nodes'].size(1), device=DEVICE)
    x = H.featurize(strings)
    nodes, edges, nn = arrays['nodes'], arrays['edges'], arrays['n']
    vocab, blk = encode(((nodes[i], edges[i], nn[i]) for i in range(n)))
    K = kernel(blk, blk)
    src = s8pre.load_source('joint', F.PRE)[0]
    case, build = MODELS['tox21']['TRcnn']
    oof = {m: np.full((n, 12), np.nan) for m in ('TRcnn', 'RF', 'GP2_ICM')}
    for f in range(3):
        tri, evi = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        ps = [fit_net(pool, to_rows(tri), to_rows(evi), src=src, case=case, build=build, seed=s, kind='balanced', epochs=P.EPOCHS['tox21'])[0] for s in F.SEEDS]
        oof['TRcnn'][evi] = np.mean(ps, axis=0)
        med = np.nanmedian(np.where(np.isfinite(x[tri]), x[tri], np.nan), axis=0)
        xf = np.where(np.isfinite(x), x, med)
        for j in range(12):
            m = tri[np.isfinite(y[tri, j])]
            oof['RF'][evi, j] = RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight='balanced_subsample'
                                                       ).fit(xf[m], y[m, j].astype(int)).predict_proba(xf[evi])[:, 1]
        _, icm, _ = solve_observed(K[np.ix_(tri, tri)], K[np.ix_(evi, tri)], y[tri], task_cov(y[tri]))
        oof['GP2_ICM'][evi] = icm
        print('fold', f, 'done', flush=True)
    oof['RF + TRcnn'] = (oof['RF'] + oof['TRcnn']) / 2
    np.savez_compressed(HERE / 'export/decision/tox21_oof.npz', fold=fold, y=y, **{k.replace(' ', '_'): v for k, v in oof.items()})
    for m in ('RF', 'TRcnn'):
        pf = [np.mean([roc_auc_score(y[fold == f, j][np.isfinite(y[fold == f, j])], oof[m][fold == f, j][np.isfinite(y[fold == f, j])]) for j in range(12)]) for f in range(3)]
        pooled = np.mean([roc_auc_score(y[np.isfinite(y[:, j]), j], oof[m][np.isfinite(y[:, j]), j]) for j in range(12)])
        print(m, 'per-fold macro AUROC', np.round(pf, 3), 'mean %.3f | pooled across folds %.3f' % (np.mean(pf), pooled), flush=True)
    out = {}
    for m, S in oof.items():
        per = {}
        for j, t in enumerate(F.TASKS):
            ok = np.isfinite(y[:, j])
            s, yy, ff = S[ok, j], y[ok, j], fold[ok]
            a, b = platt(s, yy)
            p = 1 / (1 + np.exp(-(a * s + b)))
            J, thr, sens, spec = youden(p, yy)
            cvt, cvj = [], []
            for f in range(3):   # threshold fitted on the other two folds, J measured on the held-out fold (production's cv_* fields)
                tr_m, ho = ff != f, ff == f
                a2, b2 = platt(s[tr_m], yy[tr_m])
                p2 = 1 / (1 + np.exp(-(a2 * s + b2)))
                _, t2, _, _ = youden(p2[tr_m], yy[tr_m])
                pred = p2[ho] >= t2
                sn = (pred & (yy[ho] == 1)).sum() / max((yy[ho] == 1).sum(), 1)
                sp = (~pred & (yy[ho] == 0)).sum() / max((yy[ho] == 0).sum(), 1)
                cvt.append(t2); cvj.append(float(sn + sp - 1))
            ts = (np.log(thr / (1 - thr)) - b) / a if a else None
            per[t] = dict(platt_coef=a, platt_intercept=b, threshold_probability=thr, threshold_score=ts, youden_j=J, sensitivity=sens, specificity=spec,
                          auroc=float(roc_auc_score(yy, s)), n=int(len(yy)), n_pos=int(yy.sum()), cv_thresholds=cvt, cv_holdout_youden_j_mean=float(np.mean(cvj)),
                          cv_holdout_youden_j_std=float(np.std(cvj)), cv_n_splits=3, fit_split='train_val', reason='optimized_youden_j_cv')
        out[m] = per
    json.dump({'fit': '3-fold scaffold CV over train+val (7,040 molecules), out-of-fold predictions, per-task Platt + Youden on a 0.01 grid', 'models': out},
              open(OUT / 'tox21.json', 'w'), indent=1)
    for m in ('RF + TRcnn', 'TRcnn'):
        print(m, 'macro OOF AUROC %.3f' % np.mean([e['auroc'] for e in out[m].values()]), 'mean cv-holdout J %.3f' % np.mean([e['cv_holdout_youden_j_mean'] for e in out[m].values()]))
        print('  thresholds', {t: round(e['threshold_probability'], 2) for t, e in out[m].items()})


if __name__ == '__main__':
    main()
