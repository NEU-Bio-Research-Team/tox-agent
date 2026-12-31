"""hERG and ClinTox decision artifacts in the production style (Youden J on out-of-fold scores, cv_thresholds, holdout J mean/std).
hERG: 3-fold scaffold CV over train + val (10,755 molecules); models retrained per fold: C8 (P1d from v7 joint, plain loss, 16 epochs, seeds 0-2), RF (500
trees), GP2; combinations RF + C8 and C8 + GP2 (same arithmetic as at serving). KD8 and KD8 + GP2 need nested cross-fitted teachers per fold, so they keep the
validation-split calibration (flagged 'fit': validation split) instead.
ClinTox: the cts5 5-fold out-of-fold scores already used for calibration, now with cv_thresholds / holdout J across the 5 folds.
Output export/decision/{herg,clintox}.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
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
from export_decision_tox21_cv import folds_for, platt, scaffold_groups, youden
from s8models import MODELS
from s8recipe import fit_net, to_rows
from v10_memory import encode, fit_coeff, kernel

OUT = HERE / 'export/decision'


def entry(s, y, fold, nfold):
    a, b = platt(s, y)
    p = 1 / (1 + np.exp(-(a * s + b)))
    J, thr, sens, spec = youden(p, y)
    cvt, cvj = [], []
    for f in range(nfold):
        tr, ho = fold != f, fold == f
        a2, b2 = platt(s[tr], y[tr])
        p2 = 1 / (1 + np.exp(-(a2 * s + b2)))
        _, t2, _, _ = youden(p2[tr], y[tr])
        pred = p2[ho] >= t2
        sn = (pred & (y[ho] == 1)).sum() / max((y[ho] == 1).sum(), 1)
        sp = (~pred & (y[ho] == 0)).sum() / max((y[ho] == 0).sum(), 1)
        cvt.append(t2); cvj.append(float(sn + sp - 1))
    ts = (np.log(thr / (1 - thr)) - b) / a if a else None
    return dict(platt_coef=a, platt_intercept=b, threshold_probability=thr, threshold_score=ts, youden_j=J, sensitivity=sens, specificity=spec,
                auroc=float(roc_auc_score(y, s)), n=int(len(y)), n_pos=int(y.sum()), cv_thresholds=cvt, cv_holdout_youden_j_mean=float(np.mean(cvj)),
                cv_holdout_youden_j_std=float(np.std(cvj)), cv_n_splits=nfold, reason='optimized_youden_j_cv')


def main():
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    tr = pd.read_csv(F.SPLITS / 'herg_train.csv')
    va = pd.read_csv(F.SPLITS / 'herg_val.csv')
    df = pd.concat([tr, va], ignore_index=True)
    strings = df.smiles.str.strip().tolist()
    y = df.y.values.astype(float)
    n = len(strings)
    fold, seed = folds_for(scaffold_groups(strings), y.reshape(-1, 1))
    print('hERG rows', n, 'fold sizes', np.bincount(fold), 'seed', seed, flush=True)
    arrays = C.encode_strings(strings)
    pool = object.__new__(Pool)
    pool.x = {k: torch.as_tensor(v, device=DEVICE) for k, v in arrays.items()}
    pool.n, pool.tasks = n, ['y']
    pool.y = torch.as_tensor(y.reshape(-1, 1), dtype=torch.float32, device=DEVICE)
    pool.axes = torch.arange(pool.x['nodes'].size(1), device=DEVICE)
    x = H.featurize(strings)
    nodes, edges, nn = arrays['nodes'], arrays['edges'], arrays['n']
    _, blk = encode(((nodes[i], edges[i], nn[i]) for i in range(n)))
    K = kernel(blk, blk)
    src = s8pre.load_source('joint', F.PRE)[0]
    case, build = MODELS['herg']['P1d']
    oof = {m: np.full(n, np.nan) for m in ('C8', 'RF', 'GP2')}
    for f in range(3):
        tri, evi = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        ps = [fit_net(pool, to_rows(tri), to_rows(evi), src=src, case=case, build=build, seed=s, kind='plain', epochs=P.EPOCHS['herg'])[0].reshape(-1) for s in F.SEEDS]
        oof['C8'][evi] = np.mean(ps, axis=0)
        med = np.nanmedian(np.where(np.isfinite(x[tri]), x[tri], np.nan), axis=0)
        xf = np.where(np.isfinite(x), x, med)
        oof['RF'][evi] = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0).fit(xf[tri], y[tri].astype(int)).predict_proba(xf[evi])[:, 1]
        mu, alpha = fit_coeff(K[np.ix_(tri, tri)], y[tri])
        oof['GP2'][evi] = mu + K[np.ix_(evi, tri)] @ alpha
        print('fold', f, 'done', flush=True)
    oof['RF + C8'] = (oof['RF'] + oof['C8']) / 2
    oof['C8 + GP2'] = (oof['C8'] + oof['GP2']) / 2
    np.savez_compressed(OUT / 'herg_oof.npz', fold=fold, y=y, **{k.replace(' ', '_').replace('+', 'p'): v for k, v in oof.items()})
    for m in ('RF', 'C8', 'GP2'):
        pf = [roc_auc_score(y[fold == f], oof[m][fold == f]) for f in range(3)]
        print(m, 'per-fold AUROC', np.round(pf, 3), 'mean %.3f' % np.mean(pf), flush=True)
    models = {m: dict(entry(oof[m], y, fold, 3), fit_split='train_val (3-fold scaffold CV, 10,755 molecules)') for m in ['C8', 'RF', 'GP2', 'RF + C8', 'C8 + GP2']}
    old = json.load(open(OUT / 'herg_validation_split.json'))['models']
    for m in ('KD8', 'KD8 + GP2'):
        models[m] = dict(old[m], fit_split='validation split only (nested teachers per fold not run)')
    json.dump({'fit': 'C8, RF, GP2, RF + C8, C8 + GP2: 3-fold scaffold CV over train+val; KD8 and KD8 + GP2: validation split', 'models': models}, open(OUT / 'herg.json', 'w'), indent=1)
    for m, e in models.items():
        print('hERG', m, 'thr %.2f sens %.2f spec %.2f J %.2f' % (e['threshold_probability'], e['sensitivity'], e['specificity'], e['youden_j']), '| cv J %.2f +/- %.2f' % (e.get('cv_holdout_youden_j_mean', float('nan')), e.get('cv_holdout_youden_j_std', float('nan'))))
    # ---- ClinTox: cts5 OOF with fold-level stability
    zs = [np.load(F.OUT / f'clintox_cv_f{f}.npz') for f in range(5)]
    yc = np.concatenate([z['y'] for z in zs])
    fc = np.concatenate([np.full(len(z['y']), f) for f, z in enumerate(zs)])
    cl = {}
    for name, key in (('P1d_joint_comp_aug', 'aug|P1d_joint_comp'), ('P1d_joint_std', 'std|P1d_joint'), ('RF', 'std|RF'), ('GP2', 'std|GP2')):
        cl[name] = dict(entry(np.concatenate([z[key] for z in zs]), yc, fc, 5), fit_split='cts5 5-fold out-of-fold scores (1,380 molecules, 59 positives)')
    json.dump({'fit': 'pooled out-of-fold scores of the cts5 5-fold CV; indicative only (59 positives)', 'models': cl}, open(OUT / 'clintox.json', 'w'), indent=1)
    for m, e in cl.items():
        print('ClinTox', m, 'thr %.2f sens %.2f spec %.2f J %.2f' % (e['threshold_probability'], e['sensitivity'], e['specificity'], e['youden_j']), '| cv J %.2f +/- %.2f' % (e['cv_holdout_youden_j_mean'], e['cv_holdout_youden_j_std']))


if __name__ == '__main__':
    main()
