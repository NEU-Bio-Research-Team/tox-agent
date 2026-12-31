"""ClinTox 5-fold CV (v3 cts5 folds, 59 positives over 1,380 held-out molecules) for the v8/v10 families. Descriptive; fixed before running.

Training rows of fold f = clintox_cts5_f<f>_train + _val (no early stopping, fixed epochs); scored on clintox_cts5_f<f>_test.
Regimes: raw (raw strings both sides) | std (standardised both sides) | aug (train on standardised + 4 random-order SMILES per molecule,
8 epochs instead of 16; scored on standardised canonical strings; networks only).
Models: P1d from v7 joint / joint_half / joint_comp, P1b from joint (plain BCE, 16 epochs, seeds 0-2 averaged), GP2 (v10 graph kernel),
RF (ECFP4 counts + MACCS + RDKit descriptors, 500 trees), rank-mean combos RF+P1d_joint, GP2+P1d_joint, RF+GP2.
Metric: mean over the 5 folds of AUROC and AP; paired bootstrap over test molecules within each fold (2000 draws).
  python exp_clintox_cv.py run <fold>   |   python exp_clintox_cv.py report
"""
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import s8paths as P
from s8paths import HERE
import final_test_clintox as C
import final_test as F
import s8pre
from batches import DEVICE
from s8models import MODELS
from s8recipe import fit_net, to_rows
from v10_memory import GraphMemory

OUT = F.OUT
NETS = [('P1d_joint', 'P1d', 'joint'), ('P1d_joint_half', 'P1d', 'joint_half'), ('P1d_joint_comp', 'P1d', 'joint_comp'), ('P1b_joint', 'P1b', 'joint')]
AUG_NETS = NETS[:3]
rk = lambda a: rankdata(a) / len(a)


def augment(strings, labels, k=4, seed=0):
    rng = np.random.default_rng(seed)
    out, ys = [], []
    for s, y in zip(strings, labels):
        m = Chem.MolFromSmiles(s)
        out.append(s); ys.append(y)
        seen = {s}
        for _ in range(k):
            for _try in range(10):
                r = Chem.MolToSmiles(m, canonical=False, doRandom=True)
                if r not in seen and len(r) <= 230:   # longer strings overflow the ring-index range of the v7 encoder
                    seen.add(r); out.append(r); ys.append(y)
                    break
    return out, np.array(ys)


def run_fold(f):
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    sp = F.SPLITS
    tr = pd.concat([pd.read_csv(sp / f'clintox_cts5_f{f}_train.csv'), pd.read_csv(sp / f'clintox_cts5_f{f}_val.csv')], ignore_index=True)
    te = pd.read_csv(sp / f'clintox_cts5_f{f}_test.csv')
    raw_tr, raw_te = tr.smiles.str.strip().tolist(), te.smiles.str.strip().tolist()
    ytr, yte = tr.y.values.astype(float), te.y.values.astype(float)
    std_tr, std_te = [C.standardise(s) for s in raw_tr], [C.standardise(s) for s in raw_te]
    assert None not in std_tr and None not in std_te
    res = {}
    aug_s, aug_y = augment(std_tr, ytr)   # one call: strings and labels must stay aligned
    assert len(aug_s) == len(aug_y)
    for regime, (trs, tes, ytrain, nets, epochs) in {
            'raw': (raw_tr, raw_te, ytr, NETS, 16), 'std': (std_tr, std_te, ytr, NETS, 16),
            'aug': (aug_s, std_te, aug_y, AUG_NETS, 8)}.items():
        pool, arrays = C.make_pool(trs + tes, np.concatenate([ytrain, yte]))
        n = len(trs)
        tr_rows, te_rows = to_rows(np.arange(n)), to_rows(n + np.arange(len(tes)))
        r = {}
        for name, model, init in nets:
            src = s8pre.load_source(init, F.PRE)[0]
            case, build = MODELS['herg'][model]
            ps = [fit_net(pool, tr_rows, te_rows, src=src, case=case, build=build, seed=s, kind='plain', epochs=epochs, tmax=32)[0].reshape(-1)
                  for s in F.SEEDS]
            r[name] = np.mean(ps, axis=0)
        if regime != 'aug':
            nodes, edges, nn = arrays['nodes'], arrays['edges'], arrays['n']
            g = lambda ix: ((nodes[i], edges[i], nn[i]) for i in ix)
            r['GP2'] = GraphMemory.fit(g(range(n)), ytrain).predict(g(range(n, n + len(tes))))
            Xtr, Xte = C.rf_features(trs), C.rf_features(tes)
            med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
            fill = lambda X: np.where(np.isfinite(X), X, med)
            r['RF'] = RandomForestClassifier(n_estimators=500, n_jobs=6, random_state=0, class_weight='balanced_subsample'
                                             ).fit(fill(Xtr), ytr.astype(int)).predict_proba(fill(Xte))[:, 1]
            r['RF + P1d_joint'] = (rk(r['RF']) + rk(r['P1d_joint'])) / 2
            r['GP2 + P1d_joint'] = (rk(r['GP2']) + rk(r['P1d_joint'])) / 2
            r['RF + GP2'] = (rk(r['RF']) + rk(r['GP2'])) / 2
        for m, p in r.items():
            res[f'{regime}|{m}'] = p
        print('fold', f, regime, 'done', flush=True)
    np.savez_compressed(OUT / f'clintox_cv_f{f}.npz', y=yte, **res)


def report():
    folds = [np.load(OUT / f'clintox_cv_f{f}.npz') for f in range(5)]
    keys = [k for k in folds[0].files if k != 'y']
    ys = [z['y'] for z in folds]
    rng = np.random.default_rng(20261230)
    idx = [rng.integers(0, len(y), (2000, len(y))) for y in ys]
    ok = np.ones(2000, bool)
    for y, ii in zip(ys, idx):
        ok &= np.array([0 < y[i].sum() < len(i) for i in ii])

    def fold_metric(fn):
        return {k: np.mean([fn(y, z[k]) for y, z in zip(ys, folds)]) for k in keys}
    auc, ap = fold_metric(roc_auc_score), fold_metric(average_precision_score)
    boot = {k: np.mean([[roc_auc_score(y[i], z[k][i]) for i in ii[ok]] for y, z, ii in zip(ys, folds, idx)], axis=0) for k in keys}
    lines = ['# ClinTox 5-fold CV (cts5; 1,380 held-out molecules, 59 positives), v8/v10 families', '',
             f'Mean over 5 folds. AUROC CI: paired bootstrap over test molecules within folds ({int(ok.sum())} valid draws). '
             'raw = raw strings, std = standardised strings both sides, aug = trained on standardised + random-order SMILES, scored on standardised.', '']
    for regime in ('raw', 'std', 'aug'):
        ks = sorted([k for k in keys if k.startswith(regime + '|')], key=lambda k: -auc[k])
        top = ks[0]
        lines += [f'## {regime}', '', '| # | model | AUROC [CI] | AUPRC | vs #1 [CI] |', '|---|---|---|---|---|']
        for r, k in enumerate(ks, 1):
            d = boot[k] - boot[top]
            lo, hi = np.percentile(d, [2.5, 97.5])
            lines.append(f'| {r} | {k.split("|", 1)[1]} | {auc[k]:.3f} [{np.percentile(boot[k], 2.5):.3f}, {np.percentile(boot[k], 97.5):.3f}] | {ap[k]:.3f} | '
                         + ('-' if k == top else f'{auc[k] - auc[top]:+.3f} [{lo:+.3f}, {hi:+.3f}]') + ' |')
        lines.append('')
    pd.DataFrame([dict(key=k, auroc=auc[k], auprc=ap[k]) for k in keys]).to_csv(OUT / 'clintox_cv_scores.csv', index=False)
    (OUT / 'FINAL_CLINTOX_CV.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    run_fold(int(sys.argv[2])) if sys.argv[1] == 'run' else report()
