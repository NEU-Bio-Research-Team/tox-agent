"""One-shot descriptive evaluation of the v8 configurations on the frozen hERG and Tox21 test splits.

Written 2026-12-30 after the p2/p3 results and before any test prediction exists. Nothing is selected with it.
Owner approval: 2026-12-30 ("Ok", to train the final models on all train rows and score the frozen test once).

Models (fixed here): every network is trained on ALL train rows with the v8 recipes, seeds 0 1 2, tmax 32, and
its three seed predictions are averaged.
  hERG   dist_C_hard    P1d from the v7 joint checkpoint, plain loss, 16 epochs (control)
         dist_C_ens     the same plus the cross-fitted RF + atom-net soft labels, lambda 0.5 (L1, supported on p3)
         ft_joint_half  P1d from the joint_half checkpoint
  Tox21  ft_joint       TRcnn from the v7 joint checkpoint, balanced loss, 8 epochs (control)
         ft_joint_half  TRcnn from joint_half (L2, not supported on p3)
         ft_joint_comp  TRcnn from joint_comp (L3, passes p3, fails the seed-1 check)
Combinations (fixed here): RF + each network above, mean of probabilities. RF is the checkpoint-evaluation RF
(ECFP4 counts + MACCS + descriptors) so the table matches checkpoint-eval-2026-12-28. Reference rows come from
that evaluation's saved predictions (ChemBERTa-v1, MolFormer-full) and are not retrained.
Test molecules are bootstrapped (hERG 2000, Tox21 1000 draws), paired with the RF and with ChemBERTa-v1.
Never touches the external hERG set, ClinTox, or the explainer molecules.

  python final_test.py train     # fits everything, writes runs/final/pred_*.npz, prints no test metric
  python final_test.py report    # reads them once and writes runs/final/FINAL_TEST.md
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s8paths as P
from s8paths import HERE

import s8pre
import s8rf
import s8run
from batches import DEVICE, Pool, vocabulary
from corpus import SPLITS
from features import chunk, smiles
from s8calib import crossfit
from s8models import MODELS, STUDENTS
from s8parts import INNER_FOLDS, assignment, groups_of, label_complete, labels, meta, parents_of
from s8recipe import fit_net, save_prediction, soft_table, to_rows

import torch

OUT = HERE / 'runs/final'
PRE = HERE / 'runs/pre'
SEEDS = (0, 1, 2)
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
CE = HERE.parent / 'checkpoint-eval-2026-12-28'
INV = HERE.parent / 'explainer-run/investigation-2026-12-28'
PLAN = {  # dataset -> [(arm, model, init, target)]
    'herg': [('dist_C_hard', 'P1d', 'joint', 'hard'), ('dist_C_ens', 'P1d', 'joint', 'ens'),
             ('ft_joint_half_P1d', 'P1d', 'joint_half', 'hard')],
    'tox21': [('ft_joint_TRcnn', 'TRcnn', 'joint', 'hard'), ('ft_joint_half_TRcnn', 'TRcnn', 'joint_half', 'hard'),
              ('ft_joint_comp_TRcnn', 'TRcnn', 'joint_comp', 'hard')],
}


def combined_pool(ds):
    """Train pool and test pool in one Pool (padded to common shapes); test rows follow the train rows."""
    train = Pool(ds + '_train')
    vocab = vocabulary()
    strings = smiles(SPLITS / f'{ds}_test.csv')
    parts = [chunk((strings[i:i + 512], vocab)) for i in range(0, len(strings), 512)]
    test = {}
    for key in parts[0]:
        blocks = [p[key] for p in parts]
        size = np.max([b.shape[1:] for b in blocks], axis=0).astype(int)
        arr = np.full((len(strings), *size), -1 if key == 'edges' else 0, blocks[0].dtype)
        start = 0
        for b in blocks:
            arr[(slice(start, start + len(b)), *[slice(0, d) for d in b.shape[1:]])] = b
            start += len(b)
        test[key] = arr
    pool = object.__new__(Pool)
    pool.x = {}
    for key, tr in train.x.items():
        te = torch.as_tensor(test[key], device=DEVICE)
        size = [max(a, b) for a, b in zip(tr.shape[1:], te.shape[1:])]
        fill = -1 if key == 'edges' else 0

        def pad(t):
            out = torch.full((len(t), *size), fill, dtype=t.dtype, device=DEVICE)
            out[(slice(None), *[slice(0, d) for d in t.shape[1:]])] = t
            return out
        pool.x[key] = torch.cat([pad(tr), pad(te)])
    pool.n = train.n + len(strings)
    labels_test = pd.read_csv(SPLITS / f'{ds}_test.csv').iloc[:, 1:]
    assert list(labels_test.columns) == train.tasks
    pool.tasks = train.tasks
    y_test = torch.as_tensor(labels_test.values, dtype=torch.float32, device=DEVICE)
    pool.y = torch.cat([train.y, y_test])
    pool.axes = torch.arange(pool.x['nodes'].size(1), device=DEVICE)
    return pool, train.n, len(strings)


def whole_inner(ds):
    """Four label-complete whole-scaffold inner folds over ALL train rows (same method as s8parts.inner_folds)."""
    table, y = meta(ds), labels(ds)
    group, parent = groups_of(table), parents_of(table)
    for seed in range(20270301 + 99000, 20270301 + 99000 + 256):
        inner = assignment(group, INNER_FOLDS, seed)
        if set(inner) == set(range(INNER_FOLDS)) and all(
                label_complete(y, inner == i) and label_complete(y, inner != i) for i in range(INNER_FOLDS)):
            return inner
    raise ValueError('no label-complete inner assignment')


def soft_labels(ds, pool, n_train, src, seed):
    """Cross-fitted ensemble soft labels for every train row (hERG): RF + atom-only net, Platt cross-fitted."""
    path = OUT / f'soft_{ds}_s{seed}.npz'
    if path.exists():
        return np.load(path)['ens']
    y = labels(ds)
    inner = whole_inner(ds)
    rows = np.arange(n_train)
    rf_path = OUT / f'rf_oof_{ds}.npz'
    if rf_path.exists():
        rf_oof = np.load(rf_path)['p']
    else:
        rf_oof = np.full(y.shape, np.nan)
        for k in range(INNER_FOLDS):
            rf_oof[inner == k] = s8rf.forest(ds, rows[inner != k], rows[inner == k])
        np.savez_compressed(rf_path, p=rf_oof)
    case, build = MODELS[ds][STUDENTS[ds]['A']]
    a_oof = np.full(y.shape, np.nan)
    for k in range(INNER_FOLDS):
        p, _ = fit_net(pool, to_rows(rows[inner != k]), to_rows(rows[inner == k]), src=src, case=case, build=build,
                       seed=seed, kind=s8run.kind_for(ds), epochs=P.EPOCHS[ds])
        a_oof[inner == k] = p
        print(ds, 'final teacher A inner', k, 'seed', seed, flush=True)
    t_rf, t_a = crossfit(rf_oof, y, inner, INNER_FOLDS), crossfit(a_oof, y, inner, INNER_FOLDS)
    ens = (t_rf + t_a) / 2
    np.savez_compressed(path, ens=ens, rf=t_rf, a=t_a)
    return ens


def train(only=None):
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    OUT.mkdir(parents=True, exist_ok=True)
    for ds, plan in PLAN.items():
        if only and ds != only:
            continue
        pool, n_train, n_test = combined_pool(ds)
        tr, te = to_rows(np.arange(n_train)), to_rows(n_train + np.arange(n_test))
        for arm, model, init, target in plan:
            src = s8pre.load_source(init, PRE)[0]
            case, build = MODELS[ds][model]
            for seed in SEEDS:
                path = OUT / f'pred_{ds}_{arm}_s{seed}.npz'
                if path.exists():
                    continue
                tick = time.monotonic()
                table = None
                if target == 'ens':
                    table = soft_table(pool, np.arange(n_train), soft_labels(ds, pool, n_train, s8run.joint_source()[0], seed))
                p, losses = fit_net(pool, tr, te, src=src, case=case, build=build, seed=seed, kind=s8run.kind_for(ds),
                                    epochs=P.EPOCHS[ds], tmax=32, soft=table, lam=0.5)
                save_prediction(path, np.arange(n_test), p, loss=losses)
                print(ds, arm, 'seed', seed, 'final loss', f'{losses[-1]:.4f}', f'{time.monotonic() - tick:.0f}s', flush=True)


def report():
    from scipy.stats import rankdata  # noqa: F401
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    F = np.load(CE / 'out/feats.npz', allow_pickle=True)
    Pv = np.load(INV / 'preds.npz')
    Mf = np.load(CE / 'out/preds_molformer.npz')
    lab = lambda ep, sp: pd.read_csv(SPLITS / f'{ep}_{sp}.csv')

    def X(ep, sp, med):
        d = np.clip(F[f'{ep}_{sp}_desc'], -1e6, 1e6)
        d = np.where(np.isnan(d), med, d)
        return np.hstack([F[f'{ep}_{sp}_cnt'], F[f'{ep}_{sp}_maccs'], d]).astype(np.float32)

    med = np.nanmedian(np.clip(F['herg_train_desc'], -1e6, 1e6), axis=0)
    ytr, yte = lab('herg', 'train')['y'].values, lab('herg', 'test')['y'].values
    rf = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0).fit(X('herg', 'train', med), ytr)
    R = {'herg': {'RF': rf.predict_proba(X('herg', 'test', med))[:, 1]}, 'tox': {}}
    med_t = np.nanmedian(np.clip(F['tox21_train_desc'], -1e6, 1e6), axis=0)
    Xt, Xs = X('tox21', 'train', med_t), X('tox21', 'test', med_t)
    dtr, dte = lab('tox21', 'train'), lab('tox21', 'test')
    out = np.zeros((len(dte), 12))
    for j, t in enumerate(TASKS):
        m = dtr[t].notna().values
        clf = RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight='balanced_subsample')
        out[:, j] = clf.fit(Xt[m], dtr[t].values[m]).predict_proba(Xs)[:, 1]
    R['tox']['RF'] = out
    yt = dte[TASKS].values.astype(float)
    R['herg']['ChemBERTa-v1'] = Pv['herg-tox21-chemberta-v1|herg|test']
    R['tox']['ChemBERTa-v1'] = Pv['herg-tox21-chemberta-v1|tox21|test']
    R['herg']['MolFormer-full'] = Mf['molformer-full|det|herg|test']
    R['tox']['MolFormer-full'] = Mf['molformer-full|det|tox21|test']
    for ds, key in (('herg', 'herg'), ('tox21', 'tox')):
        for arm, *_ in PLAN[ds]:
            avg = np.mean([np.load(OUT / f'pred_{ds}_{arm}_s{s}.npz')['p'] for s in SEEDS], axis=0)
            R[key][arm] = avg.reshape(-1) if ds == 'herg' else avg
        for arm, *_ in PLAN[ds]:
            R[key]['RF + ' + arm] = (R[key]['RF'] + R[key][arm]) / 2

    rng = np.random.default_rng(20261230)
    IH, IT = rng.integers(0, len(yte), (2000, len(yte))), rng.integers(0, len(yt), (1000, len(yt)))
    auc = lambda y, p: roc_auc_score(y, p) if len(set(y)) == 2 else np.nan

    def macro(y, p):
        v = [roc_auc_score(y[m, j], p[m, j]) for j in range(12) for m in [~np.isnan(y[:, j])]
             if m.sum() and len(set(y[m, j])) == 2]
        return float(np.mean(v))

    bh = {k: np.array([auc(yte[i], p[i]) for i in IH]) for k, p in R['herg'].items()}
    bt = {k: np.array([macro(yt[i], p[i]) for i in IT]) for k, p in R['tox'].items()}
    ci = lambda a: f'[{np.nanpercentile(a, 2.5):+.3f}, {np.nanpercentile(a, 97.5):+.3f}]'
    lines = ['# v8 on the frozen test splits (descriptive, one shot)', '',
             'AUROC. hERG test 2,690 molecules; Tox21 macro over 12 tasks, 783 molecules. 95% bootstrap over test molecules. '
             'Difference columns are paired. Nothing was selected with these numbers.', '']
    for title, data, boot, metric in (('hERG', R['herg'], bh, lambda p: auc(yte, p)),
                                       ('Tox21', R['tox'], bt, lambda p: macro(yt, p))):
        lines += [f'## {title}', '', '| model | AUROC [95% CI] | vs RF | vs ChemBERTa-v1 |', '|---|---|---|---|']
        for k, p in data.items():
            v = metric(p)
            rf_d = '-' if k == 'RF' else f'{v - metric(data["RF"]):+.3f} {ci(boot[k] - boot["RF"])}'
            cb_d = '-' if k == 'ChemBERTa-v1' else f'{v - metric(data["ChemBERTa-v1"]):+.3f} {ci(boot[k] - boot["ChemBERTa-v1"])}'
            lines.append(f'| {k} | {v:.3f} {ci(boot[k])} | {rf_d} | {cb_d} |')
        lines.append('')
    (OUT / 'FINAL_TEST.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    train(*sys.argv[2:]) if sys.argv[1] == 'train' else report()
