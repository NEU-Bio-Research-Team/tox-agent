"""Frozen Tox21 test, one shot (owner request 2026-12-30): GP2 multi-task (ICM) vs the same GP2 with independent tasks (ST).
Same kernel (G + P), weights, mask and solver (v10 mechanism.solve_observed), fitted on all train rows; Omega from train labels.
Rows: GP2-ST, GP2-ICM, ft_joint_comp_TRcnn (3-seed mean), and rank-mean mixes comp + GP2-ST / comp + GP2-ICM; RF, ChemBERTa-v1
for reference. 1000 paired bootstraps. Fixed before any prediction exists; nothing is selected with it.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
from mechanism import solve_observed, task_cov  # noqa: E402
from v10_memory import encode, kernel  # noqa: E402
import final_test as F  # noqa: E402


def main():
    P.verify_environment()
    pool, n_train, n_test = F.combined_pool('tox21')
    nodes, edges, n = (pool.x[k].cpu().numpy() for k in ('nodes', 'edges', 'n'))
    graphs = lambda ix: ((nodes[i], edges[i], n[i]) for i in ix)
    ytr = pd.read_csv(F.SPLITS / 'tox21_train.csv')[F.TASKS].values.astype(float)
    yt = pd.read_csv(F.SPLITS / 'tox21_test.csv')[F.TASKS].values.astype(float)
    vocab, ref = encode(graphs(range(n_train)))
    _, qry = encode(graphs(range(n_train, n_train + n_test)), vocab)
    st, icm, info = solve_observed(kernel(ref, ref), kernel(qry, ref), ytr, task_cov(ytr))
    print('cg', info['iters'], info['relative_error'], flush=True)
    comp = np.mean([np.load(F.OUT / f'pred_tox21_ft_joint_comp_TRcnn_s{s}.npz')['p'] for s in F.SEEDS], axis=0)
    rk = lambda a: np.column_stack([rankdata(c) / len(c) for c in a.T])

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    Fe = np.load(F.CE / 'out/feats.npz', allow_pickle=True)

    def X(sp, med):
        d = np.clip(Fe[f'tox21_{sp}_desc'], -1e6, 1e6)
        return np.hstack([Fe[f'tox21_{sp}_cnt'], Fe[f'tox21_{sp}_maccs'], np.where(np.isnan(d), med, d)]).astype(np.float32)
    med = np.nanmedian(np.clip(Fe['tox21_train_desc'], -1e6, 1e6), axis=0)
    Xt, Xs = X('train', med), X('test', med)
    dtr = pd.read_csv(F.SPLITS / 'tox21_train.csv')
    rf = np.zeros((n_test, 12))
    for j, t in enumerate(F.TASKS):
        m = dtr[t].notna().values
        rf[:, j] = RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight='balanced_subsample'
                                          ).fit(Xt[m], dtr[t].values[m]).predict_proba(Xs)[:, 1]
    R = {'RF': rf, 'ChemBERTa-v1': np.load(F.INV / 'preds.npz')['herg-tox21-chemberta-v1|tox21|test'],
         'GP2-ST (weighted, independent)': st, 'GP2-ICM (multi-task)': icm, 'ft_joint_comp_TRcnn': comp,
         'comp + GP2-ST': (rk(comp) + rk(st)) / 2, 'comp + GP2-ICM': (rk(comp) + rk(icm)) / 2}
    np.savez_compressed(F.OUT / 'gp2_icm_test_scores.npz', **{k.replace(' ', '_'): v for k, v in R.items()})

    def macro(y, p):
        v = [roc_auc_score(y[m, j], p[m, j]) for j in range(12) for m in [~np.isnan(y[:, j])]
             if m.sum() and len(set(y[m, j])) == 2]
        return float(np.mean(v))
    idx = np.random.default_rng(20261230).integers(0, n_test, (1000, n_test))
    boot = {k: np.array([macro(yt[i], p[i]) for i in idx]) for k, p in R.items()}
    ci = lambda a: f'[{np.nanpercentile(a, 2.5):+.3f}, {np.nanpercentile(a, 97.5):+.3f}]'
    lines = ['# Tox21 GP2: multi-task (ICM) vs independent tasks, frozen test, one shot', '',
             'Macro AUROC, 783 molecules, 95% paired bootstrap.', '',
             '| model | AUROC [CI] | vs RF | vs ft_joint_comp_TRcnn |', '|---|---|---|---|']
    for k, p in R.items():
        v = macro(yt, p)
        a = '-' if k == 'RF' else f'{v - macro(yt, rf):+.3f} {ci(boot[k] - boot["RF"])}'
        b = '-' if k == 'ft_joint_comp_TRcnn' else f'{v - macro(yt, comp):+.3f} {ci(boot[k] - boot["ft_joint_comp_TRcnn"])}'
        lines.append(f'| {k} | {v:.3f} {ci(boot[k])} | {a} | {b} |')
    d = boot['GP2-ICM (multi-task)'] - boot['GP2-ST (weighted, independent)']
    lines += ['', f'GP2-ICM - GP2-ST: {macro(yt, icm) - macro(yt, st):+.3f} {ci(d)}']
    (F.OUT / 'FINAL_TEST_GP2_ICM.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
