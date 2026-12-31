"""One-shot descriptive frozen-test scoring of GP2 on Tox21 (owner request 2026-12-30). Nothing is selected with it.

GP2 per task: the v10 GraphMemory kernel (G + P), mean-centred ridge with 2I, fitted separately on the observed
train labels of each of the 12 tasks (v10 has no multi-task GP2 for Tox21; this is the independent-task version).
Networks: ft_joint_TRcnn, ft_joint_half_TRcnn, ft_joint_comp_TRcnn from runs/final (3-seed mean, trained on all train rows).
Combination fixed here: mean of per-task rank-normalised scores (scales differ: pos_weight-shifted probabilities vs ridge scores).
Rows: GP2, each network, network + GP2, and RF / ChemBERTa-v1 / MolFormer-full as in the earlier frozen-test table. 1000 paired bootstraps.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
from v10_memory import encode, kernel, fit_coeff  # noqa: E402
import final_test as F  # noqa: E402


def main():
    P.verify_environment()
    pool, n_train, n_test = F.combined_pool('tox21')
    nodes, edges, n = (pool.x[k].cpu().numpy() for k in ('nodes', 'edges', 'n'))
    graphs = lambda ix: ((nodes[i], edges[i], n[i]) for i in ix)
    ytr = pd.read_csv(F.SPLITS / 'tox21_train.csv')[F.TASKS].values.astype(float)
    dte = pd.read_csv(F.SPLITS / 'tox21_test.csv')
    yt = dte[F.TASKS].values.astype(float)
    vocab, ref = encode(graphs(range(n_train)))
    _, qry = encode(graphs(range(n_train, n_train + n_test)), vocab)
    Kfull, Kq = kernel(ref, ref), kernel(qry, ref)
    gp2 = np.zeros((n_test, 12))
    for j in range(12):
        obs = np.flatnonzero(np.isfinite(ytr[:, j]))
        mu, alpha = fit_coeff(Kfull[np.ix_(obs, obs)], ytr[obs, j])
        gp2[:, j] = mu + Kq[:, obs] @ alpha
    nets = {a: np.mean([np.load(F.OUT / f'pred_tox21_{a}_s{s}.npz')['p'] for s in F.SEEDS], axis=0)
            for a, *_ in F.PLAN['tox21']}
    rk = lambda a: np.column_stack([rankdata(c) / len(c) for c in a.T])
    R = {'GP2 (independent tasks)': gp2, **nets}
    for a in nets:
        R[f'{a} + GP2'] = (rk(nets[a]) + rk(gp2)) / 2
    np.savez_compressed(F.OUT / 'gp2_tox21_test_scores.npz', **{k.replace(' ', '_'): v for k, v in R.items()})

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
    allp = {'RF': rf, 'ChemBERTa-v1': np.load(F.INV / 'preds.npz')['herg-tox21-chemberta-v1|tox21|test'],
            'MolFormer-full': np.load(F.CE / 'out/preds_molformer.npz')['molformer-full|det|tox21|test'], **R}

    def macro(y, p):
        v = [roc_auc_score(y[m, j], p[m, j]) for j in range(12) for m in [~np.isnan(y[:, j])]
             if m.sum() and len(set(y[m, j])) == 2]
        return float(np.mean(v))
    idx = np.random.default_rng(20261230).integers(0, n_test, (1000, n_test))
    boot = {k: np.array([macro(yt[i], p[i]) for i in idx]) for k, p in allp.items()}
    ci = lambda a: f'[{np.nanpercentile(a, 2.5):+.3f}, {np.nanpercentile(a, 97.5):+.3f}]'
    lines = ['# GP2 on the frozen Tox21 test (descriptive, one shot)', '',
             'Macro AUROC over 12 tasks, 783 test molecules, 95% paired bootstrap.', '',
             '| model | macro AUROC [95% CI] | vs RF | vs same network without GP2 |', '|---|---|---|---|']
    for k, p in allp.items():
        v = macro(yt, p)
        rf_d = '-' if k == 'RF' else f'{v - macro(yt, rf):+.3f} {ci(boot[k] - boot["RF"])}'
        base = k.replace(' + GP2', '')
        nb = '-' if base == k or base not in allp else f'{v - macro(yt, allp[base]):+.3f} {ci(boot[k] - boot[base])}'
        lines.append(f'| {k} | {v:.3f} {ci(boot[k])} | {rf_d} | {nb} |')
    (F.OUT / 'FINAL_TEST_GP2_TOX21.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
