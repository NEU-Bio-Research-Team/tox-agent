"""One-shot descriptive frozen-test scoring of KD8 + GP2 and C8 + GP2 (hERG only), requested by the owner 2026-12-30.

Fixed before any prediction exists: GP2 = smilesgnn-v10-study/v10_memory.GraphMemory fitted on ALL hERG train rows;
C8 = dist_C_hard and KD8 = dist_C_ens, each the 3-seed mean probability from runs/final (already trained on all train rows
by final_test.py); score = (network probability + GP2 score) / 2 as in GraphMemory.combine. Reference rows are the earlier
frozen-test predictions (RF, ChemBERTa-v1, MolFormer-full). 2000 paired test-molecule bootstraps. Nothing is selected with this.

"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
from v10_memory import GraphMemory  # noqa: E402
import final_test as F  # noqa: E402


def main():
    P.verify_environment()
    pool, n_train, n_test = F.combined_pool('herg')
    nodes, edges, n = (pool.x[k].cpu().numpy() for k in ('nodes', 'edges', 'n'))
    ytr = pd.read_csv(F.SPLITS / 'herg_train.csv')['y'].values.astype(float)
    yte = pd.read_csv(F.SPLITS / 'herg_test.csv')['y'].values.astype(float)
    assert len(ytr) == n_train and len(yte) == n_test
    graphs = lambda ix: ((nodes[i], edges[i], n[i]) for i in ix)
    memory = GraphMemory.fit(graphs(range(n_train)), ytr)
    gp2 = memory.predict(graphs(range(n_train, n_train + n_test)))
    out = {}
    for name, arm in (('C8', 'dist_C_hard'), ('KD8', 'dist_C_ens')):
        out[name] = np.mean([np.load(F.OUT / f'pred_herg_{arm}_s{s}.npz')['p'] for s in F.SEEDS], axis=0).reshape(-1)
    R = {'GP2 (memory alone)': gp2, 'C8': out['C8'], 'KD8': out['KD8'],
         'C8 + GP2': (out['C8'] + gp2) / 2, 'KD8 + GP2': (out['KD8'] + gp2) / 2}
    np.savez_compressed(F.OUT / 'gp2_test_scores.npz', **{k.replace(' ', '_'): v for k, v in R.items()})

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score, average_precision_score
    Fe = np.load(F.CE / 'out/feats.npz', allow_pickle=True)
    X = lambda sp, med: np.hstack([Fe[f'herg_{sp}_cnt'], Fe[f'herg_{sp}_maccs'],
                                   np.where(np.isnan(d := np.clip(Fe[f'herg_{sp}_desc'], -1e6, 1e6)), med, d)]).astype(np.float32)
    med = np.nanmedian(np.clip(Fe['herg_train_desc'], -1e6, 1e6), axis=0)
    rf = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0).fit(X('train', med), ytr.astype(int))
    ref = {'RF': rf.predict_proba(X('test', med))[:, 1],
           'ChemBERTa-v1': np.load(F.INV / 'preds.npz')['herg-tox21-chemberta-v1|herg|test'],
           'MolFormer-full': np.load(F.CE / 'out/preds_molformer.npz')['molformer-full|det|herg|test']}
    allp = {**ref, **R, 'RF + C8': (ref['RF'] + out['C8']) / 2, 'RF + KD8': (ref['RF'] + out['KD8']) / 2}
    rng = np.random.default_rng(20261230)
    idx = rng.integers(0, n_test, (2000, n_test))
    boot = {k: np.array([roc_auc_score(yte[i], p[i]) for i in idx]) for k, p in allp.items()}
    ci = lambda a: f'[{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]'
    lines = ['# KD8 + GP2 and C8 + GP2 on the frozen hERG test (descriptive, one shot)', '',
             'AUROC, 2,690 test molecules, 95% paired bootstrap. Scores of memory rows are ordering scores, not probabilities.', '',
             '| model | AUROC [95% CI] | AP | vs RF | vs C8 | vs KD8 |', '|---|---|---|---|---|---|']
    for k, p in allp.items():
        v = roc_auc_score(yte, p)
        d = lambda b: '-' if k == b or b not in allp else f'{v - roc_auc_score(yte, allp[b]):+.3f} {ci(boot[k] - boot[b])}'
        lines.append(f'| {k} | {v:.3f} {ci(boot[k])} | {average_precision_score(yte, p):.3f} | {d("RF")} | {d("C8")} | {d("KD8")} |')
    (F.OUT / 'FINAL_TEST_GP2.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
