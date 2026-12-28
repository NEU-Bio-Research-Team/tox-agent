"""Compare the full SMILESGNN on the same train scaffold folds as its atom control."""
from collections import defaultdict
import sys

import numpy as np
import pandas as pd
import torch

from audit import CV, OUT, SPLITS, FOLDS, frame, folds, macro_ap, sample_weights, bootstrap_auc, task_auc
from pretrain import RUNS


def reference_models(ds, fold, rows, train_rows):
    models = {}
    for case in ('RF', 'Aug'):
        with np.load(CV / f'{ds}_{case}_fold{fold}.npz') as data:
            np.testing.assert_array_equal(data['row'], rows)
            models['RF' if case == 'RF' else 'v6 Aug'] = data['p'].mean(0)
    for case in ('P1b', 'P1d'):
        preds = []
        for seed in range(3):
            path = RUNS / 'full/downstream' / f'joint_p0_{case}_{ds}_f{fold}_s{seed}.pt'
            state = torch.load(path, map_location='cpu', weights_only=True)
            np.testing.assert_array_equal(state['rows'], rows)
            np.testing.assert_array_equal(state['train_rows'], train_rows)
            cfg = state['cfg']
            assert (cfg['dataset'], cfg['case'], cfg['split'], cfg['seed']) == (ds, case, f'f{fold}', seed)
            preds.append(state['p'].numpy())
        models[case] = np.mean(preds, axis=0)
    return models


def new_model(ds, recipe, case, fold, rows, labels):
    by_seed = []
    for seed in range(3):
        path = OUT / f'{ds}_{recipe}_{case}_f{fold}_s{seed}.npz'
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['row'], rows)
            p = saved['p']
            assert p.shape == (2 if recipe == 'longer' else 1, *labels.shape)
            assert np.isfinite(p).all()
            by_seed.append(p)
    return np.mean(by_seed, axis=0)


def main(datasets):
    scores, intervals = [], []
    for ds in datasets:
        n_folds = FOLDS[ds]
        table = frame(ds, 'train')
        split = folds(ds, table)
        scaffold = table.scaffold_generic.fillna('__acyclic__').to_numpy()
        y = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:].to_numpy()
        observed, resampled = defaultdict(list), defaultdict(list)
        for fold in range(n_folds):
            rows = np.flatnonzero(split == fold)
            train_rows = np.flatnonzero(split != fold)
            labels = y[rows]
            models = reference_models(ds, fold, rows, train_rows)
            for case in ('P1b', 'P1d'):
                recipe = 'longer' if ds == 'herg' else 'balanced'
                p = new_model(ds, recipe, case, fold, rows, labels)
                models[f'{case} tuned'] = p[-1]
                if ds == 'herg':
                    models[f'{case} replay 8'] = p[0]
            if ds == 'tox21':
                models['P1b + CNN residual'] = new_model(ds, 'balanced', 'P1b_context', fold, rows, labels)[0]
            w = sample_weights(scaffold[rows], repeats=4000, seed=2718+fold)
            for name, pred in models.items():
                auc = task_auc(labels, pred).mean()
                ap = macro_ap(labels, pred)
                scores.append((ds, fold, name, len(rows), auc, ap))
                observed[name].append(auc)
                resampled[name].append(bootstrap_auc(labels, pred, w))
            print(ds, 'fold', fold, 'checked', flush=True)
        pairs = [('P1d tuned', 'P1b tuned'), ('P1d tuned', 'RF'), ('P1d tuned', 'v6 Aug')]
        if ds == 'herg':
            pairs.extend([('P1d tuned', 'P1d replay 8'), ('P1d replay 8', 'P1d')])
        else:
            pairs.extend([('P1d tuned', 'P1d'), ('P1b + CNN residual', 'P1b tuned'),
                          ('P1b + CNN residual', 'P1d tuned'), ('P1b + CNN residual', 'RF')])
        for a, b in pairs:
            assert len(observed[a]) == len(observed[b]) == n_folds
            delta = np.asarray(observed[a]) - observed[b]
            boot = (np.stack(resampled[a]) - resampled[b]).mean(0)
            valid = np.isfinite(boot)
            lo, hi = np.quantile(boot[valid], [.025, .975])
            intervals.append((ds, a, b, delta.mean(), lo, hi, (delta > 0).sum(), n_folds, valid.sum()))
    scores = pd.DataFrame(scores, columns=['dataset', 'fold', 'model', 'n', 'auroc', 'macro_ap'])
    intervals = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds', 'draws'])
    means = scores.groupby(['dataset', 'model'], as_index=False).agg(
        folds=('fold', 'size'), auroc=('auroc', 'mean'), macro_ap=('macro_ap', 'mean'))
    prefix = f'context_{datasets[0]}'
    for name, data in [(f'{prefix}_cv_mean', means), (f'{prefix}_fold_scores', scores),
                       (f'{prefix}_paired_scaffold', intervals)]:
        data.to_csv(OUT / f'{name}.csv', index=False, float_format='%.8f')
    print(means.to_string(index=False, float_format='%.5f'))
    print(intervals.to_string(index=False, float_format='%.5f'))


if __name__ == '__main__':
    main(sys.argv[1:])
