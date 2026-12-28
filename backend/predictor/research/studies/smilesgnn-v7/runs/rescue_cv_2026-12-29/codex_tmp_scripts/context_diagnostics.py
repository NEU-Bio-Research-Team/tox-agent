"""Check where matched SMILESGNN models gain or lose on train scaffold CV."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from audit import OUT, SPLITS, FOLDS, frame, folds, sample_weights, bootstrap_auc
from context_audit import new_model, reference_models
from screen import task_auc


def results(y, pred):
    auc = task_auc(y, pred)
    ap = []
    for label, score in zip(y.T, pred.T):
        keep = np.isfinite(label)
        ap.append(average_precision_score(label[keep], score[keep]))
    return auc, np.asarray(ap)


def main():
    task_rows, sim_rows, mix_rows, intervals = [], [], [], []
    for ds, n_folds in FOLDS.items():
        meta = frame(ds, 'train')
        split = folds(ds, meta)
        group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
        sim = np.load(OUT / f'{ds}_nearest.npy')
        labels = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:]
        y = labels.to_numpy()
        assert len(sim) == len(labels)
        draws, observed = defaultdict(list), defaultdict(list)
        for fold in range(n_folds):
            rows = np.flatnonzero(split == fold)
            train = np.flatnonzero(split != fold)
            yy = y[rows]
            ref = reference_models(ds, fold, rows, train)
            recipe = 'longer' if ds == 'herg' else 'balanced'
            p = {case: new_model(ds, recipe, case, fold, rows, yy)[-1] for case in ('P1b', 'P1d')}
            p['RF'] = ref['RF']
            p['P1b+P1d'] = .5 * (p['P1b'] + p['P1d'])
            if ds == 'tox21':
                p['P1b+CNN residual'] = new_model(ds, recipe, 'P1b_context', fold, rows, yy)[0]
            for name, pred in p.items():
                auc, ap = results(yy, pred)
                mix_rows.append((ds, fold, name, auc.mean(), ap.mean()))
                for t, task in enumerate(labels.columns):
                    task_rows.append((ds, fold, name, task, int((yy[:, t] == 1).sum()), auc[t], ap[t]))
            for tag, keep in (('<0.4', sim[rows] < .4), ('>=0.4', sim[rows] >= .4)):
                for name, pred in p.items():
                    auc = task_auc(yy[keep], pred[keep])
                    sim_rows.append((ds, fold, tag, name, keep.sum(), np.isfinite(auc).sum(),
                                     np.nanmean(auc)))
                if ds == 'herg':
                    weights = sample_weights(group[rows][keep], repeats=4000, seed=2718+fold)
                    left = bootstrap_auc(yy[keep], p['P1d'][keep], weights)
                    right = bootstrap_auc(yy[keep], p['P1b'][keep], weights)
                    draws[tag].append(left - right)
                    observed[tag].append(task_auc(yy[keep], p['P1d'][keep]).mean() -
                                         task_auc(yy[keep], p['P1b'][keep]).mean())
        for tag, values in draws.items():
            delta = np.asarray(observed[tag])
            boot = np.stack(values).mean(0)
            lo, hi = np.nanquantile(boot, [.025, .975])
            intervals.append((ds, tag, delta.mean(), lo, hi, (delta > 0).sum(), len(delta)))
    tasks = pd.DataFrame(task_rows, columns=['dataset', 'fold', 'model', 'task', 'positives', 'auroc', 'ap'])
    subset = pd.DataFrame(sim_rows, columns=['dataset', 'fold', 'similarity', 'model', 'n', 'tasks', 'auroc'])
    mix = pd.DataFrame(mix_rows, columns=['dataset', 'fold', 'model', 'auroc', 'ap'])
    bounds = pd.DataFrame(intervals, columns=['dataset', 'similarity', 'P1d_minus_P1b', 'lo', 'hi', 'wins', 'folds'])
    for name, data in [('task', tasks), ('similarity', subset), ('fold', mix), ('similarity_paired', bounds)]:
        data.to_csv(OUT / f'diagnose_context_{name}.csv', index=False, float_format='%.8f')
    print('Macro AUROC and AP')
    print(mix.groupby(['dataset', 'model'])[['auroc', 'ap']].mean().round(5).to_string())
    tox = tasks[tasks.dataset == 'tox21']
    a = tox.pivot(index=['task', 'fold'], columns='model', values='auroc')
    b = pd.DataFrame({'P1d minus P1b': a['P1d']-a['P1b'],
                      'residual minus P1b': a['P1b+CNN residual']-a['P1b']})
    stats = b.groupby('task').mean().join(b.gt(0).groupby('task').sum(), rsuffix=' wins')
    print('Tox21 per-task differences and fold wins')
    print(stats.round(5).to_string())
    print('Scaffold-paired intervals by hERG nearest-training similarity')
    print(bounds.round(5).to_string(index=False))
    print(subset.groupby(['dataset', 'similarity', 'model'])['auroc'].mean().round(5).to_string())


if __name__ == '__main__':
    main()
