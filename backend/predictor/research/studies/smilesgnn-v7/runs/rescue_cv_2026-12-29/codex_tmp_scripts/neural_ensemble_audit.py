"""Compare pure SMILESGNN ensembles, including equal-size seed swaps."""
from collections import defaultdict

import numpy as np
import pandas as pd

from audit import OUT, SPLITS, FOLDS, frame, folds, sample_weights, bootstrap_auc, macro_ap
from context_audit import reference_models
from screen import task_auc


def read_seeds(ds, recipe, case, fold, rows):
    members = []
    for seed in range(3):
        file = OUT / f'{ds}_{recipe}_{case}_f{fold}_s{seed}.npz'
        with np.load(file) as saved:
            np.testing.assert_array_equal(saved['row'], rows)
            p = saved['p'][-1]
            assert np.isfinite(p).all()
            members.append(p)
    return np.stack(members)


def main():
    scores, intervals = [], []
    for ds, n_folds in FOLDS.items():
        meta = frame(ds, 'train')
        split = folds(ds, meta)
        groups = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
        y = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:].to_numpy()
        sim = np.load(OUT / f'{ds}_nearest.npy')
        boot, point = defaultdict(list), defaultdict(list)
        for fold in range(n_folds):
            rows = np.flatnonzero(split == fold)
            train = np.flatnonzero(split != fold)
            recipe = 'longer' if ds == 'herg' else 'balanced'
            bb = read_seeds(ds, recipe, 'P1b', fold, rows)
            dd = read_seeds(ds, recipe, 'P1d', fold, rows)
            labels = y[rows]
            b, d = bb.mean(0), dd.mean(0)
            rf = reference_models(ds, fold, rows, train)['RF']
            swap = (dd-bb)/3
            preds = {'RF': rf[None], 'P1b (3)': b[None], 'P1d (3)': d[None],
                     'P1b + P1d (6)': (.5*(b+d))[None],
                     '2 P1b + 1 P1d (3)': b[None] + swap,
                     '1 P1b + 2 P1d (3)': d[None] - swap}
            w = sample_weights(groups[rows], repeats=4000, seed=2718+fold)
            for name, averaging in preds.items():
                scores_each = np.asarray([task_auc(labels, p).mean() for p in averaging])
                auroc = scores_each.mean()
                macro = np.mean([macro_ap(labels, p) for p in averaging])
                point[name].append(auroc)
                boot[name].append(np.mean([bootstrap_auc(labels, p, w) for p in averaging], axis=0))
                scores.append((ds, fold, 'all', name, auroc, macro,
                               scores_each.min(), scores_each.max()))
            if ds == 'herg':
                far = sim[rows] < .4
                w_far = sample_weights(groups[rows][far], repeats=4000, seed=2718+fold)
                for name in ('RF', 'P1b (3)', 'P1d (3)', 'P1b + P1d (6)'):
                    pred = preds[name][0, far]
                    auc = task_auc(labels[far], pred).mean()
                    key = name + ' far'
                    point[key].append(auc)
                    boot[key].append(bootstrap_auc(labels[far], pred, w_far))
                    scores.append((ds, fold, '<0.4', name, auc, macro_ap(labels[far], pred), auc, auc))
            print(ds, 'fold', fold, 'checked', flush=True)
        comparisons = [('P1b + P1d (6)', b) for b in ('RF', 'P1b (3)', 'P1d (3)')]
        comparisons.extend([('2 P1b + 1 P1d (3)', 'P1b (3)'), ('1 P1b + 2 P1d (3)', 'P1d (3)'),
                            ('2 P1b + 1 P1d (3)', 'RF'), ('1 P1b + 2 P1d (3)', 'RF')])
        if ds == 'herg':
            comparisons.extend([('P1b + P1d (6) far', 'RF far'), ('P1b + P1d (6) far', 'P1d (3) far')])
        for a, b in comparisons:
            delta = np.asarray(point[a])-point[b]
            draws = (np.stack(boot[a])-boot[b]).mean(0)
            ok = np.isfinite(draws)
            lo, hi = np.quantile(draws[ok], [.025, .975])
            intervals.append((ds, a, b, delta.mean(), lo, hi, (delta > 0).sum(), len(delta), ok.sum()))
    score = pd.DataFrame(scores, columns=['dataset', 'fold', 'similarity', 'model', 'auroc', 'macro_ap',
                                         'min_swap_auroc', 'max_swap_auroc'])
    ci = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds', 'draws'])
    means = score.groupby(['dataset', 'similarity', 'model'], as_index=False).agg(
        folds=('fold', 'size'), auroc=('auroc', 'mean'), macro_ap=('macro_ap', 'mean'))
    for name, df in [('cv_mean', means), ('fold_scores', score), ('paired_scaffold', ci)]:
        df.to_csv(OUT / f'neural_ensemble_{name}.csv', index=False, float_format='%.8f')
    print(means.round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
