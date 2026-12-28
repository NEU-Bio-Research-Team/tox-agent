"""Compare the Tox21 task readout while matching its atom inputs and fold protocol."""
from collections import defaultdict

import numpy as np
import pandas as pd

from audit import OUT, SPLITS, FOLDS, frame, folds, macro_ap, sample_weights, bootstrap_auc
from context_audit import new_model, reference_models
from screen import task_auc


def main():
    ds = 'tox21'
    meta = frame(ds, 'train')
    split = folds(ds, meta)
    group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    labels = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:]
    y = labels.to_numpy()
    scores, intervals = [], []
    obs, resampling = defaultdict(list), defaultdict(list)
    for fold in range(FOLDS[ds]):
        rows = np.flatnonzero(split == fold)
        train = np.flatnonzero(split != fold)
        yy = y[rows]
        p = {'RF': reference_models(ds, fold, rows, train)['RF']}
        for label, name in [('P1b balanced', 'P1b'), ('P1b + CNN residual', 'P1b_context'),
                            ('Task readout atoms', 'P1b_task_atoms'),
                            ('Task readout CNN', 'P1b_task_context')]:
            p[label] = new_model(ds, 'balanced', name, fold, rows, yy)[0]
        weights = sample_weights(group[rows], repeats=4000, seed=2718+fold)
        for name, pred in p.items():
            auc = task_auc(yy, pred).mean()
            ap = macro_ap(yy, pred)
            obs[name].append(auc)
            resampling[name].append(bootstrap_auc(yy, pred, weights))
            scores.append((ds, fold, name, auc, ap))
        print(ds, 'fold', fold, 'checked', flush=True)
    pairs = [('Task readout CNN', 'Task readout atoms'),
             ('Task readout CNN', 'P1b balanced'), ('Task readout CNN', 'RF'),
             ('Task readout atoms', 'P1b balanced'),
             ('Task readout CNN', 'P1b + CNN residual')]
    for a, b in pairs:
        delta = np.asarray(obs[a])-obs[b]
        boot = (np.stack(resampling[a])-resampling[b]).mean(0)
        ok = np.isfinite(boot)
        lo, hi = np.quantile(boot[ok], [.025, .975])
        intervals.append((ds, a, b, delta.mean(), lo, hi, (delta > 0).sum(), len(delta), ok.sum()))
    fold_score = pd.DataFrame(scores, columns=['dataset', 'fold', 'model', 'auroc', 'macro_ap'])
    ci = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds', 'draws'])
    means = fold_score.groupby(['dataset', 'model'], as_index=False).agg(
        folds=('fold', 'size'), auroc=('auroc', 'mean'), macro_ap=('macro_ap', 'mean'))
    for key, table in [('cv_mean', means), ('fold_scores', fold_score), ('paired_scaffold', ci)]:
        table.to_csv(OUT / f'task_readout_{key}.csv', index=False, float_format='%.8f')
    print(means.round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    main()
