"""Compare a shared pooling query with one query per Tox21 task."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit import SPLITS, FOLDS, frame, folds, macro_ap, sample_weights, bootstrap_auc, task_auc
from context_audit import new_model


def main(dest):
    ds = 'tox21'
    meta = frame(ds, 'train')
    y = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:].to_numpy()
    ids = folds(ds, meta)
    groups = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    rows_out, intervals = [], []
    observed, boot = defaultdict(list), defaultdict(list)
    models = {'P1b balanced': 'P1b', 'Shared pooling query': 'P1b_shared_query',
              'Task-specific pooling queries': 'P1b_task_atoms'}
    for fold in range(FOLDS[ds]):
        rows = np.flatnonzero(ids == fold)
        labels = y[rows]
        weights = sample_weights(groups[rows], repeats=4000, seed=2718+fold)
        for name, case in models.items():
            p = new_model(ds, 'balanced', case, fold, rows, labels)[0]
            auc = task_auc(labels, p).mean()
            observed[name].append(auc)
            boot[name].append(bootstrap_auc(labels, p, weights))
            rows_out.append((ds, fold, name, auc, macro_ap(labels, p)))
    comparisons = [('Task-specific pooling queries', 'Shared pooling query'),
                   ('Shared pooling query', 'P1b balanced')]
    for a, b in comparisons:
        delta = np.asarray(observed[a])-observed[b]
        resampled = (np.stack(boot[a])-boot[b]).mean(0)
        ok = np.isfinite(resampled)
        lo, hi = np.quantile(resampled[ok], [.025, .975])
        intervals.append((ds, a, b, delta.mean(), lo, hi, (delta > 0).sum(), len(delta), ok.sum()))
    fold_df = pd.DataFrame(rows_out, columns=['dataset', 'fold', 'model', 'auroc', 'macro_ap'])
    mean_df = fold_df.groupby(['dataset', 'model'], as_index=False).agg(
        folds=('fold', 'size'), auroc=('auroc', 'mean'), macro_ap=('macro_ap', 'mean'))
    ci = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds', 'draws'])
    for name, df in [('cv_mean', mean_df), ('fold_scores', fold_df), ('paired_scaffold', ci)]:
        df.to_csv(dest / f'shared_query_{name}.csv', index=False, float_format='%.8f', mode='x')
    print(mean_df.round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
