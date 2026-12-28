"""Repeat the equal-model-budget hERG seed swap on the alternate partition."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from repartition_cv import (FOLDS, SEEDS, bootstrap_auc, partition, path_for,
                            protocol, read_prediction, sample_weights, task_auc)


def main(root):
    ds = 'herg'
    manifest, table = protocol(root)
    meta, labels, fold_ids = partition(manifest, table, ds)
    y = labels.to_numpy()
    group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    boot, point = defaultdict(list), defaultdict(list)
    scores = []
    for f in range(FOLDS[ds]):
        rows = np.flatnonzero(fold_ids == f)
        yy = y[rows]
        raw = {
            name: np.stack([read_prediction(path_for(root, ds, name, f, s), rows, 1) for s in SEEDS])
            for name in ('P1b', 'P1d')
        }
        b, d = raw['P1b'].mean(0), raw['P1d'].mean(0)
        swap = (raw['P1d'] - raw['P1b']) / 3
        p = {'P1b (3)': b[None], 'P1d (3)': d[None],
             '2 P1b + 1 P1d (3)': b[None] + swap, '1 P1b + 2 P1d (3)': d[None] - swap}
        w = sample_weights(group[rows], repeats=4000, seed=2718+f)
        for name, variants in p.items():
            aurocs = [task_auc(yy, v).mean() for v in variants]
            mean = np.mean(aurocs)
            point[name].append(mean)
            boot[name].append(np.mean([bootstrap_auc(yy, v, w) for v in variants], axis=0))
            scores.append((f, name, mean, min(aurocs), max(aurocs)))
    intervals = []
    for a, b in [('2 P1b + 1 P1d (3)', 'P1b (3)'), ('1 P1b + 2 P1d (3)', 'P1d (3)')]:
        delta = np.asarray(point[a]) - point[b]
        samples = (np.stack(boot[a])-boot[b]).mean(0)
        lo, hi = np.nanquantile(samples, [.025, .975])
        intervals.append((a, b, delta.mean(), lo, hi, (delta > 0).sum(), len(delta)))
    df = pd.DataFrame(scores, columns=['fold', 'model', 'auroc', 'min_swap_auroc', 'max_swap_auroc'])
    ci = pd.DataFrame(intervals, columns=['a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds'])
    df.to_csv(root / 'herg_equal_budget_fold_scores.csv', index=False, float_format='%.8f')
    ci.to_csv(root / 'herg_equal_budget_paired.csv', index=False, float_format='%.8f')
    print(df.groupby('model')['auroc'].mean().round(5).to_string())
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
