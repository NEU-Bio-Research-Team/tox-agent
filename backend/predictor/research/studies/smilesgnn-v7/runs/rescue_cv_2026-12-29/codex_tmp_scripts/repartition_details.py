"""Check task and novelty slices on the locked alternate scaffold partition."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from repartition_cv import (FOLDS, MODELS, SEEDS, bootstrap_auc, partition, path_for,
                            protocol, read_prediction, sample_weights, task_auc)


def models(root, ds, fold, rows, tasks):
    preds = {}
    for name in ('RF', *MODELS[ds]):
        seeds = (0,) if name == 'RF' else SEEDS
        members = [read_prediction(path_for(root, ds, name, fold, seed), rows, tasks) for seed in seeds]
        preds[name] = np.mean(members, axis=0)
    if ds == 'herg':
        preds['P1b + P1d'] = .5 * (preds['P1b'] + preds['P1d'])
    return preds


def scores(y, p):
    auc = task_auc(y, p)
    ap = np.asarray([average_precision_score(l[ok], s[ok]) for l, s in zip(y.T, p.T)
                     for ok in [np.isfinite(l)]])
    return auc, ap


def tox21(root, fold, labels):
    y = labels.to_numpy()
    records = []
    for f in range(FOLDS['tox21']):
        rows = np.flatnonzero(fold == f)
        yv = y[rows]
        for name, p in models(root, 'tox21', f, rows, y.shape[1]).items():
            auc, ap = scores(yv, p)
            for t, task in enumerate(labels.columns):
                records.append((f, name, task, (yv[:, t] == 1).sum(), auc[t], ap[t]))
    df = pd.DataFrame(records, columns=['fold', 'model', 'task', 'positive', 'auroc', 'ap'])
    df.to_csv(root / 'tox21_task_scores.csv', index=False, float_format='%.8f')
    print(df.groupby(['model'])[['auroc', 'ap']].mean().round(5).to_string())
    print(df.groupby(['fold', 'model'])['auroc'].mean().unstack().round(5).to_string())


def herg(root, fold, labels, meta):
    y = labels.to_numpy()
    sim = np.load(root / 'herg_nearest_train.npy')
    assert len(sim) == len(y)
    scaffold = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    records, intervals = [], []
    point, boot = defaultdict(list), defaultdict(list)
    for f in range(FOLDS['herg']):
        rows = np.flatnonzero(fold == f)
        preds = models(root, 'herg', f, rows, y.shape[1])
        for similarity, mask in (('<0.4', sim[rows] < .4), ('>=0.4', sim[rows] >= .4)):
            subset = rows[mask]
            yy = y[subset]
            w = sample_weights(scaffold[subset], repeats=4000, seed=2718+f)
            for name, p in preds.items():
                auc, ap = scores(yy, p[mask])
                point[similarity, name].append(auc.mean())
                boot[similarity, name].append(bootstrap_auc(yy, p[mask], w))
                records.append((f, similarity, name, len(subset), auc.mean(), ap.mean()))
    pairs = [('P1d', 'P1b'), ('P1b + P1d', 'RF'), ('P1b + P1d', 'P1d')]
    for similarity in ('<0.4', '>=0.4'):
        for a, b in pairs:
            delta = np.asarray(point[similarity, a])-point[similarity, b]
            draws = (np.stack(boot[similarity, a])-boot[similarity, b]).mean(0)
            lo, hi = np.nanquantile(draws, [.025, .975])
            intervals.append((similarity, a, b, delta.mean(), lo, hi, (delta > 0).sum(), len(delta)))
    df = pd.DataFrame(records, columns=['fold', 'similarity', 'model', 'n', 'auroc', 'ap'])
    ci = pd.DataFrame(intervals, columns=['similarity', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds'])
    df.to_csv(root / 'herg_similarity_scores.csv', index=False, float_format='%.8f')
    ci.to_csv(root / 'herg_similarity_paired.csv', index=False, float_format='%.8f')
    print(df.groupby(['similarity', 'model'])[['auroc', 'ap']].mean().round(5).to_string())
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    ds, dest = sys.argv[1:]
    root = Path(dest)
    manifest, table = protocol(root)
    meta, labels, fold = partition(manifest, table, ds)
    if ds == 'herg':
        herg(root, fold, labels, meta)
    else:
        tox21(root, fold, labels)
