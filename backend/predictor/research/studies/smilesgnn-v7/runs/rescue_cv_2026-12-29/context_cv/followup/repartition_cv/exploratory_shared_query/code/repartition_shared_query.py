"""Run the exploratory shared Tox21 query on already locked alternate folds."""
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from repartition_cv import (DEVICE, FOLDS, Pool, RUNS, SEEDS, bootstrap_auc, fit,
                            macro_ap, partition, path_for, pretrained, protocol,
                            read_prediction, sample_weights, save_prediction, task_auc)
from shared_readout_pilot import SharedQueryReadout


def main(root):
    ds = 'tox21'
    manifest, table = protocol(root)
    meta, labels, split = partition(manifest, table, ds)
    y = labels.to_numpy()
    group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    assert DEVICE.type == 'cuda'
    torch.set_float32_matmul_precision('high')
    pool = Pool(ds+'_train')
    assert pool.tasks == list(labels.columns)
    src, digest = pretrained(Namespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    assert digest == manifest['pretrained_sha']
    out = root / 'exploratory_shared_query'
    out.mkdir(exist_ok=True)
    out.joinpath('predictions').mkdir(exist_ok=True)
    for f in range(FOLDS[ds]):
        tr, ev = np.flatnonzero(split != f), np.flatnonzero(split == f)
        train_ix, eval_ix = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(ev, device=DEVICE)
        for seed in SEEDS:
            path = path_for(out, ds, 'Shared pooling query', f, seed)
            if path.exists():
                read_prediction(path, ev, y.shape[1])
                continue
            start = time.monotonic()
            pred, loss = fit(pool, train_ix, eval_ix, src, 'P1b', seed, 'balanced', SharedQueryReadout)
            save_prediction(path, ev, pred[-1], loss)
            print(ds, 'shared query', f, seed, 'seconds', round(time.monotonic()-start, 2), flush=True)
    scores, observed, boot = [], defaultdict(list), defaultdict(list)
    for f in range(FOLDS[ds]):
        rows = np.flatnonzero(split == f)
        weights = sample_weights(group[rows], repeats=4000, seed=2718+f)
        for name in ('RF', 'P1b', 'Task readout atoms', 'Task readout CNN', 'Shared pooling query'):
            folder = out if name == 'Shared pooling query' else root
            seeds = (0,) if name == 'RF' else SEEDS
            p = np.mean([read_prediction(path_for(folder, ds, name, f, s), rows, y.shape[1]) for s in seeds], axis=0)
            auc = task_auc(y[rows], p).mean()
            observed[name].append(auc)
            boot[name].append(bootstrap_auc(y[rows], p, weights))
            scores.append((ds, f, name, auc, macro_ap(y[rows], p)))
    intervals = []
    for other in ('RF', 'P1b', 'Task readout atoms'):
        delta = np.asarray(observed['Shared pooling query'])-observed[other]
        replicates = (np.stack(boot['Shared pooling query'])-boot[other]).mean(0)
        lo, hi = np.nanquantile(replicates, [.025,.975])
        intervals.append((ds, 'Shared pooling query', other, delta.mean(), lo, hi, (delta>0).sum(), len(delta)))
    df = pd.DataFrame(scores, columns=['dataset', 'fold', 'model', 'auroc', 'macro_ap'])
    mean = df.groupby(['dataset','model'], as_index=False).agg(folds=('fold','size'), auroc=('auroc','mean'),
                                                               macro_ap=('macro_ap','mean'))
    ci = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds'])
    for name, data in [('cv_mean', mean), ('fold_scores', df), ('paired_scaffold', ci)]:
        data.to_csv(out / f'{name}.csv', index=False, float_format='%.8f')
    print(mean.round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
