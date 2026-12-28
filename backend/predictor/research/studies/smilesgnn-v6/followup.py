"""Bridge follow-up and post-hoc similarity audit. This file only evaluates saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from bridge import BRIDGE, ARMS, run_tag
from crossval import FOLDS, CV, NEURAL, frame, folds, tag
from prepare import DATASETS, HERE, split_path
from screen import SEEDS, task_auc


def nearest(meta, fold):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ok = meta.parent.notna().to_numpy()
    bit = np.zeros((len(meta), 2048), dtype='float32')
    bit[ok] = np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in meta.parent[ok]])
    result = np.full(len(meta), np.nan)
    for f in np.unique(fold):
        test_rows = (fold == f) & ok
        a, b = bit[test_rows], bit[(fold != f) & ok]
        dot = a @ b.T
        sim = dot / (a.sum(1)[:, None] + b.sum(1)[None, :] - dot).clip(min=1)
        result[test_rows] = sim.max(1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cv', type=Path, default=CV)
    parser.add_argument('--bridge', type=Path, default=BRIDGE)
    parser.add_argument('--output', type=Path, default=HERE / 'tables')
    a = parser.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    RDLogger.DisableLog('rdApp.warning')
    details, parts, by_task = [], [], []
    for ds in DATASETS:
        meta = frame(ds, 'train')
        fold = folds(ds, meta)
        sim = nearest(meta, fold)
        v1, v2 = tag(ds), run_tag(ds)
        for split in [*range(FOLDS[ds]), 'val']:
            val = split == 'val'
            labels = pd.read_csv(split_path(ds, 'val' if val else 'train')).iloc[:, 1:]
            rows = np.arange(len(labels)) if val else np.flatnonzero(fold == split)
            y = labels.values[rows]
            for case in (ARMS if val else (*ARMS, *NEURAL, 'RF')):
                bridge = case in ARMS
                path = (a.bridge / f'{ds}_{case}_{split}.npz' if bridge else
                        a.cv / f'{ds}_{case}_fold{split}.npz')
                with np.load(path) as z:
                    assert z['tag'].item() == (v2 if bridge else v1)
                    np.testing.assert_equal(z['row'], rows)
                    p = z['p'][:, 0] if bridge else z['p']
                    params = int(z['trainable'])
                    assert p.shape == (1 if case=='RF' else len(SEEDS), *y.shape)
                    assert np.isfinite(p).all()
                    ens = p.mean(0)
                    auc = task_auc(y, ens)
                    one = [task_auc(y, r).mean() for r in p]
                    entry = dict(dataset=ds, case=case, split=split, n=len(y),
                                 params=params, mean=np.mean(one), ensemble=auc.mean())
                    if val and z['p'].shape[1] > 1:
                        views = z['p'].mean(0)
                        entry.update(random_mean_auc=np.mean([task_auc(y, v).mean() for v in views[1:]]),
                                     mean_abs_dp=np.abs(views[1:] - ens).mean())
                    details.append(entry)
                    for j, name in enumerate(labels.columns):
                        by_task.append(dict(dataset=ds, case=case, split=split, task=name,
                                            n=int(np.isfinite(y[:, j]).sum()),
                                            pos=int(np.nansum(y[:, j])), auc=auc[j]))
                    if val:
                        continue
                    for key, m in [('<0.4', sim[rows]<.4), ('>=0.4', sim[rows]>=.4)]:
                        scores = task_auc(y[m], ens[m])
                        parts.append(dict(dataset=ds, case=case, fold=split, subset=key,
                                          n=m.sum(), valid_tasks=np.isfinite(scores).sum(),
                                          ensemble=np.nanmean(scores)))
    df = pd.DataFrame(details)
    for key, table in [('combined', df), ('cv_similarity', pd.DataFrame(parts)),
                       ('combined_tasks', pd.DataFrame(by_task))]:
        table.to_csv(a.output / f'{key}.csv', index=False, float_format='%.8f')
    print(df[df.split=='val'].round(4).to_string(index=False))
    avg = df[df.split!='val'].groupby(['dataset','case'])[['mean','ensemble']].mean()
    avg.to_csv(a.output/'combined_cv.csv', float_format='%.8f')
    print(avg.round(5))


if __name__ == '__main__':
    main()
