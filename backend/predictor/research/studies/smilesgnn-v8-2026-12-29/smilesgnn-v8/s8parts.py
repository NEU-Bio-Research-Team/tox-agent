"""Outer scaffold partitions (p1, p2, p3) and the inner partitions used for cross-fitting.

p1  v6 GroupKFold on generic scaffolds (the original CV).
p2  the second whole-scaffold assignment the Codex rescue session used (frozen in inputs/).
p3  a third assignment drawn with a new seed, frozen in inputs/. Intended for the one-shot
    confirmation of a configuration that was locked after screening on p2.

All three use the same train molecules, so they are repeated looks, not independent data.
"""
import json

import numpy as np
import pandas as pd

import s8paths as P
from s8paths import INPUTS, sha

from corpus import SPLITS
from crossval import FOLDS, folds as v6_folds, frame

PARTITION_FILES = {'p2': INPUTS / 'partition2_folds.csv', 'p3': INPUTS / 'partition3_folds.csv'}
PARTITION_PROTOCOL = {'p2': INPUTS / 'partition2_protocol.json', 'p3': INPUTS / 'partition3_protocol.json'}
P3_SEED = 20270101
INNER_FOLDS = 4
INNER_SEED = 20270301


def meta(ds):
    return frame(ds, 'train')


def labels(ds):
    """(rows, tasks) float array, NaN where a Tox21 label is missing."""
    return pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:].to_numpy(dtype=float)


def groups_of(table):
    return table.scaffold_generic.fillna('__acyclic__').to_numpy()


def parents_of(table):
    return table.parent.fillna(table.smiles).to_numpy()


def assignment(groups, n_folds, seed):
    """Greedy whole-group assignment (verbatim from the rescue session's repartition_cv.py)."""
    _, group_ids, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(sizes))
    ranked = shuffled[np.argsort(-sizes[shuffled], kind='stable')]
    anchors, rest = ranked[:n_folds], ranked[n_folds:]
    by_group = np.empty(len(sizes), dtype=int)
    by_group[anchors] = rng.permutation(n_folds)
    loads = np.empty(n_folds, dtype=int)
    loads[by_group[anchors]] = sizes[anchors]
    for gid in rng.permutation(rest):
        fold = int(np.argmin(loads))
        by_group[gid] = fold
        loads[fold] += sizes[gid]
    return by_group[group_ids]


def class_counts(y, rows):
    selected = y[rows]
    return (selected == 1).sum(0), (selected == 0).sum(0)


def label_complete(y, rows):
    pos, neg = class_counts(y, rows)
    return bool((pos > 0).all() and (neg > 0).all())


def check_partition(table, y, fold, n_folds):
    group, parent = groups_of(table), parents_of(table)
    assert set(fold) == set(range(n_folds))
    for i in range(n_folds):
        tr, ev = fold != i, fold == i
        assert set(group[tr]).isdisjoint(group[ev])
        assert set(parent[tr]).isdisjoint(parent[ev])
        assert label_complete(y, tr) and label_complete(y, ev)


def draw_partition(ds, seed0):
    table, y = meta(ds), labels(ds)
    group = groups_of(table)
    for seed in range(seed0, seed0 + 64):
        fold = assignment(group, FOLDS[ds], seed)
        if all(label_complete(y, fold == i) for i in range(FOLDS[ds])):
            check_partition(table, y, fold, FOLDS[ds])
            return fold, seed
    raise ValueError(f'{ds}: no label-complete assignment from seed {seed0}')


def outer_folds(ds, part):
    """Fold id of every train row of `ds` under partition `part`."""
    if part == 'p1':
        return v6_folds(ds, meta(ds))
    table = pd.read_csv(PARTITION_FILES[part])
    protocol = json.loads(PARTITION_PROTOCOL[part].read_text())
    assert protocol['folds_sha'] == sha(PARTITION_FILES[part]), f'{part}: fold file changed'
    assert protocol['datasets'][ds]['train_sha'] == sha(SPLITS / f'{ds}_train.csv'), f'{part}: train CSV changed'
    sel = table[table.dataset == ds]
    np.testing.assert_array_equal(sel.row.to_numpy(), np.arange(len(sel)))
    fold = sel.fold.to_numpy()
    check_partition(meta(ds), labels(ds), fold, FOLDS[ds])
    return fold


def inner_folds(ds, part, f, k=INNER_FOLDS, seed0=INNER_SEED):
    """Split the outer-train rows of fold `f` into `k` whole-scaffold inner folds.

    Returns (rows, inner) where `rows` indexes the full train table and `inner[i]` is the inner fold
    of `rows[i]`. Every inner holdout and every inner train part keeps both classes of every task.
    """
    fold = outer_folds(ds, part)
    table, y = meta(ds), labels(ds)
    rows = np.flatnonzero(fold != f)
    group, parent = groups_of(table)[rows], parents_of(table)[rows]
    for seed in range(seed0 + 1000 * f, seed0 + 1000 * f + 256):
        inner = assignment(group, k, seed)
        ok = set(inner) == set(range(k)) and all(
            label_complete(y[rows], inner == i) and label_complete(y[rows], inner != i) for i in range(k))
        if ok:
            for i in range(k):
                assert set(group[inner == i]).isdisjoint(group[inner != i])
                assert set(parent[inner == i]).isdisjoint(parent[inner != i])
            return rows, inner
    raise ValueError(f'{ds} {part} fold {f}: no label-complete inner assignment')


def write_partition3():
    """Create inputs/partition3_* once. Re-running refuses to overwrite."""
    from sklearn.metrics import adjusted_rand_score
    frames, specs = [], {}
    for ds in FOLDS:
        fold, seed = draw_partition(ds, P3_SEED)
        specs[ds] = {'seed': seed, 'fold_sizes': np.bincount(fold).tolist(),
                     'adjusted_rand_vs_p1': adjusted_rand_score(v6_folds(ds, meta(ds)), fold),
                     'adjusted_rand_vs_p2': adjusted_rand_score(outer_folds(ds, 'p2'), fold),
                     'train_sha': sha(SPLITS / f'{ds}_train.csv')}
        assert specs[ds]['adjusted_rand_vs_p2'] < 1 and specs[ds]['adjusted_rand_vs_p1'] < 1
        frames.append(pd.DataFrame({'dataset': ds, 'row': np.arange(len(fold)), 'fold': fold}))
        print(ds, specs[ds], flush=True)
    path = PARTITION_FILES['p3']
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, mode='x')
    PARTITION_PROTOCOL['p3'].write_text(json.dumps({'datasets': specs, 'folds_sha': sha(path),
                                                    'note': 'drawn with assignment() of the rescue session'}, indent=2) + '\n')


if __name__ == '__main__':
    write_partition3()
