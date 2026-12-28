"""Re-evaluate locked SMILESGNN recipes on a second train scaffold partition."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score, average_precision_score

from batches import DEVICE, Pool
from corpus import SPLITS, sha
from network import Predictor
from crossval import FOLDS, folds as first_folds, frame, rf_features, rf_fold
from finetune import pretrained
from metrics import bootstrap_auc, sample_weights
from pilot import fit
from pretrain import RUNS
from screen import task_auc
from task_readout_pilot import ContextTaskReadout, TaskReadout

SEEDS = (0, 1, 2)
START_SEED = 20261229
MODELS = {
    'herg': {'P1b': ('P1b', 'longer', Predictor), 'P1d': ('P1d', 'longer', Predictor)},
    'tox21': {'P1b': ('P1b', 'balanced', Predictor),
              'Task readout atoms': ('P1b', 'balanced', TaskReadout),
              'Task readout CNN': ('P1b', 'balanced', ContextTaskReadout)},
}


def train_data(ds):
    meta = frame(ds, 'train')
    labels = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:]
    assert meta.split.eq('train').all() and len(meta) == len(labels)
    return meta, labels


def assignment(groups, n_folds, seed):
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


def class_counts(labels, rows):
    selected = labels[rows]
    return (selected == 1).sum(0), (selected == 0).sum(0)


def check_partition(meta, y, fold, n_folds):
    group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    parent = meta.parent.fillna(meta.smiles).to_numpy()
    assert set(fold) == set(range(n_folds))
    for i in range(n_folds):
        tr, ev = fold != i, fold == i
        assert set(group[tr]).isdisjoint(group[ev])
        assert set(parent[tr]).isdisjoint(parent[ev])
        for rows in (tr, ev):
            positive, negative = class_counts(y, rows)
            assert (positive > 0).all() and (negative > 0).all()


def prepare(root):
    specs = {}
    frames = []
    for ds, n_folds in FOLDS.items():
        meta, labels = train_data(ds)
        y = labels.to_numpy()
        group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
        old = first_folds(ds, meta)
        seed = START_SEED
        while seed < START_SEED + 64:
            fold = assignment(group, n_folds, seed)
            if all(min(class_counts(y, fold == i)[0]) > 0 and min(class_counts(y, fold == i)[1]) > 0
                   for i in range(n_folds)):
                break
            seed += 1
        else:
            raise ValueError(f'{ds}: no label-complete assignment from fixed seed sequence')
        check_partition(meta, y, fold, n_folds)
        agreement = adjusted_rand_score(old, fold)
        assert agreement < 1
        frames.append(pd.DataFrame({'dataset': ds, 'row': np.arange(len(fold)), 'fold': fold}))
        specs[ds] = {'seed': seed, 'fold_sizes': np.bincount(fold).tolist(), 'adjusted_rand_vs_first': agreement,
                     'train_sha': sha(SPLITS / f'{ds}_train.csv'),
                     'models': {name: recipe for name, (_, recipe, _) in MODELS[ds].items()}}
        print(ds, specs[ds], flush=True)
    fold_file = root / 'folds.csv'
    pd.concat(frames, ignore_index=True).to_csv(fold_file, index=False, mode='x')
    manifest = {
        'datasets': specs, 'model_seeds': SEEDS, 'folds_sha': sha(fold_file),
        'pretrained_sha': sha(RUNS / 'full/joint_s0/last.pt'),
        'code_sha': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
        'hERG_ensemble': '0.5 * mean(P1b seeds) + 0.5 * mean(P1d seeds)',
        'rf': 'v6 train-fold-normalized RF with unchanged parameters',
        'scope': 'existing train CSVs, alternate whole-group scaffold assignments',
    }
    (root / 'protocol.json').write_text(json.dumps(manifest, indent=2) + '\n')


def protocol(root):
    manifest = json.loads((root / 'protocol.json').read_text())
    assert manifest['folds_sha'] == sha(root / 'folds.csv')
    assert manifest['pretrained_sha'] == sha(RUNS / 'full/joint_s0/last.pt')
    assert manifest['model_seeds'] == list(SEEDS)
    assert manifest['code_sha'] == {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
    return manifest, pd.read_csv(root / 'folds.csv')


def partition(manifest, table, ds):
    assert manifest['datasets'][ds]['train_sha'] == sha(SPLITS / f'{ds}_train.csv')
    meta, labels = train_data(ds)
    selected = table[table.dataset == ds]
    np.testing.assert_array_equal(selected.row, np.arange(len(meta)))
    fold = selected.fold.to_numpy()
    check_partition(meta, labels.to_numpy(), fold, FOLDS[ds])
    return meta, labels, fold


def path_for(root, ds, name, fold, seed):
    mapped = name.replace(' ', '_')
    return root / 'predictions' / f'{ds}_{mapped}_f{fold}_s{seed}.npz'


def read_prediction(path, rows, targets):
    with np.load(path) as state:
        np.testing.assert_array_equal(state['row'], rows)
        p = state['p']
    assert p.shape == (len(rows), targets) and np.isfinite(p).all()
    return p


def save_prediction(path, rows, pred, history):
    assert np.isfinite(pred).all() and np.isfinite(history).all()
    tmp = path.with_suffix('.pending.npz')
    np.savez_compressed(tmp, row=rows, p=pred, loss=history)
    tmp.replace(path)


def rf(root, manifest, table, jobs):
    for ds in ('tox21', 'herg'):
        meta, labels, fold = partition(manifest, table, ds)
        y = labels.to_numpy()
        bank = rf_features(meta)
        for f in range(FOLDS[ds]):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            path = path_for(root, ds, 'RF', f, 0)
            if path.exists():
                read_prediction(path, ev, y.shape[1])
                continue
            start = time.monotonic()
            p = rf_fold(ds, bank, y, tr, ev, jobs)
            save_prediction(path, ev, p, np.empty(0))
            print(ds, 'RF', f, 'AUROC', round(task_auc(y[ev], p).mean(), 6),
                  'seconds', round(time.monotonic() - start, 2), flush=True)


def neural(root, manifest, table):
    assert DEVICE.type == 'cuda'
    torch.set_float32_matmul_precision('high')
    source, digest = pretrained(argparse.Namespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    assert digest == manifest['pretrained_sha']
    for ds in ('tox21', 'herg'):
        _, labels, fold = partition(manifest, table, ds)
        pool = Pool(ds+'_train')
        assert pool.tasks == list(labels.columns)
        y = labels.to_numpy()
        for f in range(FOLDS[ds]):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            train_ix = torch.as_tensor(tr, device=DEVICE)
            eval_ix = torch.as_tensor(ev, device=DEVICE)
            for name, (case, recipe, build) in MODELS[ds].items():
                for seed in SEEDS:
                    path = path_for(root, ds, name, f, seed)
                    if path.exists():
                        read_prediction(path, ev, y.shape[1])
                        continue
                    start = time.monotonic()
                    p, loss = fit(pool, train_ix, eval_ix, source, case, seed, recipe, build)
                    save_prediction(path, ev, p[-1], loss)
                    print(ds, name, f, seed, 'AUROC', round(task_auc(y[ev], p[-1]).mean(), 6),
                          'seconds', round(time.monotonic() - start, 2), flush=True)


def macro_ap(y, p):
    aps = []
    for label, score in zip(y.T, p.T):
        keep = np.isfinite(label)
        aps.append(average_precision_score(label[keep], score[keep]))
    return np.mean(aps)


def summary(root, manifest, table):
    scores, intervals = [], []
    for ds, n_folds in FOLDS.items():
        meta, labels, fold = partition(manifest, table, ds)
        y = labels.to_numpy()
        group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
        observed, resamples = defaultdict(list), defaultdict(list)
        for f in range(n_folds):
            ev = np.flatnonzero(fold == f)
            yy = y[ev]
            models = {}
            for name in ('RF', *MODELS[ds]):
                seeds = (0,) if name == 'RF' else SEEDS
                members = [read_prediction(path_for(root, ds, name, f, s), ev, y.shape[1]) for s in seeds]
                models[name] = np.mean(members, axis=0)
            if ds == 'herg':
                models['P1b + P1d'] = .5*(models['P1b'] + models['P1d'])
            weights = sample_weights(group[ev], repeats=4000, seed=2718+f)
            for name, p in models.items():
                auroc = task_auc(yy, p).mean()
                ap = macro_ap(yy, p)
                observed[name].append(auroc)
                resamples[name].append(bootstrap_auc(yy, p, weights))
                scores.append((ds, f, name, len(ev), auroc, ap))
        if ds == 'herg':
            pairs = [('P1d', 'P1b'), ('P1d', 'RF'), ('P1b + P1d', 'RF'), ('P1b + P1d', 'P1d')]
        else:
            pairs = [('Task readout atoms', 'P1b'), ('Task readout CNN', 'P1b'),
                     ('Task readout atoms', 'RF'), ('Task readout CNN', 'RF'),
                     ('Task readout CNN', 'Task readout atoms')]
        for a, b in pairs:
            delta = np.asarray(observed[a])-observed[b]
            boot = (np.stack(resamples[a])-resamples[b]).mean(0)
            ok = np.isfinite(boot)
            lo, hi = np.quantile(boot[ok], [.025, .975])
            intervals.append((ds, a, b, delta.mean(), lo, hi, (delta > 0).sum(), n_folds, ok.sum()))
    folded = pd.DataFrame(scores, columns=['dataset', 'fold', 'model', 'n', 'auroc', 'macro_ap'])
    means = folded.groupby(['dataset', 'model'], as_index=False).agg(
        folds=('fold', 'size'), auroc=('auroc', 'mean'), macro_ap=('macro_ap', 'mean'))
    ci = pd.DataFrame(intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi', 'wins', 'folds', 'draws'])
    for name, data in [('fold_scores', folded), ('cv_mean', means), ('paired_scaffold', ci)]:
        output = root / f'{name}.csv'
        tmp = output.with_suffix('.pending')
        data.to_csv(tmp, index=False, float_format='%.8f')
        tmp.replace(output)
        assert len(pd.read_csv(output)) == len(data)
    print(means.round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'rf', 'neural', 'summary'])
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.root)
        return
    args.root.joinpath('predictions').mkdir(exist_ok=True)
    manifest, table = protocol(args.root)
    if args.phase == 'rf':
        rf(args.root, manifest, table, args.jobs)
    elif args.phase == 'neural':
        neural(args.root, manifest, table)
    else:
        summary(args.root, manifest, table)


if __name__ == '__main__':
    main()
