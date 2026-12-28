"""Recompute paired train-CV metrics and scaffold bootstrap for the rescue checks."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from corpus import SPLITS
from network import CASES
from crossval import FOLDS, folds, frame
from followup import nearest
from metrics import bootstrap_auc, sample_weights
from pretrain import RUNS
from screen import task_auc

OUT = Path(__file__).resolve().parent
CV = RUNS.parent.parent / 'smilesgnn-v6' / 'cv'
SCORE = pd.read_csv(RUNS / 'full/scores.csv').set_index(['dataset', 'init', 'case', 'split'])


def macro_ap(y, p):
    return np.mean([average_precision_score(l[ok], q[ok])
                    for l, q in zip(y.T, p.T) for ok in [np.isfinite(l)]])


def get_fold(ds, i, rows, train, y, stage):
    with np.load(CV / f'{ds}_RF_fold{i}.npz') as ref:
        np.testing.assert_array_equal(ref['row'], rows)
        models = {'RF': ref['p'].mean(0)}
        rf_tag = ref['tag'].item()
    for case in ('Aug', 'NoCtx', 'PairG'):
        with np.load(CV / f'{ds}_{case}_fold{i}.npz') as ref:
            np.testing.assert_array_equal(ref['row'], rows)
            assert ref['tag'].item() == rf_tag
            assert ref['p'].shape == (3, *y.shape)
            models[f'v6-{case}'] = ref['p'].mean(0)
            models[f'RF+v6-{case}'] = 0.5 * (models['RF'] + models[f'v6-{case}'])
    loss_rows = []
    for case in CASES:
        p = []
        for s in range(3):
            name = f'joint_p0_{case}_{ds}_f{i}_s{s}.pt'
            state = torch.load(RUNS / 'full/downstream' / name, weights_only=True, map_location='cpu')
            np.testing.assert_array_equal(state['rows'], rows)
            np.testing.assert_array_equal(state['train_rows'], train)
            p.append(state['p'].numpy())
            np.testing.assert_allclose(task_auc(y, p[-1]).mean(), state['auroc'], atol=1e-12)
            loss_rows.append([ds, i, case, s, *state['train_loss']])
        models[case] = np.stack(p).mean(0)
        np.testing.assert_allclose(task_auc(y, models[case]).mean(),
                                   SCORE.loc[(ds, 'joint', case, f'f{i}'), 'ensemble'], atol=1e-12)
    models['P1a+P1b'] = .5 * (models['P1a'] + models['P1b'])
    models['P1b+P1d'] = .5 * (models['P1b'] + models['P1d'])
    models['RF+P1a'] = 0.5 * (models['RF'] + models['P1a'])
    models['RF+P1b'] = 0.5 * (models['RF'] + models['P1b'])
    models['RF+P1d'] = 0.5 * (models['RF'] + models['P1d'])
    models['RF+25%P1b'] = .75 * models['RF'] + .25 * models['P1b']
    if stage == 'pilot':
        specs = [('P1d-4views', 'views', 'P1d', None), ('P1b-random', 'random', 'P1b', -1),
                 ('P1b-replay8', 'longer', 'P1b', 0), ('P1b-16epochs', 'longer', 'P1b', 1)]
        if ds == 'tox21':
            specs.extend([('P1b-balanced', 'balanced', 'P1b', -1),
                          ('P1b-random-balanced', 'random-balanced', 'P1b', -1)])
        for name, recipe, case, ep in specs:
            seed_preds = []
            for s in range(3):
                with np.load(OUT / f'{ds}_{recipe}_{case}_f{i}_s{s}.npz') as data:
                    np.testing.assert_array_equal(data['row'], rows)
                    p = data['p']
                    seed_preds.append(p.mean(0) if ep is None else p[ep])
            models[name] = np.stack(seed_preds).mean(0)
        models['RF+P1b-random'] = .5 * (models['RF'] + models['P1b-random'])
        models['RF+P1d-4views'] = .5 * (models['RF'] + models['P1d-4views'])
        if 'P1b-balanced' in models:
            models['RF+P1b-balanced'] = .5 * (models['RF'] + models['P1b-balanced'])
        if 'P1b-16epochs' in models:
            models['RF+P1b-16epochs'] = .5 * (models['RF'] + models['P1b-16epochs'])
    return models, loss_rows


def audit(stage):
    all_scores, all_intervals, all_tasks, all_loss, all_slices = [], [], [], [], []
    for ds, nf in FOLDS.items():
        meta = frame(ds, 'train')
        fold = folds(ds, meta)
        scaffold = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
        path = OUT / f'{ds}_nearest.npy'
        if not path.exists():
            np.save(path, nearest(meta, fold))
        sim = np.load(path)
        labels = pd.read_csv(SPLITS / f'{ds}_train.csv').iloc[:, 1:]
        y = labels.to_numpy()
        assert set(np.unique(y[np.isfinite(y)])) == {0, 1}
        stats = defaultdict(list)
        observed = defaultdict(list)
        for i in range(nf):
            rows = np.flatnonzero(fold == i)
            train = np.flatnonzero(fold != i)
            labels_f = y[rows]
            g = scaffold[rows]
            weights = sample_weights(g, repeats=4000, seed=2718+i)
            preds, histories = get_fold(ds, i, rows, train, labels_f, stage)
            all_loss.extend(histories)
            for name, pred in preds.items():
                task_scores = task_auc(labels_f, pred)
                auc = task_scores.mean()
                ap = macro_ap(labels_f, pred)
                all_scores.append((ds, i, name, len(rows), auc, ap))
                stats[name].append(bootstrap_auc(labels_f, pred, weights))
                observed[name].append(auc)
                for key, keep in (('<0.4', sim[rows] < .4), ('>=0.4', sim[rows] >= .4)):
                    per_task = task_auc(labels_f[keep], pred[keep])
                    all_slices.append((ds, i, key, name, keep.sum(), np.isfinite(per_task).sum(),
                                       np.nanmean(per_task)))
                counts = np.sum(labels_f == 1, axis=0)
                for task, positives, score in zip(labels.columns, counts, task_scores):
                    all_tasks.append((ds, i, name, task, positives, score))
            print(ds, i, 'n_scaffold', len(np.unique(g)), 'max_scaffold', pd.Series(g).value_counts().max(), flush=True)
        comparisons = [('P1b', 'RF'), ('P1d', 'RF'), ('P1d', 'P1b'), ('RF+P1b', 'RF'),
                       ('RF+P1d', 'RF'), ('RF+25%P1b', 'RF'),
                       ('RF+v6-Aug', 'RF'), ('RF+P1b', 'RF+v6-Aug'),
                       ('RF+P1b', 'RF+v6-NoCtx'), ('RF+P1b', 'RF+v6-PairG'),
                       ('RF+P1b', 'RF+P1a'), ('P1a+P1b', 'RF'), ('P1b+P1d', 'RF'),
                       ('P1b+P1d', 'P1a+P1b')]
        if stage == 'pilot':
            comparisons.extend([('P1d-4views', 'P1d'), ('P1d-4views', 'RF'), ('RF+P1d-4views', 'RF'),
                                ('P1b', 'P1b-random'), ('RF+P1b', 'RF+P1b-random')])
            if 'P1b-balanced' in observed:
                comparisons.extend([('P1b-balanced', 'P1b'), ('P1b-balanced', 'RF'),
                                    ('RF+P1b-balanced', 'RF'),
                                    ('RF+P1b-balanced', 'RF+v6-Aug'),
                                    ('RF+P1b-balanced', 'RF+P1b'),
                                    ('P1b-balanced', 'P1b-replay8')])
            if 'P1b-random-balanced' in observed:
                comparisons.extend([('P1b-balanced', 'P1b-random-balanced'),
                                    ('P1b-random-balanced', 'P1b-random'),
                                    ('P1b-random-balanced', 'RF')])
            if 'P1b-16epochs' in observed:
                comparisons.extend([('P1b-16epochs', 'P1b-replay8'), ('P1b-16epochs', 'RF'),
                                    ('P1b-replay8', 'P1b'), ('RF+P1b-16epochs', 'RF')])
        assert all(len(scores) == nf for scores in observed.values())
        for a, b in comparisons:
            delta = np.asarray(observed[a]) - observed[b]
            bootstrap = (np.stack(stats[a]) - stats[b]).mean(0)
            good = np.isfinite(bootstrap)
            lo, hi = np.quantile(bootstrap[good], [.025, .975])
            all_intervals.append((ds, a, b, float(delta.mean()), lo, hi,
                                  int((delta > 0).sum()), nf, int(good.sum())))
    score_frame = pd.DataFrame(all_scores, columns=['dataset', 'fold', 'model', 'n', 'auroc', 'ap'])
    interval_frame = pd.DataFrame(all_intervals, columns=['dataset', 'a', 'b', 'delta', 'lo', 'hi',
                                                         'wins', 'folds', 'valid_bootstrap'])
    task_frame = pd.DataFrame(all_tasks, columns=['dataset', 'fold', 'model', 'task', 'positive', 'auroc'])
    losses = pd.DataFrame(all_loss, columns=['dataset', 'fold', 'model', 'seed', *map(str, range(1, 9))])
    slices = pd.DataFrame(all_slices, columns=['dataset', 'fold', 'similarity', 'model', 'n', 'tasks', 'auroc'])
    for name, df in [('metrics', score_frame), ('paired', interval_frame), ('tasks', task_frame),
                     ('loss', losses), ('similarity', slices)]:
        df.to_csv(OUT / f'{stage}_{name}.csv', index=False, float_format='%.8f')
    print(score_frame.groupby(['dataset', 'model'])[['auroc', 'ap']].mean().to_string(float_format='%.5f'))
    print(interval_frame.to_string(index=False, float_format='%.5f'))
    print(losses.groupby(['dataset', 'model'])[['1', '4', '8']].mean().to_string(float_format='%.4f'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['baseline', 'pilot'])
    audit(parser.parse_args().stage)


if __name__ == '__main__':
    main()
