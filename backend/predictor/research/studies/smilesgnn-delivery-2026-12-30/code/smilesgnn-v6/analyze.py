"""Generate validation and grouped cross-validation CSVs from saved predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from crossval import CV, NEURAL, FOLDS, folds, frame, tag
from metrics import bootstrap_auc, chemistry, predictions, sample_weights
from prepare import DATASETS, HERE, split_path
from screen import OUT, SEEDS, task_auc


def validation(ds, folder, summary, slices, per_task, paired, influence):
    df = pd.read_csv(split_path(ds, 'val'))
    y = df.iloc[:, 1:].values
    tr, va = frame(ds, 'train'), frame(ds, 'val')
    sim, clean = chemistry(tr, va)
    runs, rewrites, sizes = predictions(ds, y, folder)
    ens = {c: p.mean(0) for c, p in runs.items()}
    if ds == 'herg':
        # Post-hoc sensitivity check. Select the groups by size, regardless of labels.
        groups = va.scaffold_generic.fillna('__acyclic__').to_numpy()
        for label, mask in [('all', np.ones(len(y), dtype=bool)), ('<0.4', sim < .4)]:
            largest = pd.Series(groups[mask]).value_counts().index[0]
            removed = mask & (groups == largest)
            for case, p in ens.items():
                keep = mask & ~removed
                influence.append(dict(dataset=ds, subset=label, case=case, scaffold=largest,
                                      n=int(mask.sum()), removed=int(removed.sum()),
                                      removed_positive=int(y[removed].sum()), kept=int(keep.sum()),
                                      before=task_auc(y[mask], p[mask]).mean(),
                                      after=task_auc(y[keep], p[keep]).mean()))
    scores = {}
    for case, p in ens.items():
        assert p.shape == y.shape and np.isfinite(p).all()
        single = [task_auc(y, s).mean() for s in runs[case]]
        auc = task_auc(y, p)
        scores[case] = auc.mean()
        entry = dict(dataset=ds, case=case, models=len(single), params=sizes.get(case),
                     mean=np.mean(single), sd=np.std(single, ddof=1) if len(single)>1 else None,
                     ensemble=auc.mean(), **{f'auc_{j}': v for j, v in enumerate(single)})
        if case in rewrites:
            entry.update(random_mean_auc=np.mean([task_auc(y, q).mean() for q in rewrites[case]]),
                         mean_abs_dp=np.abs(rewrites[case] - p).mean(),
                         mean_views_auc=task_auc(y, (p+rewrites[case].sum(0))/4).mean())
        summary.append(entry)
        for j, name in enumerate(df.columns[1:]):
            ok = np.isfinite(y[:, j])
            label, prob = y[ok, j], p[ok, j]
            np.testing.assert_allclose(auc[j], roc_auc_score(label, prob))
            info = dict(dataset=ds, case=case, task=name, n=len(label), pos=int(label.sum()),
                        prevalence=label.mean(), auroc=auc[j], ap=average_precision_score(label, prob))
            # Rank scores are not calibrated probabilities.
            if case != 'v5_rank':
                l = logit(np.clip(prob.astype(float), 1e-6, 1-1e-6))
                cal = LogisticRegression(C=1e8, max_iter=500, tol=1e-7).fit(l[:, None], label)
                info.update(brier=np.square(label-prob).mean(),
                            slope=cal.coef_[0, 0], intercept=cal.intercept_[0])
            per_task.append(info)
        for key, mask in [('all', np.ones(len(va),bool)), ('no_train_parent', clean),
                          ('<0.4', sim < .4), ('0.4-0.7', (sim >= .4) & (sim < .7)),
                          ('>=0.7', sim >= .7), ('>=0.4', sim >= .4),
                          ('<=24_atoms', va.heavy.to_numpy() <= 24), ('>24_atoms', va.heavy.to_numpy() > 24)]:
            by_task = task_auc(y[mask], p[mask])
            slices.append(dict(dataset=ds, case=case, subset=key, n=int(mask.sum()),
                               valid_tasks=int(np.isfinite(by_task).sum()),
                               mean_pos=np.nansum(y[mask], 0).mean(), auc_valid=np.nanmean(by_task)))
    comparators = ['Z1', 'G2_q', 'G', 'S', 'PairG', 'Late', 'Atom', 'Shuffle', 'RF', 'S_b1', 'v5_rank', 'v5_stack']
    for unit, groups in [('row', np.arange(len(y))), ('generic_scaffold', va.scaffold_generic.fillna('__acyclic__'))]:
        w = sample_weights(groups)
        draws = {c: bootstrap_auc(y, ens[c], w) for c in comparators+['Pair', 'Aug']}
        for a in ['Pair', 'Aug']:
            for b in comparators + (['Pair'] if a == 'Aug' else []):
                diff = draws[a] - draws[b]
                lo, hi = np.nanquantile(diff, [0.025, 0.975])
                paired.append(dict(dataset=ds, unit=unit, groups=len(np.unique(groups)),
                                   a=a, b=b, diff=scores[a]-scores[b], lo=lo, hi=hi,
                                   complete=int(np.isfinite(diff).sum())))


def cv_scores(ds, folder):
    meta = frame(ds, 'train')
    fold, run_id = folds(ds, meta), tag(ds)
    y = pd.read_csv(split_path(ds, 'train')).iloc[:, 1:].values
    result = []
    for case in [*NEURAL, 'RF']:
        for f in range(FOLDS[ds]):
            with np.load(folder / f'{ds}_{case}_fold{f}.npz') as z:
                assert z['tag'].item() == run_id
                ix, p = z['row'], z['p']
                np.testing.assert_equal(ix, np.flatnonzero(fold == f))
                assert p.shape == (1 if case=='RF' else len(SEEDS), len(ix), y.shape[1])
                single = [task_auc(y[ix], q).mean() for q in p]
                ensemble = task_auc(y[ix], p.mean(0)).mean()
                assert np.isfinite([ensemble]+single).all()
                result.append(dict(dataset=ds, case=case, fold=f, n=len(ix),
                                   params=int(z['trainable']), mean=np.mean(single),
                                   ensemble=ensemble, **{f'auc_{j}': v for j, v in enumerate(single)}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['validation', 'cv', 'both'], default='both')
    parser.add_argument('--screen', type=Path, default=OUT)
    parser.add_argument('--cv', type=Path, default=CV)
    parser.add_argument('--output', type=Path, default=HERE / 'tables')
    a = parser.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if a.mode != 'cv':
        records = {name: [] for name in ('summary', 'subsets', 'tasks', 'paired', 'influence')}
        for ds in DATASETS:
            validation(ds, a.screen, *records.values())
        for key, rows in records.items():
            pd.DataFrame(rows).to_csv(a.output / f'{key}.csv', index=False, float_format='%.8f')
        print(pd.DataFrame(records['summary'])[['dataset','case','mean','sd','ensemble']].round(4).to_string(index=False))
    if a.mode != 'validation':
        raw = pd.DataFrame([r for ds in DATASETS for r in cv_scores(ds, a.cv)])
        raw.to_csv(a.output / 'folds.csv', index=False, float_format='%.8f')
        means = raw.groupby(['dataset', 'case'])[['mean','ensemble']].mean()
        means.to_csv(a.output / 'cv_mean.csv', float_format='%.8f')
        print(means.round(4))


if __name__ == '__main__':
    main()
