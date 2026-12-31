"""Descriptive v8 audit. Strictly train-only new scores. Run rf_matched.py first.

All computations use the saved p2 and p3 holdouts. 'A' and 'C' below are the
paired E2 hard arms. No context model is fitted in the inner folds of E2; the
level-2 experiment therefore uses RF and/or A only, never C. Exports contain
aggregate scores only. This is not an independent evaluation or a tuning loop.
"""
from pathlib import Path
import argparse
import re
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V8 = ROOT / 'smilesgnn-v8'
OUT = HERE / 'tables'
sys.path.insert(0, str(V8))
import report as v8

TASKS = {'herg': ['hERG'], 'tox21': ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase',
          'NR-ER', 'NR-ER-LBD', 'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']}


def archive():
    """Merge only reported results. Rank bounds preserve the display precision.

    Add six new entries per endpoint. Do not count the three reference entries
    twice. For old rows use the full precision of the master CSV. No raw labels,
    no member fits, no test-time blending or extra test evaluations here.
    """
    df = pd.read_csv(ROOT / 'master-discrimination-2026-12-29/master_discrimination.csv')
    doc = (V8 / 'runs/final/FINAL_TEST.md').read_text()
    out, session = [], []
    refs = {'RF': 'RF (ECFP4 counts+MACCS+descriptors)',
            'ChemBERTa-v1': 'ChemBERTa-v1', 'MolFormer-full': 'MolFormer-full'}
    for ds, title in [('herg', 'hERG'), ('tox21', 'Tox21')]:
        tab = df[df.cohort == ds + '_frozen_test'].copy()
        old = [(r.model, r.auroc, r.auroc, r.auroc, 'master', r.ap) for r in tab.itertuples()]
        assert len(old) == 139 and len(set(x[0] for x in old)) == 139
        sec = doc.split('## ' + title + '\n')[1].split('## ')[0]
        parsed = re.findall(r'^\| ([^|]+?) \| (\d\.\d{3}) \[([^\]]+)\] \| ([^|]+?) \|', sec, re.M)
        assert len(parsed) == 9
        new = []
        for name, score, ci, delta in parsed:
            v = float(score)
            if name in refs:
                orig = float(tab[tab.model == refs[name]].auroc.iloc[0])
                assert abs(orig - v) <= .000501
            else:
                new.append(('v8 / ' + name, v, v - .0005, v + .0005, 'v8-table', np.nan))
            session.append(dict(dataset=ds, model=name, auroc=v, reported_ci=ci, reported_vs_RF=delta))
        assert len(new) == 6
        rows = old + new
        for i, (name, v, lo, hi, tag, ap) in enumerate(rows):
            other = [row for j, row in enumerate(rows) if i != j]
            rmin = 1 + sum(o[2] > hi for o in other)
            rmax = 1 + sum(o[3] > lo for o in other)
            out.append(dict(dataset=ds, rank_min=rmin, rank_max=rmax, model=name,
                            auroc=v, precision=tag, ap_if_recorded=ap, cohort_size=len(rows)))
    s = pd.DataFrame(session)
    s['rank_display'] = s.groupby('dataset').auroc.rank(ascending=False, method='min').astype(int)
    s.sort_values(['dataset', 'rank_display']).to_csv(OUT / 'session.csv', index=False)
    rank = pd.DataFrame(out).sort_values(['dataset', 'rank_min', 'rank_max', 'model'])
    rank.to_csv(OUT / 'archive.csv', index=False)
    print(rank[(rank.precision == 'v8-table') | (rank.rank_min == 1)].to_string(index=False))


def auc_ap(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def get_predictions(ds, part, f, arm):
    _, _, base = fold_data(ds, part, f)
    paths = v8.arm_files(V8 / 'runs' / part / 'pred', ds, arm, f, part)
    seeds = [int(path.stem.rsplit('_s', 1)[-1]) for path in paths]
    assert seeds == ([0] if arm == 'RF' else [0, 1, 2]), (ds, part, f, arm, seeds)
    pp = []
    for path in paths:
        row, p = v8.read_prediction(path)
        np.testing.assert_array_equal(row, base)
        assert np.isfinite(p).all() and p.shape == (len(base),len(TASKS[ds]))
        pp.append(p)
    return np.stack(pp)


def fold_data(ds, part, f):
    fold = v8.meta()[ds + '_' + part]
    masks = fold != f, fold == f
    return v8.meta()[ds + '_y'], *(np.flatnonzero(x) for x in masks)


def inner_teachers(ds, part, f, tr, ev, groups):
    """Rebuild inner-OOF matrices from the 4 split files and check boundaries."""
    d = V8 / 'runs' / part / 'teachers'
    rf = np.full((len(groups), len(TASKS[ds])), np.nan)
    a = np.stack([rf.copy() for _ in range(3)])
    all_hold = []
    for k in range(4):
        with np.load(d / f'rf_{ds}_f{f}_k{k}.npz') as z:
            row, fit, pred = z['row'], z['train'], z['p']
        np.testing.assert_array_equal(np.sort(np.r_[row,fit]), tr)
        assert not set(groups[fit]) & set(groups[row])
        assert not set(groups[ev]) & set(groups[fit])
        rf[row] = pred
        all_hold.append(row)
        for seed in range(3):
            with np.load(d / f'A_{ds}_f{f}_k{k}_s{seed}.npz') as z:
                np.testing.assert_array_equal(row, z['row'])
                a[seed, row] = z['p']
    np.testing.assert_array_equal(np.sort(np.concatenate(all_hold)), tr)
    for seed in range(3):
        with np.load(d / f'soft_{ds}_f{f}_s{seed}.npz') as z:
            np.testing.assert_array_equal(tr, z['row'])
            np.testing.assert_allclose(a[seed,tr], z['a_oof'], atol=1e-6)
            np.testing.assert_allclose(rf[tr], z['rf_oof'], atol=1e-6)
    assert np.isnan(a[:,ev]).all() and np.isnan(rf[ev]).all()
    return rf[tr], a[:,tr].mean(0)


def second_level(y, inn, test, cross):
    """Low-capacity probe, fixed C=0.01. Feature = predicted logit, not a label.

    Same-task fit uses one column per expert. All-task uses 12 per expert.
    This is an analogue of the v5 idea on v8 teachers, NOT a v5 reproduction.
    """
    assert len(inn) == len(test)
    def cols(mats, j):
        return np.hstack([logit(np.clip(m if cross else m[:, j:j+1], .02, .98)) for m in mats])
    probs = []
    for j, lab in enumerate(y.T):
        good = np.isfinite(lab)
        lr = LogisticRegression(C=.01, class_weight='balanced', max_iter=2000)
        lr.fit(cols(inn, j)[good], lab[good].astype(int))
        probs.append(lr.predict_proba(cols(test, j))[:, 1])
    return np.column_stack(probs)


def pair_errors(y, s, t):
    """Pair-level contributions; a tie scores one half for each side."""
    valid = np.isfinite(y)
    y, s, t = y[valid], s[valid].astype(float), t[valid].astype(float)
    def score(z):
        return .5 + .5*np.sign(z[y==1,None] - z[None,y==0])
    a, b, ab = score(s), score(t), score(s+t)
    assert abs(a.mean() - roc_auc_score(y, s)) < 1e-10
    return dict(both_wrong=((1-a)*(1-b)).mean(), only_first_right=(a*(1-b)).mean(),
                only_second_right=((1-a)*b).mean(),
                gain_from_first=(ab*(1-b)).mean(), loss_vs_second=((1-ab)*b).mean(),
                gain_from_second=(ab*(1-a)).mean(), loss_vs_first=((1-ab)*a).mean(),
                halfblend_delta_first=(ab-a).mean())


def fixed_budget(ds, part, f, y, a, c):
    """Compare all seed assignments with exactly 3 neural evaluations per row."""
    rows = []
    import itertools
    for nc in range(4):
        for subset in itertools.combinations(range(3),nc):
            p = np.mean([c[s] if s in subset else a[s] for s in range(3)],axis=0)
            val = v8.task_metrics(y, p).mean(0)
            rows.append(dict(dataset=ds,part=part,fold=f,n_context=nc,seed_context=str(subset),
                             auroc=val[0],ap=val[1],brier=val[2]))
    return rows


def main(draws):
    OUT.mkdir(exist_ok=True)
    archive()
    records, pairs, budget, contrasts, groupsizes, seed_scores = [], [], [], [], [], []
    for ds in TASKS:
        context, atom = ('P1d','P1b') if ds == 'herg' else ('TRcnn','TRatoms')
        groups = v8.meta()[ds+'_group']
        top = pd.Series(groups).value_counts()
        for part in ['p2', 'p3']:
            boot = {}
            specs = [('C', 'A'), ('C_KD','A_KD'), ('C_KD','RF_final'), ('C','RF_final'),
                     ('RF_final','RF_cv'), ('RF_final+C','RF_final'), ('RF_final+C','C'),
                     ('RF_final+C','RF_final+A'), ('RF_final+C_KD','RF_final+C'),
                     ('half_C','half_A'), ('comp_C','comp_A'), ('ft_C','ft_A'),
                     ('ft_C','C'),('C_KD','C'),('RF_cv+C','RF_cv'),('RF_cv+C','C')]
            if ds=='tox21':
                specs += [('R_all','R_same'), ('A_all','A_same'), ('RA_all','RA_same'),
                          ('RA_same','RF_cv+A'),('RA_all','RF_cv+C'),('RA_all','R_all'),
                          ('RA_all','A_all'),('C_fixed','C'),('RF_cv+C_fixed','RF_cv+C')]
            requested = set(x for spec in specs for x in spec)
            for f in range(v8.NFOLDS[ds]):
                y, tr, ev = fold_data(ds, part, f)
                yev = y[ev]
                assert not set(groups[tr]) & set(groups[ev])
                signature = dict(dataset=ds,part=part,fold=f)
                counts = pd.Series(groups[ev]).value_counts()
                label = 'mixed'
                if ds == 'tox21':
                    label = {top.index[0]:'single_generic_ring',top.index[1]:'acyclic_or_missing'}.get(counts.index[0],'diverse')
                groupsizes.append(dict(**signature,kind=label,n=len(ev),n_groups=len(counts),
                                  largest=counts.iloc[0],largest_share=counts.iloc[0]/len(ev),
                                  min_pos=int((yev==1).sum(0).min()),
                                  min_positive_groups=min(len(np.unique(groups[ev][col==1])) for col in yev.T)))
                def load(arm):
                    return get_predictions(ds,part,f,arm)
                aa, cc = load('dist_A_hard'), load('dist_C_hard')
                budget.extend(fixed_budget(ds,part,f,yev,aa,cc))
                p = {'RF_cv':load('RF')[0], 'A':aa.mean(0),'C':cc.mean(0)}
                for key, arm in [('A_KD','dist_A_ens'),('C_KD','dist_C_ens'),
                                 ('ft_A','ft_joint_'+atom),('ft_C','ft_joint_'+context),
                                 ('half_C','ft_joint_half_'+context),('half_A','ft_joint_half_'+atom),
                                 ('comp_C','ft_joint_comp_'+context),('comp_A','ft_joint_comp_'+atom)]:
                    preds = load(arm)
                    p[key] = preds.mean(0)
                    for seed, pred in enumerate(preds):
                        val = v8.task_metrics(yev, pred).mean(0)
                        seed_scores.append(dict(**signature,arm=key,seed=seed,auroc=val[0],ap=val[1],brier=val[2]))
                for key, preds in [('A',aa),('C',cc)]:
                    for seed, pred in enumerate(preds):
                        val = v8.task_metrics(yev, pred).mean(0)
                        seed_scores.append(dict(**signature,arm=key,seed=seed,auroc=val[0],ap=val[1],brier=val[2]))
                with np.load(HERE / f'cache/RFfinal_{ds}_{part}_f{f}.npz') as z:
                    np.testing.assert_array_equal(z['row'],ev)
                    p['RF_final'] = z['p']
                if ds == 'tox21':
                    w = np.sqrt((y[tr]==0).sum(0)/(y[tr]==1).sum(0))
                    p['C_fixed'] = v8.undo_pos_weight(p['C'],w)
                    p['A_fixed'] = v8.undo_pos_weight(p['A'],w)
                    inn_r,inn_a = inner_teachers(ds,part,f,tr,ev,groups)
                    for name,ins,outs in [('R',[inn_r],[p['RF_cv']]),('A',[inn_a],[p['A']]),
                                          ('RA',[inn_r,inn_a],[p['RF_cv'],p['A']])]:
                        for cross in (False, True):
                            trial = name + ('_all' if cross else '_same')
                            p[trial] = second_level(y[tr],ins,outs,cross)
                for r in ['RF_cv','RF_final']:
                    for name in ['C','A','C_KD','half_C','comp_C'] + (['C_fixed'] if ds=='tox21' else []):
                        p[r+'+'+name] = .5*p[r] + .5*p[name]
                    p[r+'+AC'] = .5*p[r] + .25*p['A'] + .25*p['C']
                if draws:
                    weights = v8.scaffold_weights(groups[ev],draws,2718+f)
                for name, pred in p.items():
                    assert np.isfinite(pred).all() and pred.shape == yev.shape
                    vals = v8.task_metrics(yev,pred)
                    for task,val,truth in zip(TASKS[ds],vals,yev.T):
                        records.append(dict(**signature,kind=label,arm=name,task=task,
                                       n_label=int(np.isfinite(truth).sum()),pos=int((truth==1).sum()),
                                       auroc=val[0],ap=val[1],brier=val[2]))
                    if draws and name in requested:
                        boot.setdefault(name,[]).append(v8.weighted_auc(yev,pred,weights).mean(0))
                for first,second in [('RF_final','C'),('RF_cv','C'),('A','C'),('RF_final','C_KD')]:
                    for j,task in enumerate(TASKS[ds]):
                        pairs.append(dict(**signature,first=first,second=second,task=task,
                                     **pair_errors(yev[:,j],p[first][:,j],p[second][:,j])))
                print(ds,part,f,'done',flush=True)
            frame = pd.DataFrame([r for r in records if r['dataset']==ds and r['part']==part])
            tab = frame.pivot(index=['fold','task'],columns='arm',values='auroc')
            for name,other in specs:
                d = tab[name]-tab[other]
                vs = d.groupby(level='fold').mean()
                stats = {}
                if draws:
                    samples = np.mean(boot[name],0)-np.mean(boot[other],0)
                    good = samples[np.isfinite(samples)]
                    qlo,qhi = np.quantile(good,[.025,.975])
                    stats = dict(draws=draws,valid=len(good),lo=qlo,hi=qhi)
                contrasts.append(dict(dataset=ds,part=part,first=name,second=other,delta=d.mean(),
                                      fold_wins=int((vs>0).sum()),n_folds=len(vs),
                                      task_wins=int((d.groupby(level='task').mean()>0).sum()),**stats))
    def emit(data, filename):
        frame = pd.DataFrame(data)
        frame.to_csv(OUT/(filename+'.csv'),index=False,float_format='%.10g')
        return frame
    score = emit(records,'by_task_fold')
    summary = score.groupby(['dataset','part','arm'],as_index=False)[['auroc','ap','brier']].mean()
    # Independent recomputation agrees with the exact stored arm summaries, not just rounded tables.
    for ds in TASKS:
        for part in ('p2','p3'):
            published = pd.read_csv(V8/f'runs/{part}/report/{ds}_distill_arms.csv').set_index('spec')
            for k,ref in [('RF_cv','RF'),('C','dist_C_hard'),('A','dist_A_hard'),
                          ('C_KD','dist_C_ens'),('RF_cv+C','RF+dist_C_hard')]:
                r = summary[(summary.dataset==ds)&(summary.part==part)&(summary.arm==k)].iloc[0]
                assert abs(r.auroc-published.loc[ref,'auroc'])<1e-7 and abs(r.ap-published.loc[ref,'ap'])<1e-7
    emit(summary,'summary')
    emit(contrasts,'contrasts')
    emit(groupsizes,'fold_sizes')
    emit(pairs,'pair_errors')
    emit(budget,'fixed_budget')
    emit(seed_scores,'seeds')
    print(summary.pivot(index='arm', columns=['dataset','part'], values='auroc').round(5).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws',type=int,default=4000)
    main(parser.parse_args().draws)
