"""Offline integrity checks for the aggregate tables shipped with this study."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def table(name):
    return pd.read_csv(HERE/'tables'/(name+'.csv'))


def main():
    sessions,archive=table('session'),table('archive')
    assert len(sessions)==18 and len(archive)==290
    assert not archive.duplicated(['dataset','model']).any()
    assert (archive.rank_min<=archive.rank_max).all()
    assert (archive.groupby('dataset').size()==145).all()
    assert (archive[archive.precision=='v8-table'].groupby('dataset').size()==6).all()
    assert (archive[archive.rank_min==1].groupby('dataset').size()==1).all()
    assert (sessions[sessions.rank_display==1].groupby('dataset').size()==1).all()
    print('Frozen descriptive records:',len(archive),'| final session:',len(sessions))
    summary=table('summary').set_index(['dataset','part','arm']).sort_index()
    macro=table('by_task_fold').groupby(['dataset','part','arm'])[['auroc','ap','brier']].mean().sort_index()
    assert summary.index.equals(macro.index)
    np.testing.assert_allclose(summary,macro,atol=2e-8)
    checks=table('contrasts')
    for r in checks.itertuples():
        first=summary.loc[(r.dataset,r.part,r.first),'auroc']
        second=summary.loc[(r.dataset,r.part,r.second),'auroc']
        assert abs(first-second-r.delta)<2e-8
        assert r.draws==4000 and 0<r.valid<=r.draws and r.lo<=r.hi
    print('Internal means:',len(summary),'| paired differences:',len(checks))
    pair=table('pair_errors')
    np.testing.assert_allclose(pair.gain_from_second-pair.loss_vs_first,pair.halfblend_delta_first,atol=2e-8)
    dist=table('pair_by_distance').groupby(['dataset','part','fold','task']).share.sum()
    np.testing.assert_allclose(dist,1,atol=1e-8)
    fixed=table('fixed_budget')
    for n,arm in [(0,'A'),(3,'C')]:
        mean=fixed[fixed.n_context==n].groupby(['dataset','part']).auroc.mean()
        np.testing.assert_allclose(mean,summary.xs(arm,level='arm').auroc,atol=1e-7)
    for row in table('correction').query("arm=='C'").itertuples():
        assert row.delta==0 and row.d_ap==0
        d=summary.loc[('tox21',row.part,'C_fixed'),'brier']-summary.loc[('tox21',row.part,'C'),'brier']
        assert abs(row.d_brier-d)<1e-8
    folds=table('fold_sizes')
    assert len(folds)==16
    assert set(folds.groupby(['dataset','part']).n.sum())=={6258,9411}
    frozen=table('frozen_folds')
    assert len(frozen)==96
    matched=table('matched_folds')
    assert len(matched)==80 and (matched.dims==1092).all()
    np.testing.assert_allclose(matched.auroc-matched.last_auroc,matched.delta,atol=2e-8)
    avg=matched.groupby(['dataset','part','fold']).delta.mean()
    print('Dimension-matched probe, positive mean contrasts:',int((avg>0).sum()),'/',len(avg))
    print(matched.groupby(['dataset','part'])[['last_auroc','auroc','delta','delta_ap']].mean().round(6))
    assert len(table('symbolic_folds'))==128
    print('All aggregate consistency checks passed.')


if __name__=='__main__':
    main()
