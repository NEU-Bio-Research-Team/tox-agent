"""Post-hoc dimension-matched sensitivity check for frozen_probe.py.

H5 plus G has 1,092 columns. Each multi-depth probe also has exactly 1,092:
60 channels x 5 layers x 3 pooling statistics, plus the same 192 G columns.
Use 5 fixed disjoint slices. Average *metrics*, not predictions, across slices.
The five slices are correlated sensitivity analyses, not independent trials.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from frozen_probe import freeze,encoder,V8,HERE

OUT = HERE / 'tables'


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model=encoder()
    meta=dict(np.load(V8/'inputs/analysis_meta.npz'))
    original=pd.read_csv(OUT/'frozen_folds.csv')
    original=original[original['mode']=='last+G'].set_index(['dataset','part','fold'])
    rows=[]
    t0=time.monotonic()
    rng=np.random.default_rng(20261230)
    subsets=[rng.permutation(300).reshape(5,60) for _ in range(5)]
    assert all(np.array_equal(np.sort(a.ravel()),np.arange(300)) for a in subsets)
    for ds in ['herg','tox21']:
        blocks=freeze(model,ds,meta)
        y=meta[ds+'_y']
        plans=[]
        for k in range(5):
            channels=[blocks[f'H{i+1}'].reshape(len(y),3,300)[:,:,a[k]].reshape(len(y),180)
                      for i,a in enumerate(subsets)]
            plans.append(np.column_stack(channels+[blocks['G']]))
        assert all(x.shape==(len(y),1092) for x in plans)
        with threadpool_limits(limits=2,user_api='blas'):
            for part in ['p2','p3']:
                fold=meta[ds+'_'+part]
                for f in np.unique(fold):
                    tr,ev=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
                    ref=original.loc[(ds,part,f)]
                    assert ref.dims==1092
                    for k,plan in enumerate(plans):
                        scaler=StandardScaler().fit(plan[tr])
                        x=np.clip(scaler.transform(plan),-5,5).astype(np.float64)/np.sqrt(1092)
                        xt,xv=np.ascontiguousarray(x[tr]),np.ascontiguousarray(x[ev])
                        scores=[]
                        for col in y.T:
                            t,e=np.isfinite(col[tr]),np.isfinite(col[ev])
                            lr=LogisticRegression(C=1.,solver='lbfgs',class_weight='balanced',
                                                  max_iter=500,random_state=0,tol=1e-5)
                            lr.fit(xt[t],col[tr][t].astype(int))
                            assert lr.n_iter_.max()<500
                            score=lr.decision_function(xv[e])
                            scores.append([roc_auc_score(col[ev][e],score),average_precision_score(col[ev][e],score)])
                        auc,ap=np.mean(scores,axis=0)
                        rows.append(dict(dataset=ds,part=part,fold=f,slice=k,dims=x.shape[1],
                                         auroc=auc,ap=ap,last_auroc=ref.auroc,last_ap=ref.ap,
                                         delta=auc-ref.auroc,delta_ap=ap-ref.ap))
                    print(ds,part,f,round(time.monotonic()-t0,1),flush=True)
    r=pd.DataFrame(rows)
    assert len(r)==80
    r.to_csv(OUT/'matched_folds.csv',index=False,float_format='%.10g')
    print(r.groupby(['dataset','part'])[['auroc','last_auroc','delta','ap','last_ap','delta_ap']].mean().round(6))
    print(r.groupby(['dataset','part','slice']).delta.mean().round(6))


if __name__=='__main__':
    main()
