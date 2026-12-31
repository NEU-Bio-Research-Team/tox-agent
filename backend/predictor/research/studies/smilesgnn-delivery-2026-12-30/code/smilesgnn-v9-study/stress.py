"""Train-only structural stress tests and odds correction sensitivity.

Uses the existing label-free bit fingerprints of standardized parents to match
the historical nearest-parent analysis. Only training rows are selected. The
single failed parent is omitted from similarity slices, never overall AUROC.
"""
import numpy as np
import pandas as pd
from diagnostics import v8, HERE, ROOT, OUT, TASKS, get_predictions, fold_data, auc_ap
from threadpoolctl import threadpool_limits


def fingerprints(ds):
    bundle = ROOT / 'v3-cases-run/smilesgnn-v3-cases'
    audit = bundle / 'analysis'
    df = pd.read_csv(audit/'mols.csv',usecols=['dataset','split'])
    ids = df[(df.dataset==ds) & (df.split=='train')].index.to_numpy()
    numeric_rows = set(ids+1)
    sub = pd.read_csv(audit/'mols.csv', usecols=['smiles','parent','heavy','scaffold_generic'],
                      skiprows=lambda i: i!=0 and i not in numeric_rows)
    tr = pd.read_csv(bundle/f'data/splits/{ds}_train.csv',usecols=['smiles'])
    np.testing.assert_array_equal(tr.smiles, sub.smiles)
    np.testing.assert_array_equal(v8.meta()[ds+'_group'],sub.scaffold_generic.fillna('__acyclic__'))
    with np.load(audit/'features_cache.npz') as z:
        idx = pd.Index(z['idx']).get_indexer(ids)
        valid = idx>=0
        np.testing.assert_array_equal(valid,sub.parent.notna())
    with np.load(audit/'features_extra.npz') as ze:
        x = ze['bits'][idx].astype(np.float32)
    x[~valid]=0
    return x,valid,sub.heavy.to_numpy(),sub.parent.fillna(sub.smiles).to_numpy()


def similarity(x,tr,ev,valid):
    tr = tr[valid[tr]]
    counts = x.sum(axis=1)
    blocks = []
    for start in range(0,len(ev),512):
        idx = ev[start:start+512]
        inter = x[idx] @ x[tr].T
        val = inter / np.maximum(counts[idx,None] + counts[None,tr] - inter,1)
        blocks.append(val.max(1))
    sim = np.concatenate(blocks)
    sim[~valid[ev]]=np.nan
    return sim


def main(draws=4000):
    OUT.mkdir(exist_ok=True)
    stats, contrasts, stratified, attr = [], [], [], []
    for ds in TASKS:
        x,valid,heavy,parent = fingerprints(ds)
        groups = v8.meta()[ds+'_group']
        for part in ('p2','p3'):
            out = np.full(len(x),np.nan,np.float32)
            samples, metrics = {}, {}
            for f in range(v8.NFOLDS[ds]):
                y,tr,ev=fold_data(ds,part,f)
                assert not set(parent[tr]).intersection(parent[ev])
                sim = similarity(x,tr,ev,valid)
                out[ev] = sim
                with np.load(HERE/f'cache/RFfinal_{ds}_{part}_f{f}.npz') as z:
                    np.testing.assert_array_equal(z['row'],ev)
                    r = z['p']
                def read(arm):
                    return get_predictions(ds,part,f,arm).mean(0)
                p={'RFfinal':r, 'C':read('dist_C_hard'),'A':read('dist_A_hard'),
                   'KD':read('dist_C_ens'),'ftC':read('ft_joint_'+('TRcnn' if ds=='tox21' else 'P1d'))}
                p['RFfinal+C']=(r+p['C'])/2
                p['RFfinal+ftC']=(r+p['ftC'])/2
                if ds=='tox21':
                    w=v8.pos_weight(ds,part,f)
                    weights = v8.scaffold_weights(groups[ev],draws,2718+f)
                    for key in ['C','ftC']:
                        fixed=v8.undo_pos_weight(p[key],w)
                        p['RFfinal+'+key+'_fixed']=(r+fixed)/2
                        for title,zz in [(key,fixed),('blend_'+key,p['RFfinal+'+key+'_fixed'])]:
                            ref=p[key] if title==key else p['RFfinal+'+key]
                            change=v8.task_metrics(y[ev],zz)-v8.task_metrics(y[ev],ref)
                            if title==key:
                                assert np.allclose(change[:,:2],0,atol=1e-7)
                            metrics.setdefault(title,[]).append(change)
                            if title!=key:
                                delta=v8.weighted_auc(y[ev],zz,weights)-v8.weighted_auc(y[ev],ref,weights)
                                samples.setdefault(title,[]).append(delta.mean(0))
                slices={'far':sim<.4,'not_far':sim>=.4,'similar':sim>=.7,'mid':(sim>=.4)&(sim<.7)}
                if ds=='tox21':
                    slices.update({'heavy_lt20':heavy[ev]<20,'heavy_ge20':heavy[ev]>=20})
                for label,mask in slices.items():
                    for j, task in enumerate(TASKS[ds]):
                        keep = mask & np.isfinite(y[ev,j])
                        target = y[ev,j][keep]
                        line=dict(dataset=ds,part=part,fold=f,task=task,bin=label,n=len(target),pos=int(target.sum()))
                        for name, values in p.items():
                            auc,ap = (auc_ap(target,values[keep,j]) if 0<target.sum()<len(target) else (np.nan,np.nan))
                            line[name]=auc
                            line[name+'_ap']=ap
                        stratified.append(line)
                for j, task in enumerate(TASKS[ds]):
                    m = np.isfinite(y[ev,j]) & np.isfinite(sim)
                    y0 = y[ev,j][m]
                    is_far = sim[m]<.4
                    flags = is_far[y0==1,None].astype(int)+is_far[None,y0==0].astype(int)
                    for label in (0,1,2):
                        indicator = flags==label
                        line=dict(dataset=ds,part=part,fold=f,task=task,n_far=label,share=indicator.mean())
                        for name in ['RFfinal','A','C','KD','RFfinal+C']:
                            val=p[name][m,j]
                            credit = .5+.5*np.sign(val[y0==1,None]-val[None,y0==0])
                            line[name]=np.mean(credit*indicator)
                        attr.append(line)
            np.testing.assert_array_equal(np.isfinite(out),valid)
            stats.append(dict(dataset=ds,part=part,n_valid=int(valid.sum()),n_excluded=int((~valid).sum()),
                              median=float(np.nanmedian(out)),far=np.mean(out[valid]<.4),similar=np.mean(out[valid]>=.7)))
            for name, rows in metrics.items():
                mat=np.array(rows)
                res=dict(dataset=ds,part=part,arm=name,delta=mat[:,:,0].mean(),
                         fold_wins=(mat[:,:,0].mean(1)>0).sum(),task_wins=(mat[:,:,0].mean(0)>0).sum(),
                         d_ap=mat[:,:,1].mean(),d_brier=mat[:,:,2].mean())
                if name in samples:
                    deltas=np.mean(samples[name],0)
                    good=deltas[np.isfinite(deltas)]
                    lo,hi=np.quantile(good,[.025,.975])
                    res.update(draws=draws,valid=len(good),lo=lo,hi=hi)
                contrasts.append(res)
            print(stats[-1],flush=True)
    for name,rows in [('similarity',stats),('slices',stratified),('correction',contrasts),('pair_by_distance',attr)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    print(pd.DataFrame(contrasts).round(6).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
