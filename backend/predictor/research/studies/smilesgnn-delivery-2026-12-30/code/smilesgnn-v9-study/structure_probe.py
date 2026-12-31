"""Exact symbolic neighbourhood-count probes, not scores for a learned GNN.

Construct features from v7 train graphs only. Color IDs are a lossless encoding
of tuples, never a learned vocabulary. At each fit dimensions unseen on the
training fold are dropped. No test/validation inputs. No choice of C by score.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'tables'
DEPTH = 5


def graph_arrays(ds):
    d = ROOT / 'smilesgnn-v7/data'
    info = json.loads((d / (ds+'_train.json')).read_text())
    path = d / (ds+'_train.npz')
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == info['sha']
    split = ROOT / f'v3-cases-run/smilesgnn-v3-cases/data/splits/{ds}_train.csv'
    assert hashlib.sha256(split.read_bytes()).hexdigest() == info['inputs']['source']
    with np.load(path) as z:
        n, nodes, edges = z['n'].astype(int),z['nodes'],z['edges']
        valid = np.arange(nodes.shape[1])[None,:] < n[:,None]
        x = nodes[valid]
        ids = z['ids']
    adj = [[] for _ in range(len(x))]
    offset = 0
    for m, edgelist in zip(n, edges):
        for u,v,t,orient in edgelist.tolist():
            if u<0:
                break
            assert u<m and 0<=v<m
            adj[offset+u].append((offset+v,(t,orient)))
            adj[offset+v].append((offset+u,(t,orient)))
        offset += m
    assert offset == len(x)
    return n,x,adj,ids


def encode(it):
    table = {}
    return [table.setdefault(sym,len(table)) for sym in it]


def signature(i, ns, col, mode):
    if mode=='bag':
        return (tuple(sorted([col[i]]+[col[j] for j,_ in ns])),tuple(sorted(e for _,e in ns)))
    if mode=='root':
        return (col[i], tuple(sorted(col[j] for j,_ in ns)),tuple(sorted(e for _,e in ns)))
    return (col[i],tuple(sorted((e,col[j]) for j,e in ns)))


def aliases(ds, x, adj, ids):
    raw = encode(map(tuple,x[:,:2].tolist()))
    info = {'dataset':ds, 'atoms':len(x),'rows':len(ids),
            'unknown_canonical_rows':int((ids[:,0]==1).any(1).sum()),
            'unknown_any_rows':int((ids==1).any((1,2)).sum())}
    broad, fine = {}, {}
    marginal, paired = {}, {}
    for i, ns in enumerate(adj):
        k = signature(i,ns,raw,'bag')
        broad.setdefault(k,Counter())[raw[i]] += 1
        b = signature(i,ns,raw,'root')
        fine.setdefault(b,Counter())[signature(i,ns,raw,'paired')] += 1
        marginal.setdefault(raw[i],Counter())[tuple(x[i,2:].tolist())] += 1
        paired.setdefault(signature(i,ns,raw,'paired'),Counter())[tuple(x[i,2:].tolist())] += 1
    for name, bucket in [('center',broad),('bond_assignment',fine),('local_0',marginal),('local_1',paired)]:
        info[name+'_keys'] = len(bucket)
        info[name+'_ambiguous_keys'] = sum(len(v)>1 for v in bucket.values())
        info[name+'_affected_atoms'] = sum(sum(v.values()) for v in bucket.values() if len(v)>1)
        info[name+'_minority_atoms'] = sum(sum(v.values()) - max(v.values()) for v in bucket.values())
    return info


def matrix(n, colors):
    # Hellinger-normalized count vector per radius. Training and holdout rows
    # are transformed independently. Identical colors use the same coordinate.
    row = np.repeat(np.arange(len(n)), n)
    cols = np.asarray(colors,dtype=np.int32)
    values = np.ones(len(row),dtype=np.float64)
    a = sparse.csr_matrix((values,(row,cols)),shape=(len(n),max(colors)+1))
    a.sum_duplicates()
    a.data = np.sqrt(a.data / np.repeat(n,np.diff(a.indptr)))
    np.testing.assert_allclose(np.asarray(a.multiply(a).sum(1)).ravel(),1.0,atol=1e-8)
    return a


def probe(ds, mode, n, x, adj, meta):
    # 'bag' captures the marginal invariance of the sum of atom and bond
    # embeddings. It is an idealized symbolic comparison, not v7 replication.
    colors = encode(map(tuple,(x if mode=='rich' else x[:,:2]).tolist()))
    blocks = [matrix(n,colors)]
    for _ in range(DEPTH):
        colors = encode(signature(i,ns,colors,mode) for i,ns in enumerate(adj))
        blocks.append(matrix(n,colors))
    y = meta[ds+'_y']
    assert len(y)==len(n)
    plans = {'0-5':list(range(6))}
    if mode in ('bag','rich'):
        plans.update({'5':[5],'0-2':[0,1,2]})
    results = []
    for radii,ix in plans.items():
        X = sparse.hstack([blocks[i] for i in ix],format='csr')/np.sqrt(len(ix))
        for part in ('p2','p3'):
            fold = meta[ds+'_'+part]
            for f in np.unique(fold):
                tr,ev = np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
                seen = np.bincount(X[tr].indices,minlength=X.shape[1])>0
                Xt,Xe = X[tr][:,seen],X[ev][:,seen]
                avail = float(Xe.multiply(Xe).sum()/len(ev))
                auc, ap = [], []
                for task in y.T:
                    t,e = np.isfinite(task[tr]),np.isfinite(task[ev])
                    # Integer labels, same regularization for every variant.
                    lr = LogisticRegression(C=1.,solver='liblinear',class_weight='balanced',random_state=0,max_iter=500)
                    lr.fit(Xt[t],task[tr[t]].astype(int))
                    assert lr.n_iter_.max()<500
                    val = lr.decision_function(Xe[e])
                    auc.append(roc_auc_score(task[ev[e]],val))
                    ap.append(average_precision_score(task[ev[e]],val))
                results.append(dict(dataset=ds,mode=mode,radii=radii,part=part,fold=int(f),
                               train_dims=int(seen.sum()),mass_seen=avail,auroc=np.mean(auc),ap=np.mean(ap)))
    return results


def main():
    OUT.mkdir(exist_ok=True)
    meta = dict(np.load(ROOT/'smilesgnn-v8/inputs/analysis_meta.npz'))
    start = time.monotonic()
    results, diag = [], []
    for ds in ('herg','tox21'):
        n,x,adj,ids = graph_arrays(ds)
        diag.append(aliases(ds,x,adj,ids))
        print(diag[-1],flush=True)
        for mode in ['bag','root','paired','rich']:
            rows = probe(ds,mode,n,x,adj,meta)
            results.extend(rows)
            print(ds,mode,round(time.monotonic()-start,1),flush=True)
            print(pd.DataFrame(rows).groupby(['mode','radii','part'])[['auroc','ap','mass_seen']].mean().round(6),flush=True)
    pd.DataFrame(diag).to_csv(OUT/'atom_aliases.csv',index=False)
    pd.DataFrame(results).to_csv(OUT/'symbolic_folds.csv',index=False,float_format='%.10g')


if __name__ == '__main__':
    main()
