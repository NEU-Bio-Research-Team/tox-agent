"""Frozen real-encoder probes, independent from the symbolic WL probes.

No neural fine-tuning. Read actual v7 joint-s0 layer outputs on the original
training molecules only. The readouts are low-capacity logistic probes, not
substitutes for full downstream networks. Scaling is refitted on each train fold.
"""
from pathlib import Path
import os
import sys
import time
from collections import defaultdict
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
V8 = HERE.parent / 'smilesgnn-v8'
sys.path.insert(0,str(V8))
import s8paths
from batches import Pool, vocabulary
from network import Pretrain, tokens_for


def encoder():
    s8paths.verify_environment()
    src = s8paths.V7/'runs/full/joint_s0/last.pt'
    state = torch.load(src, map_location='cpu', weights_only=True)
    assert state['cfg']['vocab']==vocabulary() and state['cfg']['mode']=='joint'
    assert len(state['history'])==20
    net = Pretrain(len(vocabulary()),'joint')
    net.load_state_dict(state['model'],strict=True)
    return net.eval().requires_grad_(False)


def readout(z, valid):
    num = valid.sum(1,keepdim=True).float()
    total = (z*valid[:,:,None]).sum(1)
    return torch.cat([total/num,total/torch.sqrt(num),z.masked_fill(~valid[:,:,None],-torch.inf).amax(1)],1)


@torch.inference_mode()
def freeze(net, ds, meta):
    pool = Pool(ds + '_train')
    np.testing.assert_array_equal(pool.y.numpy(), meta[ds+'_y'])
    blocks = defaultdict(list)
    raw = []
    def save_layer(module,args,output):
        raw.append(output)
    handles = [m.register_forward_hook(save_layer) for m in net.graph.hu.batch_norms]
    try:
        for rows in torch.arange(pool.n).split(128):
            b = pool.batch(rows)
            valid = b['valid']
            raw.clear()
            g = net.graph(b)
            assert len(raw)==5
            for l,h in enumerate(raw):
                t = h.new_zeros((*valid.shape,h.shape[1]))
                t[valid] = torch.relu(h) if l<4 else h
                blocks['H'+str(l+1)].append(readout(t,valid))
            blocks['G'].append(readout(g,valid))
            atom, context = [], []
            for v in range(4):
                ids,pos,ring = tokens_for(b,torch.full_like(rows,v))
                atom.append(net.seq.emb(ids.gather(1,pos)))
                context.append(net.seq(ids,pos,ring)[0])
            a,c = torch.stack(atom).mean(0), torch.stack(context).mean(0)
            for key,z in [('A',a), ('C',c), ('GA',g*a), ('GC',g*c)]:
                blocks[key].append(readout(z,valid))
    finally:
        for h in handles:
            h.remove()
    return {k:torch.cat(v).numpy() for k,v in blocks.items()}


def eval_probes(ds, meta, blocks):
    y = meta[ds+'_y']
    mult = ('H1','H2','H3','H4','H5')
    plans = {'last':('H5',), 'multi':mult,
             'last+G':('H5','G'), 'multi+G':mult+('G',),
             'multi+G+atom':mult+('G','A','GA'), 'multi+G+context':mult+('G','C','GC')}
    result = []
    for part in ('p2','p3'):
        folds = meta[ds+'_'+part]
        for f in np.unique(folds):
            train,hold = np.flatnonzero(folds!=f),np.flatnonzero(folds==f)
            assert not set(meta[ds+'_group'][train]) & set(meta[ds+'_group'][hold])
            scaled = {}
            for key,x in blocks.items():
                scaler = StandardScaler().fit(x[train])
                scaled[key] = np.clip(scaler.transform(x),-5,5).astype(np.float64)
            for name,keys in plans.items():
                x = np.column_stack([scaled[k] for k in keys])
                x /= np.sqrt(x.shape[1])
                xt, xv = np.ascontiguousarray(x[train]),np.ascontiguousarray(x[hold])
                scores = []
                for label in y.T:
                    tr,valid = np.isfinite(label[train]),np.isfinite(label[hold])
                    lr = LogisticRegression(C=1.,solver='lbfgs',class_weight='balanced',max_iter=500,
                                            random_state=0,tol=1e-5)
                    lr.fit(xt[tr],label[train][tr].astype(int))
                    assert lr.n_iter_.max()<500
                    val = lr.decision_function(xv[valid])
                    scores.append([roc_auc_score(label[hold][valid],val),average_precision_score(label[hold][valid],val)])
                auc,ap = np.mean(scores,axis=0)
                result.append(dict(dataset=ds,part=part,fold=int(f),mode=name,dims=x.shape[1],auroc=auc,ap=ap))
            print(ds,part,'fold',f,flush=True)
    return result


def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    t0 = time.monotonic()
    model = encoder()
    meta = dict(np.load(V8/'inputs/analysis_meta.npz',allow_pickle=False))
    results = []
    for ds in ['herg','tox21']:
        blocks = freeze(model,ds,meta)
        print('encoded',ds,round(time.monotonic()-t0,1),flush=True)
        with threadpool_limits(limits=2, user_api='blas'):
            rows = eval_probes(ds,meta,blocks)
        print(pd.DataFrame(rows).groupby(['mode','part'])[['auroc','ap']].mean().round(6),flush=True)
        results.extend(rows)
    (HERE/'tables').mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(HERE/'tables/frozen_folds.csv',index=False,float_format='%.10g')


if __name__ == '__main__':
    main()
