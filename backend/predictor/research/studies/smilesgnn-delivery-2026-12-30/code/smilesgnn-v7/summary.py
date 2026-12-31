"""Separate smoke integrity checks from full AUROC reporting."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from corpus import SPLITS
from network import PRE
from pretrain import RUNS, checkpoint_path
from crossval import FOLDS
from screen import task_auc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RUNS)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    base = args.root/('smoke' if args.smoke else 'full')
    runs = defaultdict(dict)
    for path in sorted((base/'downstream').glob('*.pt')):
        state = torch.load(path,weights_only=True,map_location='cpu')
        cfg = state['cfg']
        assert cfg['smoke']==args.smoke
        key = tuple(cfg[k] for k in ('dataset','init','pre_seed','case','split'))
        if cfg['split']!='val':
            assert set(state['train_rows'].tolist()).isdisjoint(state['rows'].tolist())
        assert torch.isfinite(state['p']).all() and np.isfinite(state['train_loss']).all()
        if args.smoke:
            assert state['auroc'] is None
        runs[key][cfg['seed']] = (state['rows'].numpy(),state['p'].numpy())
    if args.smoke:
        for mode in PRE:
            s = torch.load(checkpoint_path(args.root,mode,0,True),weights_only=True,map_location='cpu')
            assert s['cfg']['smoke'] and len(s['history'])==s['cfg']['epochs']
        assert len(runs)==40
        print('Smoke verified: six pretraining modes and 40 downstream checks. No AUROC reported.')
        return
    results = []
    for (ds,init,ps,case,split),runs_by_seed in sorted(runs.items()):
        seeds = sorted(runs_by_seed)
        if seeds!=[0,1,2]:
            raise ValueError('This summary requires all three screening seeds.')
        ix = runs_by_seed[0][0]
        assert all(np.array_equal(i,ix) for i,_ in runs_by_seed.values())
        name = 'val' if split=='val' else 'train'
        y = pd.read_csv(SPLITS/f'{ds}_{name}.csv').iloc[:,1:].values[ix]
        pred = np.stack([runs_by_seed[i][1] for i in seeds])
        mean = np.mean([task_auc(y,q).mean() for q in pred])
        ensemble = task_auc(y,pred.mean(0)).mean()
        assert np.isfinite([mean,ensemble]).all()
        results.append(dict(dataset=ds,init=init,pre_seed=ps,case=case,split=split,n=len(ix),
                            single=mean,ensemble=ensemble))
    if not results:
        raise ValueError('No full downstream runs.')
    df = pd.DataFrame(results)
    df.to_csv(base/'scores.csv',index=False)
    cv = df[df.split!='val']
    fields = ['dataset','init','pre_seed','case']
    for key,sub in cv.groupby(fields):
        assert set(sub.split)=={f'f{i}' for i in range(FOLDS[key[0]])}
    if len(cv):
        avg = cv.groupby(fields)[['single','ensemble']].mean()
        avg.to_csv(base/'cv_mean.csv')
        print(avg)
    print(df[df.split=='val'].to_string(index=False))


if __name__=='__main__':
    main()
