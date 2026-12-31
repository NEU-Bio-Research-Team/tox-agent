"""Optional train-only v9 pilot. Prints a plan by default. No test reader.

Run explicitly with --run to produce OOF predictions; --smoke instead checks
one tiny fit per arm/dataset and writes nothing. Long fits are never automatic.
Use --part p2 for screening. Both partitions have already been used in v8.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from v9_model import V9, V8, flags_for
from batches import DEVICE, Pool, vocabulary
from network import Pretrain
import s8paths as paths
from s8recipe import fit_net, save_prediction, to_rows
import report

HERE = Path(__file__).resolve().parent


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group()
    action.add_argument('--run',action='store_true',help='train the declared CV arms and store predictions')
    action.add_argument('--smoke',action='store_true',help='tiny training-loop check with no saved outputs')
    p.add_argument('--part',choices=['p2','p3'],default='p2')
    p.add_argument('--datasets',nargs='+',choices=['herg','tox21'],default=['herg','tox21'])
    p.add_argument('--arms',nargs='+',default=['B','L','M'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--bootstrap',type=int,default=4000)
    args=p.parse_args()
    args.seeds=sorted(set(args.seeds))
    if min(args.seeds)<0 or args.bootstrap<0:
        p.error('Seeds and bootstrap count must be nonnegative.')
    if len({flags_for(a) for a in args.arms})!=len(args.arms):
        p.error('Repeated or order-equivalent arms.')
    return args


def manifest(args):
    paths.verify_environment()
    deps=[HERE/'v9_model.py',Path(__file__),V8/'s8recipe.py',V8/'s8paths.py',V8/'report.py',
          V8/'inputs/analysis_meta.npz',V8/'inputs/expected_hashes.json',
          V8/f'inputs/partition{args.part[-1]}_folds.csv',V8/f'inputs/partition{args.part[-1]}_protocol.json']
    return {'version':1,'partition':args.part,'seeds':args.seeds,'arms':args.arms,'datasets':args.datasets,
            'pretrain':'joint_s0','tmax':32,'epochs':paths.EPOCHS,'objective':paths.LOSS_KIND,
            'batch':128,'bootstrap':args.bootstrap,'torch':str(torch.__version__),'device':str(DEVICE),
            'hashes':{p.name:paths.sha(p) for p in deps}}


def folds_for(ds,part):
    ids=report.meta()[ds+'_'+part]
    groups=report.meta()[ds+'_group']
    labels=report.meta()[ds+'_y']
    protocol=json.loads((V8/f'inputs/partition{part[-1]}_protocol.json').read_text())
    tr_path=paths.V3/f'data/splits/{ds}_train.csv'
    assert paths.sha(tr_path)==protocol['datasets'][ds]['train_sha']
    split_file=V8/f'inputs/partition{part[-1]}_folds.csv'
    assert paths.sha(split_file)==protocol['folds_sha']
    import pandas as pd
    check=pd.read_csv(split_file)
    check=check[check.dataset==ds]
    np.testing.assert_array_equal(check.row,np.arange(len(ids)))
    np.testing.assert_array_equal(check.fold,ids)
    for f in range(report.NFOLDS[ds]):
        tr,ev=np.flatnonzero(ids!=f),np.flatnonzero(ids==f)
        assert not set(groups[tr]) & set(groups[ev])
        for ix in (tr,ev):
            assert (np.sum(labels[ix]==0,axis=0)>0).all() and (np.sum(labels[ix]==1,axis=0)>0).all()
        yield f,tr,ev


def checkpoint():
    state=torch.load(paths.V7/'runs/full/joint_s0/last.pt',map_location='cpu',weights_only=True)
    assert state['cfg']['vocab']==vocabulary() and state['cfg']['mode']=='joint' and len(state['history'])==20
    src=Pretrain(len(vocabulary()),'joint')
    src.load_state_dict(state['model'],strict=True)
    return src


def name(arm):
    return 'v9_'+arm.replace('+','_')


def main():
    args=parse()
    spec=manifest(args)
    cfg=json.dumps(spec,sort_keys=True,indent=2)
    key=hashlib.sha256(cfg.encode()).hexdigest()
    out=HERE/'pilot'/key[:16]
    combos=[(ds, list(folds_for(ds,args.part))) for ds in args.datasets]
    total=sum(len(folds) for _,folds in combos)*len(args.arms)*len(args.seeds)
    print('train only:',args.part,args.datasets,'arms',args.arms,'seeds',args.seeds,'full fits:',total)
    if not args.run and not args.smoke:
        print('Plan only. To start, use --run. To check one small batch per arm, use --smoke.')
        return
    if args.run:
        out.mkdir(parents=True,exist_ok=True)
        marker=out/'config.json'
        if marker.exists():
            if marker.read_text()!=cfg:
                raise FileExistsError('Output configuration mismatch.')
        else:
            with marker.open('x') as w:
                w.write(cfg)
        print('Saving predictions, not model weights:',out)
    torch.set_float32_matmul_precision('high')
    src=checkpoint()
    for ds,folds in combos:
        pool=Pool(ds+'_train')
        y=report.meta()[ds+'_y']
        np.testing.assert_array_equal(pool.y.cpu().numpy(),y)
        for f,tr,ev in folds[:1] if args.smoke else folds:
            if args.smoke:
                cover=[tr[np.flatnonzero(labels==c)[0]] for labels in y[tr].T for c in [0,1]]
                tr,ev=np.unique(np.r_[tr[:100],cover]),ev[:16]
                assert not np.intersect1d(tr,ev).size
            for seed in args.seeds[:1] if args.smoke else args.seeds:
                for arm in args.arms:
                    path=out/f'{ds}_{name(arm)}_f{f}_s{seed}.npz'
                    if args.run and path.exists():
                        with np.load(path) as z:
                            assert z['tag'].item()==key
                            np.testing.assert_array_equal(z['row'],ev)
                            assert z['p'].shape==y[ev].shape and np.isfinite(z['p']).all()
                        continue
                    probs,losses=fit_net(pool,to_rows(tr),to_rows(ev),src=src,case=arm,build=V9,
                                         seed=seed,kind=paths.LOSS_KIND[ds],tmax=32,
                                         epochs=1 if args.smoke else paths.EPOCHS[ds])
                    assert np.isfinite(probs).all() and np.isfinite(losses).all()
                    if args.run:
                        save_prediction(path,ev,probs,losses=losses,tag=key)
                    print(ds,f,arm,seed,'OK',flush=True)
        if args.run:
            cache=report.Cache(out,args.part)
            names=[name(arm) for arm in args.arms]
            for tag in names:
                assert cache.seed_list(ds,[(tag,1)])==args.seeds
                for fold in range(report.NFOLDS[ds]):
                    assert len(report.arm_files(out,ds,tag,fold,args.part))==len(args.seeds)
            summary=report.arm_summary(cache,ds,names)
            summary.to_csv(out/(ds+'_arms.csv'),index=False)
            print(summary.to_string(index=False))
            pairs=[('M','B'),('M','L'),('M+E','M'),('M+C','M'),('M+C','M+A'),
                   ('M+C','M+F'),('M+E+C','M+E'),('M+E+C','M+E+A'),('M+E+C','M+E+F')]
            computed=[]
            for a,b in pairs:
                if a in args.arms and b in args.arms:
                    delta=report.describe(cache,ds,[(name(a),1.),(name(b),-1.)],args.bootstrap)
                    computed.append(delta)
                    print(delta)
            if computed:
                import pandas as pd
                pd.DataFrame(computed).to_csv(out/(ds+'_comparisons.csv'),index=False)
    if args.smoke:
        print('Smoke completed. Scores deliberately omitted.')


if __name__=='__main__':
    main()
