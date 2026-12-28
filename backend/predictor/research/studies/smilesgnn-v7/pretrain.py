"""Fixed-budget joint SMILES/graph pretraining. Atomic, resumable epoch checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch

from batches import DEVICE, Pool, vocabulary
from corpus import DATA, HERE, V3, sha, verify
from features import check
from network import PRE, Pretrain

RUNS = HERE/'runs'


def signature():
    return {f.name:sha(f) for f in [HERE/'network.py', HERE/'batches.py', Path(__file__),
                                    V3/'vendor/pretrained_gnn.py', HERE.parent/'smilesgnn-v6/model.py']}


def checkpoint_path(root, mode, seed, smoke):
    return root/('smoke' if smoke else 'full')/f'{mode}_s{seed}'/'last.pt'


def save(state,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def backward(z,model,initial):
    z.backward()
    if initial:
        dead = [n for n,p in model.named_parameters()
                if p.requires_grad and (p.grad is None or p.grad.abs().sum()==0)]
        if dead:
            raise RuntimeError(f'No gradient: {dead}')
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)


def run(args,pool,mode):
    path = checkpoint_path(args.root,mode,args.seed,args.smoke)
    cfg = dict(mode=mode,seed=args.seed,epochs=args.epochs,batch=args.batch,lr=args.lr,
               smoke=args.smoke,code=signature(),vocab=vocabulary(),cache=check('zinc'),
               torch=str(torch.__version__),device=DEVICE.type)
    torch.manual_seed(args.seed)
    model = Pretrain(len(cfg['vocab']),mode).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.005,fused=DEVICE.type=='cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=args.lr/10)
    history = []
    if path.exists():
        if not args.resume:
            raise FileExistsError(f'{path} exists, use --resume or a new --root')
        saved = torch.load(path,weights_only=True,map_location='cpu')
        if cfg!=saved['cfg']:
            raise RuntimeError('Incompatible pretraining setup. Use a different --root.')
        model.load_state_dict(saved['model'],strict=True)
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['cpu_rng'])
        if DEVICE.type=='cuda':
            torch.cuda.set_rng_state(saved['gpu_rng'])
        history = saved['history']
        print('Resuming',mode,'after epoch',len(history),flush=True)
    count = min(pool.n, 3*args.batch) if args.smoke else pool.n
    for ep in range(len(history)+1,(args.until or args.epochs)+1):
        start = time.perf_counter()
        totals = {}
        # Identical order in all ablations for the same seed and epoch.
        rng = torch.Generator(device=DEVICE).manual_seed(args.seed+ep)
        rows = torch.randperm(pool.n,device=DEVICE,generator=rng)[:count]
        model.train()
        for j,ix in enumerate(rows.tensor_split(math.ceil(count/args.batch))):
            b = pool.batch(ix)
            opt.zero_grad(set_to_none=True)
            loss,terms = model(b)
            backward(loss,model,j==0 and ep==1)
            opt.step()
            for k,v in dict(terms,loss=loss).items():
                totals[k] = totals.get(k,0)+v.detach()*len(ix)
        record = {k:float(v/count) for k,v in totals.items()}
        if not all(math.isfinite(v) for v in record.values()):
            raise ValueError('Nonfinite objective')
        record.update(epoch=ep,rows=count,lr=opt.param_groups[0]['lr'],
                      seconds=round(time.perf_counter()-start,2))
        schedule.step()
        history.append(record)
        save(dict(cfg=cfg,model=model.state_dict(),history=history,optimizer=opt.state_dict(),
                  scheduler=schedule.state_dict(),cpu_rng=torch.get_rng_state(),
                  gpu_rng=torch.cuda.get_rng_state() if DEVICE.type=='cuda' else None),path)
        path.with_name('history.json').write_text(json.dumps(history,indent=1)+'\n')
        print(mode,record,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes',nargs='+',choices=PRE,default=['joint'])
    p.add_argument('--root',type=Path,default=RUNS)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--epochs',type=int)
    p.add_argument('--until',type=int,help='Stop after this epoch without changing the schedule')
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--smoke',action='store_true',help='Only three batches per epoch')
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if a.epochs is None:
        a.epochs = 2 if a.smoke else 20
    if a.epochs<1 or a.batch<2 or a.lr<=0 or (a.until is not None and not 1<=a.until<=a.epochs):
        p.error('Invalid training budget')
    verify()
    torch.set_float32_matmul_precision('high')
    pool = Pool('zinc')
    print('ZINC',pool.n,'device',DEVICE,'smoke',a.smoke,flush=True)
    for mode in a.modes:
        run(a,pool,mode)


if __name__=='__main__':
    main()
