"""P1 controls and downstream use of P2 checkpoints. Fixed epochs, no test reader."""
import argparse
import math
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from batches import DEVICE, Pool, vocabulary
from corpus import sha, verify
from features import check
from network import CASES, HU, PRE, Predictor, Pretrain
from pretrain import RUNS, backward, checkpoint_path, save, signature
from crossval import FOLDS, frame, folds
from screen import loss, task_auc


def pretrained(a):
    if a.init=='random':
        return None, None
    if a.init=='hu':
        return torch.load(HU,map_location='cpu',weights_only=True)['backbone'],sha(HU)
    path = checkpoint_path(a.root,a.init,a.pre_seed,a.smoke)
    state = torch.load(path,map_location='cpu',weights_only=True)
    cfg = state['cfg']
    if (cfg['smoke']!=a.smoke or cfg['seed']!=a.pre_seed or cfg['mode']!=a.init or
            cfg['code']!=signature() or cfg['cache']!=check('zinc') or cfg['vocab']!=vocabulary() or
            len(state['history'])!=cfg['epochs']):
        raise RuntimeError('Checkpoint is incomplete or incompatible with the requested run')
    source = Pretrain(len(cfg['vocab']),a.init)
    source.load_state_dict(state['model'],strict=True)
    return source,sha(path)


def transfer(model,source,init):
    loaded = []
    if init=='hu':
        if hasattr(model,'graph'):
            model.graph.hu.load_state_dict(source,strict=True)
            model.graph.hu.requires_grad_(False)
            loaded.append('hu-frozen')
    elif source is not None:
        for name in ('graph','seq'):
            if hasattr(source,name) and hasattr(model,name):
                getattr(model,name).load_state_dict(getattr(source,name).state_dict(),strict=True)
                loaded.append(name)
        if hasattr(source,'seq') and hasattr(model,'emb'):
            model.emb.load_state_dict(source.seq.emb.state_dict(),strict=True)
            loaded.append('atom-embedding')
        if not loaded:
            raise ValueError('No pretrained branch applicable to this control')
    return loaded


@torch.no_grad()
def predict(net,pool,rows,batch):
    net.eval()
    parts = []
    prev = torch.are_deterministic_algorithms_enabled()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('highest')
        for ix in rows.split(batch):
            b = pool.batch(ix)
            parts.append(net(b,torch.zeros_like(ix)).sigmoid())
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(prev)
    p = torch.cat(parts).cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite prediction')
    return p


def train(a,ds,case,seed,split,tr,va,train_ix,val_ix,src,digest):
    path = (a.root/('smoke' if a.smoke else 'full')/'downstream'/
            f'{a.init}_p{a.pre_seed}_{case}_{ds}_{split}_s{seed}.pt')
    if a.smoke:
        train_ix,val_ix = train_ix[:a.batch*2], val_ix[:a.batch]
    cfg = dict(init=a.init,pre_seed=a.pre_seed,pretrained_sha=digest,dataset=ds,split=split,
               case=case,seed=seed,epochs=a.epochs,batch=a.batch,smoke=a.smoke,code=signature(),
               script=sha(__file__),vocab=vocabulary(),tasks=tr.tasks,train=check(ds+'_train'),
               val=check(ds+'_val') if split=='val' else None)
    if path.exists():
        if a.resume:
            old = torch.load(path,map_location='cpu',weights_only=True)
            if (old['cfg']==cfg and torch.equal(old['rows'],val_ix.cpu()) and
                    torch.equal(old['train_rows'],train_ix.cpu())):
                return
        raise FileExistsError(f'Existing run {path}. Choose a fresh --root or --resume for identical runs.')
    torch.manual_seed(seed)
    net = Predictor(len(cfg['vocab']),len(tr.tasks),case)
    loaded = transfer(net,src,a.init)
    net.to(DEVICE)
    hu = [p for n,p in net.named_parameters() if p.requires_grad and n.startswith('graph.hu.')]
    rest = [p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('graph.hu.')]
    groups = [{'params':rest,'lr':.001}]
    if hu:
        groups.append({'params':hu,'lr':.0003})
    opt = torch.optim.AdamW(groups,weight_decay=.005,fused=DEVICE.type=='cuda')
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,32,eta_min=.0001)
    losses = []
    for ep in range(a.epochs):
        net.train()
        if 'hu-frozen' in loaded:
            net.graph.hu.eval()
        rng = torch.Generator(device=DEVICE).manual_seed(seed+ep)
        order = train_ix[torch.randperm(len(train_ix),device=DEVICE,generator=rng)]
        total = torch.zeros((),device=DEVICE)
        for j,ix in enumerate(order.tensor_split(math.ceil(len(order)/a.batch))):
            b = tr.batch(ix)
            view = (torch.zeros_like(ix) if case in ('P1a','P1c') else
                    torch.randint(4,(len(ix),),generator=rng,device=DEVICE))
            opt.zero_grad(set_to_none=True)
            z = net(b,view)
            err = loss(z,b['y'])
            backward(err,net,ep==0 and j==0)
            opt.step()
            total += err.detach()*len(ix)
        losses.append(float(total/len(order)))
        lr.step()
    p = predict(net,va,val_ix,a.batch)
    score = None if a.smoke else float(task_auc(va.y[val_ix].cpu().numpy(),p).mean())
    if score is not None and not math.isfinite(score):
        raise ValueError('Undefined AUROC')
    pending = path.with_suffix('.pending')
    save(dict(cfg=cfg,loaded=loaded,model=net.state_dict(),train_loss=losses,
              train_rows=train_ix.cpu(),rows=val_ix.cpu(),p=torch.from_numpy(p),auroc=score),pending)
    restored = torch.load(pending,map_location='cpu',weights_only=True)
    check_net = Predictor(len(cfg['vocab']),len(tr.tasks),case)
    check_net.load_state_dict(restored['model'],strict=True)
    check_net.to(DEVICE)
    np.testing.assert_array_equal(p,predict(check_net,va,val_ix,a.batch))
    pending.replace(path)
    print(path.name,'loaded',loaded,'strict reload OK, n =',len(p),'AUROC',score,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=RUNS)
    parser.add_argument('--datasets',nargs='+',choices=list(FOLDS),default=list(FOLDS))
    parser.add_argument('--init',choices=['hu','random',*PRE],default='joint')
    parser.add_argument('--pre-seed',type=int,default=0)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=['P1d'])
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--cv',action='store_true')
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    a = parser.parse_args()
    if a.epochs is None:
        a.epochs = 1 if a.smoke else 8
    if not 1<=a.epochs<=32 or a.batch<2:
        parser.error('Invalid budget')
    if a.seeds is None:
        a.seeds = [0] if a.smoke else [0,1,2]
    if a.cv and a.init=='hu':
        parser.error('Legacy Hu weights were not filtered against inner folds. Use --init random or P2 weights for CV.')
    verify()
    torch.set_float32_matmul_precision('high')
    src,digest = pretrained(a)
    for ds in a.datasets:
        tr = Pool(ds+'_train')
        full = torch.arange(tr.n,device=DEVICE)
        if a.cv:
            group = torch.as_tensor(folds(ds,frame(ds,'train')),device=DEVICE)
            partitions = [(f'f{i}',tr,full[group!=i],full[group==i]) for i in range(FOLDS[ds])]
        else:
            va = Pool(ds+'_val')
            assert tr.tasks==va.tasks
            partitions = [('val',va,full,torch.arange(va.n,device=DEVICE))]
        for split,va,train_ix,val_ix in partitions:
            for case in a.cases:
                for seed in a.seeds:
                    train(a,ds,case,seed,split,tr,va,train_ix,val_ix,src,digest)


if __name__=='__main__':
    main()
