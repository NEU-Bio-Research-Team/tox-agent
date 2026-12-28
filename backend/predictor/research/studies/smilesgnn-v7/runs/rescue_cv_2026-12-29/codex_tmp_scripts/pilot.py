"""Train-only checks on the existing v6 scaffold folds."""
import argparse
import math
import time
from pathlib import Path
from types import SimpleNamespace

from finetune import predict, pretrained, transfer

import numpy as np
import torch
from torch.nn import functional as F

from batches import DEVICE, Pool, vocabulary
from crossval import FOLDS, folds, frame
from network import Predictor
from pretrain import RUNS, backward
from screen import loss, task_auc

OUT = Path(__file__).resolve().parent


def balanced_loss(y):
    pos = y.eq(1).sum(0)
    neg = y.eq(0).sum(0)
    assert torch.all((pos > 0) & (neg > 0))
    weight = (neg / pos).sqrt()
    scale = (neg + pos) / (neg + pos * weight)

    def objective(z, batch):
        valid = batch.isfinite()
        err = F.binary_cross_entropy_with_logits(z, batch.nan_to_num(),
                                                pos_weight=weight, reduction='none')
        count = valid.sum(0)
        return ((err * valid).sum(0) * scale / count.clamp_min(1)).sum() / count.gt(0).sum().clamp_min(1)

    return objective


def fit(pool, tr, ev, src, case, seed, recipe, build=Predictor):
    torch.manual_seed(seed)
    net = build(len(vocabulary()), len(pool.tasks), case)
    transfer(net, src, 'random' if src is None else 'joint')
    net.to(DEVICE)
    hu = [p for n, p in net.named_parameters() if n.startswith('graph.hu.')]
    rest = [p for n, p in net.named_parameters() if not n.startswith('graph.hu.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': .001}, {'params': hu, 'lr': .0003}],
                            weight_decay=.005, fused=DEVICE.type == 'cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=.0001)
    objective = balanced_loss(pool.y[tr]) if recipe in ('balanced', 'random-balanced') else loss
    epochs = 16 if recipe == 'longer' else 8
    losses = []
    predictions = []
    for ep in range(epochs):
        net.train()
        rng = torch.Generator(device=DEVICE).manual_seed(seed + ep)
        order = tr[torch.randperm(len(tr), device=DEVICE, generator=rng)]
        total = torch.zeros((), device=DEVICE)
        for j, ix in enumerate(order.tensor_split(math.ceil(len(tr) / 128))):
            batch = pool.batch(ix)
            view = torch.randint(4, (len(ix),), generator=rng, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            err = objective(net(batch, view), batch['y'])
            backward(err, net, ep == 0 and j == 0)
            opt.step()
            total += err.detach() * len(ix)
        losses.append(float(total / len(tr)))
        schedule.step()
        if ep in (7, 15):
            predictions.append(predict(net, pool, ev, 128))
    return np.stack(predictions), np.asarray(losses)


@torch.no_grad()
def views(net, pool, ev):
    net.eval()
    precision = torch.get_float32_matmul_precision()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    try:
        parts = []
        for ix in ev.split(128):
            batch = pool.batch(ix)
            parts.append(torch.stack([net(batch, torch.full_like(ix, v)).sigmoid()
                                      for v in range(4)]).cpu().numpy())
        return np.concatenate(parts, axis=1)
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(False)


def run(ds, recipe, case, src, build=Predictor, result_case=None):
    pool = Pool(ds + '_train')
    groups = folds(ds, frame(ds, 'train'))
    y = pool.y.cpu().numpy()
    for f in range(FOLDS[ds]):
        rf_path = RUNS.parent.parent / 'smilesgnn-v6' / 'cv' / f'{ds}_RF_fold{f}.npz'
        with np.load(rf_path) as ref:
            train_rows = np.flatnonzero(groups != f)
            rows = np.flatnonzero(groups == f)
            np.testing.assert_array_equal(rows, ref['row'])
        tr = torch.as_tensor(train_rows, device=DEVICE)
        ev = torch.as_tensor(rows, device=DEVICE)
        for seed in range(3):
            start = time.monotonic()
            out = OUT / f'{ds}_{recipe}_{result_case or case}_f{f}_s{seed}.npz'
            if out.exists():
                continue
            if recipe == 'views':
                path = RUNS / 'full/downstream' / f'joint_p0_{case}_{ds}_f{f}_s{seed}.pt'
                state = torch.load(path, weights_only=True, map_location='cpu')
                cfg = state['cfg']
                assert (cfg['dataset'], cfg['case'], cfg['seed'], cfg['split']) == (ds, case, seed, f'f{f}')
                np.testing.assert_array_equal(state['rows'], rows)
                np.testing.assert_array_equal(state['train_rows'], train_rows)
                net = Predictor(len(cfg['vocab']), len(pool.tasks), case)
                net.load_state_dict(state['model'], strict=True)
                p = views(net.to(DEVICE), pool, ev)
                np.testing.assert_array_equal(p[0], state['p'].numpy())
                history = np.asarray(state['train_loss'])
            else:
                p, history = fit(pool, tr, ev, src, case, seed, recipe, build)
            tmp = out.with_suffix('.pending.npz')
            np.savez_compressed(tmp, row=rows, p=p, loss=history)
            tmp.replace(out)
            eval_pred = p.mean(0) if recipe == 'views' else p[-1]
            score = float(task_auc(y[rows], eval_pred).mean())
            print(ds, recipe, result_case or case, f, seed, f'{score:.6f}', f'{time.monotonic() - start:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', choices=['views', 'random', 'balanced', 'random-balanced', 'longer'])
    parser.add_argument('case', choices=['P1b', 'P1d'])
    parser.add_argument('datasets', nargs='+', choices=list(FOLDS))
    args = parser.parse_args()
    if DEVICE.type != 'cuda':
        raise RuntimeError('Expected an available GPU')
    torch.set_float32_matmul_precision('high')
    src = None
    if args.recipe in ('balanced', 'longer'):
        src, _ = pretrained(SimpleNamespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    for ds in args.datasets:
        run(ds, args.recipe, args.case, src)


if __name__ == '__main__':
    main()
