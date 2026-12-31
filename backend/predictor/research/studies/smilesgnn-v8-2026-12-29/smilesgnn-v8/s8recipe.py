"""One training recipe for every v8 experiment.

With tmax=32, no soft targets and the rescue epoch counts this is the rescue session's pilot.fit
(same RNG draws, same optimizer, same schedule), which test_v8.py checks on a small slice.
New knobs: `tmax` (cosine length), `soft` + `lam` (distillation).
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

import s8paths  # noqa: F401
from batches import DEVICE, vocabulary
from finetune import predict, transfer
from network import Predictor
from pretrain import backward
from screen import loss as plain_loss

BATCH = 128


def balanced_objective(y):
    """Square-root class weights per task (verbatim from the rescue pilot.balanced_loss)."""
    pos = y.eq(1).sum(0)
    neg = y.eq(0).sum(0)
    assert torch.all((pos > 0) & (neg > 0))
    weight = (neg / pos).sqrt()
    scale = (neg + pos) / (neg + pos * weight)

    def objective(z, batch):
        valid = batch.isfinite()
        err = F.binary_cross_entropy_with_logits(z, batch.nan_to_num(), pos_weight=weight, reduction='none')
        count = valid.sum(0)
        return ((err * valid).sum(0) * scale / count.clamp_min(1)).sum() / count.gt(0).sum().clamp_min(1)

    return objective, weight


def soft_objective(weight=None):
    """Cross-entropy to a teacher probability, on observed labels only.

    The student's output is shifted by log(pos_weight) under the balanced loss, so the logit is
    moved back to prevalence scale first. That keeps the pos_weight from being applied twice.
    """
    shift = 0. if weight is None else weight.log()

    def objective(z, target, y):
        valid = y.isfinite()
        err = F.binary_cross_entropy_with_logits(z - shift, target, reduction='none')
        count = valid.sum(0)
        return ((err * valid).sum(0) / count.clamp_min(1)).sum() / count.gt(0).sum().clamp_min(1)

    return objective


def objectives(kind, y_train):
    if kind == 'balanced':
        hard, weight = balanced_objective(y_train)
        return hard, weight
    return plain_loss, None


def fit_net(pool, tr, ev, *, src, case, build=Predictor, seed, kind, epochs, tmax=32,
            soft=None, lam=0.5, batch=BATCH):
    """Train on rows `tr` (tensor on DEVICE) and return (probabilities for `ev`, per-epoch train loss).

    soft  optional (pool.n, tasks) tensor of teacher probabilities (only rows in `tr` are read).
    lam   weight of the soft term; the hard term gets 1 - lam.
    """
    torch.manual_seed(seed)
    net = build(len(vocabulary()), len(pool.tasks), case)
    transfer(net, src, 'random' if src is None else 'joint')
    net.to(DEVICE)
    hu = [p for n, p in net.named_parameters() if n.startswith('graph.hu.')]
    rest = [p for n, p in net.named_parameters() if not n.startswith('graph.hu.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': .001}, {'params': hu, 'lr': .0003}],
                            weight_decay=.005, fused=DEVICE.type == 'cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tmax, eta_min=.0001)
    hard, weight = objectives(kind, pool.y[tr])
    soft_loss = soft_objective(weight) if soft is not None else None
    losses = []
    for ep in range(epochs):
        net.train()
        rng = torch.Generator(device=DEVICE).manual_seed(seed + ep)
        order = tr[torch.randperm(len(tr), device=DEVICE, generator=rng)]
        total = torch.zeros((), device=DEVICE)
        for j, ix in enumerate(order.tensor_split(math.ceil(len(tr) / batch))):
            b = pool.batch(ix)
            view = torch.randint(4, (len(ix),), generator=rng, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            z = net(b, view)
            err = hard(z, b['y'])
            if soft_loss is not None:
                err = (1 - lam) * err + lam * soft_loss(z, soft[ix], b['y'])
            backward(err, net, ep == 0 and j == 0)
            opt.step()
            total += err.detach() * len(ix)
        losses.append(float(total / len(tr)))
        schedule.step()
    return predict(net, pool, ev, batch), np.asarray(losses)


def to_rows(array):
    return torch.as_tensor(np.asarray(array), device=DEVICE, dtype=torch.long)


def soft_table(pool, rows, probabilities):
    """Scatter teacher probabilities for `rows` into a (pool.n, tasks) tensor."""
    table = torch.full((pool.n, len(pool.tasks)), .5, device=DEVICE)
    table[to_rows(rows)] = torch.as_tensor(probabilities, dtype=torch.float32, device=DEVICE)
    return table


def save_prediction(path, rows, p, **extra):
    tmp = path.with_suffix('.pending.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, row=np.asarray(rows), p=np.asarray(p, dtype=np.float32), **extra)
    tmp.replace(path)
