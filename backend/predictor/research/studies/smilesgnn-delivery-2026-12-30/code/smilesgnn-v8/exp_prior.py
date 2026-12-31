"""Tox21 output-prior experiment (Perplexity v10 proposal, never fine-tuned before): TRcnn with a penalty on the output weights
that couples the 12 tasks through a label-correlation matrix Omega = (I + max(C,0))/2 estimated on outer-train rows only.

penalty(W, Omega) = mean((L^-1 W)^2), L L^T = Omega, W task-major; applied to the two task-major output matrices of the
network (final Linear of `head`, 12x192, and `readout.weight`, 12x64) and averaged. loss = balanced BCE + rho * penalty.
Arms (all: v7 joint init, balanced loss, 8 epochs, tmax 32, seeds 0 1 2, same folds):
  prior_Om_r<rho>   Omega from the data       prior_I_r<rho>   Omega = I at the same rho (the control that matters)
  prior_Pm_r<rho>   Omega with tasks permuted (fixed permutation, seed 0)   prior_Om_r0  rho = 0, must equal ft_joint_TRcnn
rho in {10, 100} (penalty is ~0.004 at init vs loss ~0.3, so 1 is inert) are both reported; neither is selected by score. Predictions land in runs/<part>/pred as tox21_<arm>_f<f>_s<s>.npz.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
import s8pre
import s8run
from batches import DEVICE, Pool, vocabulary
from finetune import predict, transfer
from pretrain import backward
from s8models import MODELS
from s8parts import labels, outer_folds
from s8recipe import objectives, save_prediction, to_rows, BATCH
from v10_memory import output_prior


def task_corr(y):
    k = y.shape[1]
    c = np.eye(k)
    for a in range(k):
        for b in range(a):
            ok = np.isfinite(y[:, a]) & np.isfinite(y[:, b])
            if ok.sum() > 20:
                v = np.corrcoef(y[ok, a], y[ok, b])[0, 1]
                if np.isfinite(v):
                    c[a, b] = c[b, a] = max(0., v)
    om = .5 * np.eye(k) + .5 * c
    assert np.linalg.eigvalsh(om).min() > 0
    return om


def penalty(net, omega):
    mats = [net.head[-1].weight, net.readout.weight]
    return sum(output_prior(w, omega) for w in mats) / len(mats)


class ICMHead(torch.nn.Module):
    """Final layer with coregionalised outputs: z = (h V + b) L^T, L L^T = Omega (fixed). Same parameter count as Linear(192, 12)."""

    def __init__(self, linear, omega):
        super().__init__()
        self.linear = linear
        self.register_buffer('mix', torch.linalg.cholesky(torch.as_tensor(omega, dtype=torch.float32)))

    def forward(self, x):
        return self.linear(x) @ self.mix.T


def fit(pool, tr, ev, *, src, seed, rho, omega, epochs=8, tmax=32, icm_head=False):
    case, build = MODELS['tox21']['TRcnn']
    torch.manual_seed(seed)
    net = build(len(vocabulary()), len(pool.tasks), case)
    transfer(net, src, 'joint')
    if icm_head:
        net.head[-1] = ICMHead(net.head[-1], omega)
    net.to(DEVICE)
    hu = [p for n, p in net.named_parameters() if n.startswith('graph.hu.')]
    rest = [p for n, p in net.named_parameters() if not n.startswith('graph.hu.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': .001}, {'params': hu, 'lr': .0003}], weight_decay=.005,
                            fused=DEVICE.type == 'cuda')
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tmax, eta_min=.0001)
    hard, _ = objectives('balanced', pool.y[tr])
    om = torch.as_tensor(omega, dtype=torch.float32, device=DEVICE)
    for ep in range(epochs):
        net.train()
        rng = torch.Generator(device=DEVICE).manual_seed(seed + ep)
        order = tr[torch.randperm(len(tr), device=DEVICE, generator=rng)]
        for j, ix in enumerate(order.tensor_split(math.ceil(len(tr) / BATCH))):
            b = pool.batch(ix)
            view = torch.randint(4, (len(ix),), generator=rng, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            z = net(b, view)
            err = hard(z, b['y'])
            if rho:
                err = err + rho * penalty(net, om)
            backward(err, net, ep == 0 and j == 0)
            opt.step()
        sched.step()
    return predict(net, pool, ev, BATCH)


def main():
    p = s8run.parser(__doc__)
    p.add_argument('--rhos', nargs='+', type=float, default=[0., 10., 100.])
    p.add_argument('--arms', nargs='+', default=['Om', 'I', 'Pm'])
    p.add_argument('--icm-head', action='store_true', help='arms icmhead_<Om|Pm>: coregionalised output layer, no penalty')
    a = p.parse_args()
    s8run.setup(a)
    src = s8pre.load_source('joint', HERE / 'runs/pre')[0]
    pool = Pool('tox21_train')
    y = labels('tox21')
    fold = outer_folds('tox21', a.partition)
    perm = np.random.default_rng(0).permutation(12)
    todo = [('Om', 0.)] if 0. in a.rhos else []
    todo += [(arm, r) for r in a.rhos if r for arm in a.arms]
    if a.icm_head:
        todo = [(arm, 0.) for arm in ('Om', 'Pm')]
    for f in s8run.folds_to_run(a, 'tox21'):
        tr_idx, ev_idx = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        om = task_corr(y[tr_idx])
        variants = {'Om': om, 'I': np.eye(12), 'Pm': om[np.ix_(perm, perm)]}
        for seed in a.seeds:
            for arm, rho in todo:
                name = f'icmhead_{arm}' if a.icm_head else f'prior_{arm}_r{rho:g}'
                path = s8run.pred_path(a, 'tox21', name, f, seed)
                if path.exists():
                    continue
                t = s8run.clock()
                out = fit(pool, to_rows(tr_idx), to_rows(ev_idx), src=src, seed=seed, rho=rho, omega=variants[arm], icm_head=a.icm_head)
                save_prediction(path, ev_idx, out)
                print('tox21', name, 'fold', f, 'seed', seed, t(), flush=True)


if __name__ == '__main__':
    main()
