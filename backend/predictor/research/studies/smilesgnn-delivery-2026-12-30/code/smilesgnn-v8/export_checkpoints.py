"""Retrain the SMILESGNN heads that were evaluated and SAVE their weights (earlier runs kept predictions only).
Same recipe as the evaluated runs (s8recipe.fit_net loop, copied; the only change is that the network is kept). Trained on ALL rows of each
training set, seeds 0 1 2, v7/v8 pretrained initialisation. GPU kernels are not bit-deterministic, so weights reproduce the evaluated models
to within normal seed noise, not bit-for-bit.
  hERG   C8_joint (P1d, plain 16 ep) | KD8_joint (same + cross-fitted RF+atom-net soft labels, lambda 0.5) | P1d_joint_half
  Tox21  TRcnn_{joint,joint_half,joint_comp} (balanced loss, 8 ep)
  ClinTox  P1d_joint_comp_aug and P1d_joint_std: trained on all 1,459 standardised molecules of the Tox_pred ClinTox list
           (aug = + 4 random-order SMILES per molecule, 8 ep; std = canonical standardised only, 16 ep)
Output: export/checkpoints/<dataset>/<name>_s<seed>.pt = {state_dict, cfg}; cfg records everything needed to rebuild and the code hashes."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import s8paths as P
from s8paths import HERE
import final_test as F
import final_test_clintox as C
import exp_clintox_cv as E
import s8pre
from batches import DEVICE, vocabulary
from finetune import transfer
from pretrain import backward
from s8models import MODELS
from s8recipe import BATCH, objectives, soft_objective, soft_table, to_rows

EXPORT = HERE / 'export/checkpoints'


def fit_keep(pool, tr, *, src, init, case, build, seed, kind, epochs, tmax=32, soft=None, lam=.5):
    torch.manual_seed(seed)
    net = build(len(vocabulary()), len(pool.tasks), case)
    transfer(net, src, 'random' if src is None else 'joint')
    net.to(DEVICE)
    hu = [p for n, p in net.named_parameters() if n.startswith('graph.hu.')]
    rest = [p for n, p in net.named_parameters() if not n.startswith('graph.hu.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': .001}, {'params': hu, 'lr': .0003}], weight_decay=.005, fused=DEVICE.type == 'cuda')
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tmax, eta_min=.0001)
    hard, weight = objectives(kind, pool.y[tr])
    soft_loss = soft_objective(weight) if soft is not None else None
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
            if soft_loss is not None:
                err = (1 - lam) * err + lam * soft_loss(z, soft[ix], b['y'])
            backward(err, net, ep == 0 and j == 0)
            opt.step()
        sched.step()
    return net


def save(net, ds, name, seed, cfg):
    path = EXPORT / ds / f'{name}_s{seed}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({'state_dict': state, 'cfg': dict(cfg, seed=seed, name=name, dataset=ds, tasks=net_tasks[ds],
                                                 vocab_sha=P.sha(P.V7 / 'data/vocab.json'))}, path)
    print('saved', path.relative_to(HERE), flush=True)


net_tasks = {'herg': ['y'], 'tox21': F.TASKS, 'clintox': ['y']}


def main():
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    # ---- hERG and Tox21
    for ds, plan in F.PLAN.items():
        pool, n_train, n_test = F.combined_pool(ds)
        tr = to_rows(np.arange(n_train))
        for arm, model, init, target in plan:
            src = s8pre.load_source(init, F.PRE)[0]
            case, build = MODELS[ds][model]
            for seed in F.SEEDS:
                if (EXPORT / ds / f'{arm}_s{seed}.pt').exists():
                    continue
                table = None
                if target == 'ens':
                    table = soft_table(pool, np.arange(n_train), np.load(F.OUT / f'soft_{ds}_s{seed}.npz')['ens'])
                net = fit_keep(pool, tr, src=src, init=init, case=case, build=build, seed=seed, kind=s8run_kind(ds), epochs=P.EPOCHS[ds], soft=table)
                save(net, ds, arm, seed, dict(model=model, case=case, init=init, target=target, epochs=P.EPOCHS[ds], loss=s8run_kind(ds),
                                              tmax=32, batch=BATCH, lam=.5 if target == 'ens' else 0., train_rows=n_train))
    # ---- ClinTox
    tab, _ = C.toxpred_dataset()
    std = [C.standardise(s) for s in tab.smiles]
    y = tab.y.values.astype(float)
    aug_s, aug_y = E.augment(std, y)
    for name, strings, labels, epochs, init in (('P1d_joint_comp_aug', aug_s, aug_y, 8, 'joint_comp'), ('P1d_joint_std', std, y, 16, 'joint')):
        pool, _ = C.make_pool(strings, labels)
        tr = to_rows(np.arange(len(strings)))
        src = s8pre.load_source(init, F.PRE)[0]
        case, build = MODELS['herg']['P1d']
        for seed in F.SEEDS:
            if (EXPORT / 'clintox' / f'{name}_s{seed}.pt').exists():
                continue
            net = fit_keep(pool, tr, src=src, init=init, case=case, build=build, seed=seed, kind='plain', epochs=epochs)
            save(net, 'clintox', name, seed, dict(model='P1d', case=case, init=init, target='hard', epochs=epochs, loss='plain', tmax=32, batch=BATCH,
                                                  train_rows=len(strings), input='standardised SMILES (rdMolStandardize normalise + largest organic fragment + uncharge, canonical)',
                                                  augmented=name.endswith('aug')))


def s8run_kind(ds):
    return P.LOSS_KIND[ds]


if __name__ == '__main__':
    main()
