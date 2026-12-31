"""Screen on canonical validation only. Output one record and prediction file per fit."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch import nn

from model import CASES, Model
from prepare import DATASETS, DEV, HERE, N_REWRITES, load

OUT = HERE / 'out'
SEEDS = (0, 1, 2)
BATCH = 256
EPOCHS = 32
PATIENCE = 7


def version():
    return hashlib.sha256(b''.join((HERE / f).read_bytes() for f in
                                     ('screen.py', 'model.py'))).hexdigest()


def task_auc(y, p):
    # The rank-sum formula handles ties. Missing task labels are absent from the ranks.
    scores = []
    for label, pred in zip(y.T, p.T):
        keep = np.isfinite(label)
        positive = label[keep] == 1
        m, n = positive.sum(), (~positive).sum()
        if not m or not n:
            scores.append(float('nan'))
        else:
            r = rankdata(pred[keep])[positive].sum()
            scores.append((r - m*(m+1)/2) / (m*n))
    return np.array(scores)


def loss(logits, y):
    valid = y.isfinite()
    each = F.binary_cross_entropy_with_logits(logits, y.nan_to_num(), reduction='none')
    counts = valid.sum(0)
    return ((each * valid).sum(0) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


class Inputs:
    def __init__(self, data):
        self.sig, self.cut = data['signature'], data['train_n']
        self.vocab = len(data['vocab']) + 2
        self.y = data['y'].to(DEV)
        self.yv = data['y'][self.cut:].numpy()
        self.va = np.arange(self.cut, len(self.y))
        sizes = data['counts']
        offsets = sizes.cumsum(0) - sizes
        columns = torch.arange(int(sizes.max()))
        self.valid = (columns < sizes[:, None]).to(DEV)
        self.indices = (offsets[:, None] + columns).to(DEV).masked_fill(~self.valid, 0)
        h = data['nodes'].to(device=DEV, dtype=torch.float32)
        sd, mu = torch.std_mean(h[:int(sizes[:self.cut].sum())], dim=0)
        self.h = ((h - mu) / sd.clamp_min(1e-4)).clamp(-8, 8).half()
        self.na = sizes.numpy()
        self.nt = data['tokens'].ne(0).sum(2).amax(1).numpy()
        for name in ('tokens', 'pos', 'bins', 'shuffle'):
            setattr(self, name, data[name].to(DEV))

    def batch(self, rows, view=0):
        n = int(max(self.na[rows]))
        l = int(max(self.nt[rows]))
        ix = torch.as_tensor(rows, device=DEV)
        return (self.h[self.indices[ix, :n]].float(), self.tokens[ix, view, :l].long(),
                self.pos[ix, view, :n].long(), self.bins[ix, :n, :n],
                self.valid[ix, :n], self.shuffle[ix, :n].long())


@torch.inference_mode()
def predict(model, data, view=0):
    model.eval()
    return torch.cat([model(*data.batch(data.va[i:i+BATCH], view)).sigmoid()
                      for i in range(0, len(data.va), BATCH)]).cpu().numpy()


def fit(data, case, seed, epochs=EPOCHS):
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(case, data.vocab, data.y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.005, fused=DEV == 'cuda')
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    curve, best, state, epoch = [], -1, None, 0
    for ep in range(1, epochs+1):
        model.train()
        total = torch.zeros((), device=DEV)
        for step, rows in enumerate(np.array_split(rng.permutation(data.cut), int(np.ceil(data.cut/BATCH)))):
            view = 0
            if case == 'Aug':
                view = torch.randint(N_REWRITES+1, (len(rows),), device=DEV)
            opt.zero_grad(set_to_none=True)
            z = model(*data.batch(rows, view))
            err = loss(z, data.y[torch.as_tensor(rows, device=DEV)])
            err.backward()
            if ep == 1 and step == 0:
                dead = [k for k, p in model.named_parameters()
                        if p.grad is None or not (p.grad.isfinite().all() and p.grad.abs().sum() > 0)]
                if dead:
                    raise RuntimeError(f'Gradient check failed: {dead}')
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += err.detach() * len(rows)
        lr.step()
        p = predict(model, data)
        v = float(task_auc(data.yv, p).mean())
        if not np.isfinite(v) or not torch.isfinite(total):
            raise ValueError('non-finite metric')
        curve.append([float(total)/data.cut, v])
        if v > best:
            epoch, best = ep, v
            state = {k: w.detach().clone() for k, w in model.state_dict().items()}
        if ep - epoch >= PATIENCE:
            break
    model.load_state_dict(state)
    views = [predict(model, data, i) for i in range(N_REWRITES+1)] if model.use_s else [predict(model, data)]
    assert abs(task_auc(data.yv, views[0]).mean() - best) < 1e-6
    return dict(case=case, seed=seed, val=best, best_epoch=epoch, curve=curve, dead=dead,
                trainable=sum(p.numel() for p in model.parameters()), version=version(),
                data=data.sig, seconds=round(time.perf_counter()-start, 2),
                torch=str(torch.__version__), device=torch.cuda.get_device_name() if DEV=='cuda' else DEV), np.stack(views)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(exist_ok=True, parents=True)
    for ds in args.datasets:
        data = Inputs(load(ds))
        for case in args.cases:
            for seed in args.seeds:
                f = args.out / f'{ds}_{case}_{seed}.json'
                if f.exists():
                    old = json.loads(f.read_text())
                    if old['version'] != version() or old['data'] != data.sig:
                        raise ValueError(f'Incompatible results at {f}. Choose a new --out folder.')
                    if f.with_suffix('.npz').exists():
                        continue
                meta, pred = fit(data, case, seed)
                np.savez_compressed(f.with_suffix('.npz'), p=pred)
                f.write_text(json.dumps(meta, indent=1) + '\n')
                print(ds, case, seed, 'val %.5f at %d, %.1fs' %
                      (meta['val'], meta['best_epoch'], meta['seconds']), flush=True)


if __name__ == '__main__':
    main()
