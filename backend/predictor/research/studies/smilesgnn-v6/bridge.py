"""Bidirectional transfer between SMILES positions and graph nodes. See BRIDGE_PLAN.md."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from crossval import FIXED_EPOCHS, FOLDS, folds, frame, inputs_for_fold, tag
from prepare import DATASETS, DEV, HERE, N_REWRITES, load
from screen import Inputs, SEEDS, BATCH, EPOCHS, loss, predict

BRIDGE = HERE / 'bridge'
ARMS = ('Bridge', 'OneWay', 'Lex', 'Graph', 'Chain')


class Bridge(nn.Module):
    def __init__(self, arm, vocab, tasks, d=64):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.context = arm in ('Bridge', 'OneWay', 'Chain')
        self.use_graph = arm != 'Chain'
        self.use_tokens = arm != 'Graph'
        if self.use_graph:
            self.graph = nn.Sequential(nn.Linear(300, 128), nn.GELU(), nn.Linear(128, d), nn.LayerNorm(d))
        if self.use_tokens:
            self.embed = nn.Embedding(vocab, d, padding_idx=0)
        if self.context:
            self.seq = nn.ModuleList([nn.Conv1d(d, d, 5, padding=2*k, dilation=k) for k in (1, 2, 4)])
        else:
            self.atomic = nn.Sequential(nn.Linear(d, 480), nn.GELU(), nn.Linear(480, d))
        self.norm = nn.LayerNorm(d)
        self.project = nn.Sequential(nn.Linear(d * (3 if self.use_graph else 1), d), nn.LayerNorm(d))
        self.update = nn.ModuleList([nn.Sequential(
            nn.Linear(d * (2 if self.use_graph else 1), 2*d), nn.GELU(), nn.Dropout(.1),
            nn.Linear(2*d, d), nn.LayerNorm(d)) for _ in range(2)])
        self.head = nn.Sequential(nn.BatchNorm1d(6*d), nn.Dropout(.25),
                                  nn.Linear(6*d, 192), nn.BatchNorm1d(192),
                                  nn.GELU(), nn.Dropout(.4), nn.Linear(192, tasks))

    def forward(self, h, tokens, pos, bins, valid, shuffle):
        g = self.graph(h) if self.use_graph else None
        if self.context:
            x = self.embed(tokens)
            by_node = pos[..., None].expand(-1, -1, x.size(2))
            if self.arm == 'Bridge':
                # Padded atom rows point to token 0, and must contribute zero.
                x = x.scatter_add(1, by_node, g * valid[..., None])
            x = x.transpose(1, 2)
            for layer in self.seq:
                x = (x + F.gelu(layer(x))) * tokens.ne(0)[:, None]
            s = self.norm(x.transpose(1, 2).gather(1, by_node))
        else:
            x = g
            if self.use_tokens:
                x = x + self.embed(tokens.gather(1, pos))
            s = self.norm(x + self.atomic(x))
        joint = torch.cat([g, s, g*s], -1) if self.use_graph else s
        initial = z = self.project(joint)
        if self.use_graph:
            # Shortest path 1 always belongs to the first bucket (1-2), but
            # physical adjacency is supplied separately for this architecture.
            adj = bins.float()
            adj = adj / adj.sum(2, keepdim=True).clamp_min(1).sqrt()
        for block in self.update:
            inp = torch.cat([z, torch.bmm(adj, z)], -1) if self.use_graph else z
            z = z + block(inp)
        z = torch.cat([initial, z], -1)
        total = (z * valid[..., None]).sum(1)
        n = valid.sum(1, keepdim=True).float()
        max_z = z.masked_fill(~valid[..., None], -torch.inf).amax(1)
        return self.head(torch.cat([total/n, total/n.sqrt(), max_z], 1))


def bonds(ds, data):
    import pandas as pd
    from rdkit import Chem
    from prepare import split_path

    graph = torch.zeros_like(data['bins'])
    strings = [s for part in ('train', 'val') for s in pd.read_csv(split_path(ds, part)).smiles]
    for i, smi in enumerate(strings):
        mol = Chem.MolFromSmiles(smi)
        n = mol.GetNumAtoms()
        assert n == data['counts'][i]
        graph[i, :n, :n] = torch.from_numpy(Chem.GetAdjacencyMatrix(mol).astype(np.uint8))
    assert torch.all(data['bins'][graph.bool()] == 1)
    return graph


def fit(data, case, seed, val):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Bridge(case, data.vocab, data.y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005, fused=DEV=='cuda')
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    for epoch in range(FIXED_EPOCHS):
        model.train()
        for step, rows in enumerate(np.array_split(rng.permutation(data.cut), int(np.ceil(data.cut/BATCH)))):
            view = torch.randint(N_REWRITES+1, (len(rows),), device=DEV)
            opt.zero_grad(set_to_none=True)
            z = model(*data.batch(rows, view))
            loss(z, data.y[torch.as_tensor(rows, device=DEV)]).backward()
            if epoch == 0 and step == 0:
                assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        lr.step()
    n_views = N_REWRITES + 1 if val and model.use_tokens else 1
    pred = np.stack([predict(model, data, i) for i in range(n_views)])
    return pred, sum(p.numel() for p in model.parameters())


def run_tag(ds):
    return hashlib.sha256(Path(__file__).read_bytes() + tag(ds).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BRIDGE)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(exist_ok=True, parents=True)
    for ds in DATASETS:
        data = load(ds)
        data['bins'] = bonds(ds, data)
        fids = folds(ds, frame(ds, 'train'))
        sig = run_tag(ds)
        for split in [*range(FOLDS[ds]), 'val']:
            val = split == 'val'
            if val:
                inputs = Inputs(data)
                hold = np.arange(len(inputs.yv))
            else:
                hold = np.flatnonzero(fids == split)
                inputs = inputs_for_fold(data, np.flatnonzero(fids != split), hold)
            for case in ARMS:
                file = args.out / f'{ds}_{case}_{split}.npz'
                if file.exists():
                    with np.load(file) as z:
                        assert z['tag'].item() == sig
                    continue
                result = [fit(inputs, case, seed, val) for seed in SEEDS]
                p = np.stack([r[0] for r in result])
                assert np.isfinite(p).all()
                np.savez_compressed(file, tag=sig, row=hold, p=p, trainable=result[0][1])
                print(ds, split, case, p.shape, flush=True)


if __name__ == '__main__':
    main()
