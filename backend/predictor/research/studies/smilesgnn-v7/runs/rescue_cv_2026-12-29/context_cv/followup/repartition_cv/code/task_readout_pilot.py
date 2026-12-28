"""Matched Tox21 task readouts for atom-only and contextual SMILES states."""
from types import SimpleNamespace

import torch
from torch import nn

from finetune import pretrained
from network import Predictor, Sequence, mix, tokens_for
from pilot import run
from pretrain import RUNS


class TaskReadout(Predictor):
    contextual = False

    def __init__(self, vocab, tasks, case):
        assert case == 'P1b'
        super().__init__(vocab, tasks, case)
        self.query = nn.Parameter(torch.empty(tasks, 128))
        nn.init.normal_(self.query, std=128 ** -.5)
        self.readout = nn.Linear(64, tasks)
        self.residual_scale = nn.Parameter(torch.full((tasks,), .1))
        if self.contextual:
            self.seq = Sequence(vocab)
            self.seq.emb = self.emb

    def forward(self, batch, view):
        graph = self.graph(batch)
        ids, pos, ring = tokens_for(batch, view)
        atoms = self.atom(self.emb(ids.gather(1, pos)))
        hidden = self.fusion(mix(graph, atoms))
        valid = batch['valid']
        count = valid.sum(1, keepdim=True).float()
        total = (hidden * valid[..., None]).sum(1)
        maximum = hidden.masked_fill(~valid[..., None], -torch.inf).amax(1)
        pairs = self.pairs(hidden, batch['bins'])
        base = self.head(torch.cat([total / count, total / count.sqrt(), maximum, pairs], dim=1))

        signal = self.seq(ids, pos, ring)[0] if self.contextual else atoms
        keys = torch.cat([graph, signal], dim=-1)
        attention = keys @ self.query.T
        attention = attention.masked_fill(~valid[..., None], -torch.inf).softmax(dim=1)
        pooled = attention.transpose(1, 2) @ signal
        residual = (pooled * self.readout.weight).sum(-1) + self.readout.bias
        return base + self.residual_scale * residual


class ContextTaskReadout(TaskReadout):
    contextual = True


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    src, _ = pretrained(SimpleNamespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    for build, name in [(TaskReadout, 'P1b_task_atoms'), (ContextTaskReadout, 'P1b_task_context')]:
        run('tox21', 'balanced', 'P1b', src, build=build, result_case=name)
