"""Model registry. TaskReadout and ContextTaskReadout are copied verbatim from the Codex rescue session
(runs/rescue_cv_2026-12-29/.../task_readout_pilot.py) so that Tox21 arms stay comparable to its results."""
import torch
from torch import nn

import s8paths  # noqa: F401  (wires sys.path)
from network import Predictor, Sequence, mix, tokens_for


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


# name -> (case passed to Predictor, class). A is the atom-only control, C the context model.
MODELS = {
    'herg': {'P1b': ('P1b', Predictor), 'P1d': ('P1d', Predictor)},
    'tox21': {'P1b': ('P1b', Predictor), 'TRatoms': ('P1b', TaskReadout), 'TRcnn': ('P1b', ContextTaskReadout)},
}
STUDENTS = {'herg': {'A': 'P1b', 'C': 'P1d'}, 'tox21': {'A': 'TRatoms', 'C': 'TRcnn'}}
# Names under which the rescue session saved its predictions (inputs/partition2_predictions).
RESCUE_ARM = {('herg', 'P1b'): 'P1b', ('herg', 'P1d'): 'P1d',
              ('tox21', 'P1b'): 'P1b', ('tox21', 'TRatoms'): 'Task_readout_atoms', ('tox21', 'TRcnn'): 'Task_readout_CNN'}
