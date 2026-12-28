"""Keep the original P1b atom branch and add a contextual SMILES residual."""
from types import SimpleNamespace

import torch

from pilot import run
from finetune import pretrained
from batches import vocabulary
from network import Predictor, Sequence, mix, tokens_for
from pretrain import RUNS


class ContextPredictor(Predictor):
    def __init__(self, vocab, tasks, case):
        assert case == 'P1b'
        super().__init__(vocab, tasks, case)
        self.seq = Sequence(vocab)
        self.seq.emb = self.emb
        self.context_weight = torch.nn.Parameter(torch.tensor(.1))

    def forward(self, batch, view):
        graph = self.graph(batch)
        ids, pos, ring = tokens_for(batch, view)
        atoms = self.atom(self.emb(ids.gather(1, pos)))
        context, _ = self.seq(ids, pos, ring)
        hidden = self.fusion(mix(graph, atoms + self.context_weight * context))
        valid = batch['valid']
        count = valid.sum(1, keepdim=True).float()
        total = (hidden * valid[..., None]).sum(1)
        maximum = hidden.masked_fill(~valid[..., None], -torch.inf).amax(1)
        pairs = self.pairs(hidden, batch['bins'])
        return self.head(torch.cat([total / count, total / count.sqrt(), maximum, pairs], dim=1))


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    src, _ = pretrained(SimpleNamespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    vocab = len(vocabulary())
    base = Predictor(vocab, 12, 'P1b')
    model = ContextPredictor(vocab, 12, 'P1b')
    print('Parameters P1b / P1b with context', sum(p.numel() for p in base.parameters()),
          sum(p.numel() for p in model.parameters()))
    run('tox21', 'balanced', 'P1b', src, build=ContextPredictor, result_case='P1b_context')
