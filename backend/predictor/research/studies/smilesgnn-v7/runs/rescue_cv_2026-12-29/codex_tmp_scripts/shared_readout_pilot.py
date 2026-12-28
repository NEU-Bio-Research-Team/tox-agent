"""Control for task-specific queries while keeping the Tox21 residual readout."""
from types import SimpleNamespace

import torch
from torch import nn

from finetune import pretrained
from pilot import run
from pretrain import RUNS
from task_readout_pilot import TaskReadout


class SharedQueryReadout(TaskReadout):
    def __init__(self, vocab, tasks, case):
        super().__init__(vocab, tasks, case)
        self.query = nn.Parameter(self.query[:1].detach().clone())


if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    src, _ = pretrained(SimpleNamespace(root=RUNS, init='joint', pre_seed=0, smoke=False))
    run('tox21', 'balanced', 'P1b', src, build=SharedQueryReadout, result_case='P1b_shared_query')
