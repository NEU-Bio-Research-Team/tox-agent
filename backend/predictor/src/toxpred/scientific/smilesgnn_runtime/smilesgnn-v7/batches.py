"""Load verified caches, learn only on train and retain validation row order."""
import json

import numpy as np
import pandas as pd
import torch

from corpus import DATA, sha
from features import check, source

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def vocabulary():
    return json.loads((DATA/'vocab.json').read_text())


class Pool:
    def __init__(self, name):
        info = check(name)
        path = DATA/f'{name}.npz'
        if info['sha'] != sha(path):
            raise RuntimeError('Damaged cache '+str(path))
        with np.load(path) as arrays:
            self.x = {k:torch.as_tensor(arrays[k],device=DEVICE) for k in arrays.files}
        self.n = len(self.x['n'])
        assert self.n==info['rows']
        self.y = None
        if name!='zinc':
            labels = pd.read_csv(source(name)).iloc[:,1:]
            self.tasks = list(labels.columns)
            self.y = torch.as_tensor(labels.values,dtype=torch.float32,device=DEVICE)
            assert len(self.y)==self.n
        self.axes = torch.arange(self.x['nodes'].size(1),device=DEVICE)

    def batch(self, rows):
        b = {k:v.index_select(0,rows) for k,v in self.x.items()}
        b['valid'] = self.axes[None] < b['n'][:,None]
        if self.y is not None:
            b['y'] = self.y.index_select(0,rows)
        return b
