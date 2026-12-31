"""SMILESGNN heads on frozen GIN node states, including single-branch controls."""
import torch
import torch.nn.functional as F
from torch import nn

CASES = ('Pair', 'PairG', 'S', 'G', 'Late', 'Atom', 'Shuffle', 'Aug')
PAIRS = {'Pair', 'PairG', 'Shuffle', 'Aug'}


class Sequence(nn.Module):
    """Context on SMILES tokens, then gather atom positions in graph order."""
    def __init__(self, vocab, d):
        super().__init__()
        self.embed = nn.Embedding(vocab, d, padding_idx=0)
        self.conv = nn.ModuleList(nn.Conv1d(d, d, 5, padding=2*r, dilation=r)
                                  for r in (1, 2, 4))
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens, pos):
        valid = tokens.ne(0).unsqueeze(1)
        x = self.embed(tokens).transpose(1, 2)
        for conv in self.conv:
            x = (x + F.gelu(conv(x))) * valid
        x = x.transpose(1, 2).gather(1, pos.unsqueeze(-1).expand(-1, -1, x.size(1)))
        return self.norm(x)


class DistancePool(nn.Module):
    """Low rank bilinear interactions, averaged per topological distance band."""
    def __init__(self, width, rank=24):
        super().__init__()
        self.project = nn.Linear(width, 2 * rank)
        self.register_buffer('bands', torch.arange(1, 5, dtype=torch.uint8)[None, :, None, None])

    def forward(self, x, bins):
        left, right = self.project(x).tanh().chunk(2, dim=-1)
        # No self, padding or cross-fragment pairs. Both directions included.
        mask = (bins[:, None] == self.bands).float()
        summed = torch.bmm(mask.flatten(1, 2), right)
        total = (left[:, None] * summed.view(len(x), 4, x.size(1), -1)).sum(2)
        count = mask.sum((2, 3)).clamp_min(1)
        return (total / count[..., None]).flatten(1)


class Model(nn.Module):
    def __init__(self, case, vocab, tasks, d=64):
        super().__init__()
        if case not in CASES:
            raise ValueError(case)
        self.case = case
        self.use_s = case not in ('G', 'PairG')
        self.use_g = case != 'S'
        if self.use_g:
            self.graph = nn.Sequential(nn.Linear(300, 2*d), nn.GELU(), nn.Linear(2*d, d), nn.LayerNorm(d))
        if self.use_s:
            self.seq = Sequence(vocab, d)
        if case != 'Late':
            n = 3 if self.use_s and self.use_g else 1
            self.fuse = nn.Sequential(nn.Linear(n*d, 2*d), nn.GELU(), nn.Dropout(0.1))
        width = 2*d
        n_in = width * 3
        if case in PAIRS:
            self.pairs = DistancePool(width)
            n_in += 4 * 24
        self.head = nn.Sequential(nn.BatchNorm1d(n_in), nn.Dropout(0.25),
                                  nn.Linear(n_in, 192), nn.BatchNorm1d(192),
                                  nn.GELU(), nn.Dropout(0.4), nn.Linear(192, tasks))

    def forward(self, h, tokens, pos, bins, valid, shuffle):
        branches = []
        if self.use_g:
            branches.append(self.graph(h))
        if self.use_s:
            if self.case == 'Shuffle':
                pos = pos.gather(1, shuffle)
            branches.append(self.seq(tokens, pos))
        if self.case == 'Late':
            # Each channel is pooled independently, so concatenating here equals
            # concatenating the two readouts up to a fixed column permutation.
            x = torch.cat(branches, -1)
        else:
            if len(branches) == 2:
                branches.append(branches[0] * branches[1])
            x = self.fuse(torch.cat(branches, -1))
        n = valid.sum(1, keepdim=True).float()
        total = (x * valid[..., None]).sum(1)
        mx = x.masked_fill(~valid[..., None], -torch.inf).amax(1)
        feats = [total / n, total / n.sqrt(), mx]
        if self.case in PAIRS:
            feats.append(self.pairs(x, bins))
        return self.head(torch.cat(feats, 1))
