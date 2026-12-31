"""Joint pretraining with controllable mask overlap between the graph and the SMILES branch.

v7's `joint` mode hides the same atoms in both branches (overlap 1). Here the SMILES branch hides its own set of
atoms; `overlap` is the expected share of the graph-hidden atoms that are also hidden in the SMILES branch (1 = v7,
0 = complementary, 0.5 = half shared) and the SMILES mask has the same expected size. Sizes are Bernoulli draws, so one
molecule can differ from the nominal values (a one-atom molecule cannot be complementary and falls back to overlap 1);
only batch averages match the nominal 15% and overlap. With overlap = 1 this class draws exactly what v7 draws, so
`joint_same` reproduces v7's loss (test_v8.py checks it).

Caveat the diagnostics are for: where an atom is hidden in only one branch, the fused reconstruction head can read it
from the other branch. The three `env_*` terms are the reconstruction loss split by region (both branches hidden /
graph-only hidden / SMILES-only hidden). If the single-branch regions sit near zero while the shared region does not
improve, the head is copying and the arm teaches the encoders little.
"""
import torch
from torch.nn import functional as F

import s8paths  # noqa: F401
from network import Pretrain, environment, mix, tokens_for

# name -> (v7 base mode, overlap)
MODES = {'joint_same': ('joint', 1.0), 'joint_half': ('joint', 0.5), 'joint_comp': ('joint', 0.0)}
FRACTION = .15


def draw_masks(valid, overlap, fraction=FRACTION):
    """(graph mask, sequence mask), both (batch, atoms) bool, equal size per molecule, at least one atom each."""
    u = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, 2)
    graph = (u < fraction) | u.eq(u.amin(1, keepdim=True))
    if overlap >= 1:
        return graph, graph
    others = valid & ~graph
    shared = graph & (torch.rand(valid.shape, device=valid.device) < overlap)
    # Fresh atoms are drawn so that the expected size matches the graph mask.
    want = (1 - overlap) * graph.sum(1, keepdim=True).float()
    prob = (want / others.sum(1, keepdim=True).clamp_min(1)).clamp(max=1)
    fresh = others & (torch.rand(valid.shape, device=valid.device) < prob)
    seq = shared | fresh
    # Never leave a molecule without a hidden atom in the SMILES branch.
    empty = ~seq.any(1, keepdim=True)
    pri = torch.rand(valid.shape, device=valid.device).masked_fill(~others, 2)
    pick = pri.eq(pri.amin(1, keepdim=True)) & others
    pick = torch.where(others.any(1, keepdim=True), pick, graph)
    return graph, seq | (empty & pick)


class Pretrain8(Pretrain):
    def __init__(self, vocab, name):
        base, overlap = MODES[name]
        super().__init__(vocab, base)
        self.name, self.overlap = name, overlap

    def forward(self, b):
        valid = b['valid']
        sel_g, sel_s = draw_masks(valid, self.overlap)
        g = self.graph(b, sel_g)
        n = len(valid)
        v0 = torch.zeros(n, device=valid.device, dtype=torch.long)
        v1 = torch.randint(1, b['ids'].size(1), (n,), device=valid.device)
        views = [tokens_for(b, v, sel_s) for v in (v0, v1)]
        h, plain = self.seq(*(torch.cat([a, c]) for a, c in zip(*views)), need_plain=True)
        s, t = h.chunk(2)
        terms = {'distance': .5 * sum(self.dist(f, v[1], b) for f, v in zip(plain.chunk(2), views))}
        use = valid & ~sel_s & (views[0][0] != views[1][0]).any(1, keepdim=True)
        terms['consistency'] = ((1 - F.cosine_similarity(s, t, dim=-1)) * use).sum() / use.sum().clamp_min(1)
        z = self.both(mix(g, (s + t) / 2))
        terms['environment'] = environment(z, b['nodes'], sel_g | sel_s)
        total = terms['environment'] + .5 * terms['distance'] + .1 * terms['consistency']
        with torch.no_grad():
            for key, region, possible in (('env_both', sel_g & sel_s, self.overlap > 0),
                                          ('env_graph_only', sel_g & ~sel_s, self.overlap < 1),
                                          ('env_seq_only', sel_s & ~sel_g, self.overlap < 1)):
                if possible:
                    if not region.any():  # cannot happen with batches of a few dozen molecules; fail loudly if it does
                        raise RuntimeError(f'{key}: empty region in a batch of {n} molecules')
                    terms[key] = environment(z.detach(), b['nodes'], region)
        return total, terms
