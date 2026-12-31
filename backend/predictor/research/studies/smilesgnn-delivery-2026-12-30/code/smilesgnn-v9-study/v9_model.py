"""SMILESGNN v9 research prototype, not a scored or deployed model.

Compatible with v8's fit_net(..., build=V9, case='M+C', ...). No RF inputs,
descriptors or fingerprint lookup. Reuses the strict v7 graph/sequence transfer.
The baseline B exactly implements P1b on hERG and TRatoms on Tox21.

Flags separated by '+':
    M: five learned count heads on five depths; L: same modules, last depth only.
    E: early local-feature adapter with a separate root and edge-conditioned messages.
    C: aligned sequence minus the identical CNN on the isolated center token.
    A: additional atom-only MLP instead of C, similar parameter count.
    F: full contextual vector, no subtraction. Same trainable parameters as C.
The shared LayerNorm bias cancels exactly in the subtraction. It is kept in
the state_dict for strict transfer and frozen for both C and the F control.
The experimental hooks shuffled and erase are interventions, not train defaults.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

V8 = Path(__file__).resolve().parent.parent / 'smilesgnn-v8'
sys.path.insert(0, str(V8))
import s8paths  # v7 and v6 resolution as in v8
from network import Predictor, Sequence, tokens_for, mix


def flags_for(case):
    if case == 'B':
        return frozenset()
    flags = case.split('+')
    s = frozenset(flags)
    if (len(s) != len(flags) or not s.issubset({'M','L','E','C','A','F'})
            or len(s & {'M','L'})>1 or len(s & {'A','C','F'})>1):
        raise ValueError(f'Invalid ablation {case!r}')
    return s


def graph_states(graph, b):
    """Numerically match Graph.forward with no masks. Tap its intermediate states.

    No changes to v7 or its state_dict. This path is for downstream tasks only.
    """
    valid = b['valid']
    nodes = b['nodes'][valid].long()
    elem = torch.where(nodes[:,0]>0, nodes[:,0]-1, 118)
    local = nodes[:,2:].float()/graph.scale
    offset = valid.sum(1).cumsum(0)-valid.sum(1)
    mol, index = torch.where(b['edges'][:,:,0]>=0)
    ed = b['edges'][mol,index].long()
    uv = ed[:,:2]+offset[mol,None]
    edge_index = torch.cat([uv,uv.flip(1)]).T.contiguous()
    edge_attr = ed[:,2:].repeat(2,1)
    hu = graph.hu
    assert hu.jk == 'last' and hu.num_layers == 5
    h0 = hu.x_embedding1(elem)+hu.x_embedding2(nodes[:,1])
    states = []
    h = h0
    for l, (conv,bn) in enumerate(zip(hu.gnns,hu.batch_norms)):
        h = bn(conv(h,edge_index,edge_attr))
        if l < hu.num_layers-1:
            h = F.relu(h)
        h = F.dropout(h,p=hu.drop_ratio,training=hu.training)
        states.append(h)
    feat = graph.local(local)
    src, dst = edge_index
    neigh = torch.zeros_like(feat).index_add_(0,dst,feat[src])
    degree = feat.new_zeros((len(feat),1)).index_add_(0,dst,feat.new_ones((len(dst),1)))
    g = graph.norm(graph.node(h) + feat + neigh/degree.clamp_min(1).sqrt())
    return g, states, (h0,feat,edge_index,edge_attr,degree)


class ScaleCounts(nn.Module):
    """Nonnegative expected motif counts, not an injective hash or a physical label."""
    def __init__(self, tasks, k=32):
        super().__init__()
        self.maps = nn.ModuleList(nn.Sequential(nn.LayerNorm(300),nn.Linear(300,k)) for _ in range(5))
        self.read = nn.Sequential(nn.Linear(10*k,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,tasks))
        self.gain = nn.Parameter(torch.full((tasks,),.1))

    def summaries(self,states,valid,last=False):
        bidx = torch.where(valid)[0]
        count = valid.sum(1,keepdim=True).clamp_min(1).float()
        for i, module in enumerate(self.maps):
            p = module(states[-1] if last else states[i]).softmax(-1)
            c = p.new_zeros((len(valid),p.size(1))).index_add_(0,bidx,p)
            yield c, torch.cat([torch.log1p(c),torch.sqrt(c/count+1e-8)],dim=1)

    def forward(self, states, valid, last=False):
        features = torch.cat([f for _,f in self.summaries(states,valid,last)],dim=1)
        return self.gain * self.read(features)


class RootEdge(nn.Module):
    """Small two-hop residual in parallel with the intact pretrained backbone."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(300,64)
        self.bond = nn.Embedding(6*3,64)
        self.root = nn.ModuleList(nn.Linear(64,64) for _ in range(2))
        self.near = nn.ModuleList(nn.Linear(64,64,bias=False) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(64) for _ in range(2))
        self.gain = nn.Parameter(torch.tensor(.1))

    def forward(self,h0,feat,edge_index,edge_attr,degree):
        h = self.embed(h0)+feat
        src,dst = edge_index
        scale = 1 + torch.tanh(self.bond(3*edge_attr[:,0]+edge_attr[:,1]))
        for root,near,norm in zip(self.root,self.near,self.norm):
            msgs = near(h[src])*scale
            incoming = torch.zeros_like(h).index_add_(0,dst,msgs)
            h = norm(h+F.gelu(root(h)+incoming/degree.clamp_min(1).sqrt()))
        return self.gain*h


def center_only(seq, emb):
    """Exact one-token forward pass, equivalent to seq(ids_of_length_one,...).

    For the odd, zero-padded dilated kernels of v7, only the center tap can
    see a non-padding token. Keep bias, nonlinearity, residual and final norm.
    """
    x = emb
    for conv in seq.convs:
        assert conv.kernel_size == (5,) and conv.groups == 1 and conv.padding_mode == 'zeros'
        x = x + F.gelu(F.linear(x,conv.weight[:,:,2],conv.bias))
    return seq.norm(x)


class V9(Predictor):
    """Network-only model. B, M, L, M+E, M+A, M+F, M+C, M+E+C are valid cases."""
    def __init__(self, vocab, tasks, case='M+C'):
        super().__init__(vocab,tasks,'P1b')
        self.flags = flags_for(case)
        self.tasks = tasks
        if tasks>1:
            # Same initialization order and shape as s8models.TaskReadout.
            self.query = nn.Parameter(torch.empty(tasks,128))
            nn.init.normal_(self.query,std=128**-.5)
            self.readout = nn.Linear(64,tasks)
            self.residual_scale = nn.Parameter(torch.full((tasks,),.1))
        if self.flags & {'M','L'}:
            self.scales = ScaleCounts(tasks)
        if 'E' in self.flags:
            self.rootedge = RootEdge()
        if self.flags & {'C','A','F'}:
            # The same gate and projection occur in all three context ablations.
            self.ctx_gate = nn.Linear(128,1)
            nn.init.constant_(self.ctx_gate.bias,-2.)
            self.ctx_proj = nn.Linear(128,64,bias=False)
            if 'A' in self.flags:
                self.extra_atom = nn.Sequential(nn.Linear(64,480),nn.GELU(),nn.Linear(480,64),nn.LayerNorm(64))
            else:
                self.seq = Sequence(vocab)
                self.seq.emb = self.emb
                self.seq.norm.bias.requires_grad_(False)

    def forward(self, b, view, *, erase=False, shuffled=None):
        valid = b['valid']
        g, states, raw = graph_states(self.graph,b)
        if hasattr(self,'rootedge'):
            g = g + self.rootedge(*raw)
        graph = g.new_zeros((*valid.shape,64))
        graph[valid] = g
        ids,pos,ring = tokens_for(b,view)
        emb = self.emb(ids.gather(1,pos))
        atoms = self.atom(emb)
        if hasattr(self,'ctx_proj') and not erase:
            if 'A' in self.flags:
                delta = self.extra_atom(emb)
            else:
                delta = self.seq(ids,pos,ring)[0]
                if 'C' in self.flags:
                    delta = delta - center_only(self.seq,emb)
            if shuffled is not None:
                if shuffled.shape!=valid.shape:
                    raise ValueError('Expected one permutation per molecule.')
                want = torch.arange(valid.size(1),device=valid.device).expand_as(shuffled)
                if not (torch.equal(shuffled.sort(1).values,want) and torch.equal(valid.gather(1,shuffled),valid)):
                    raise ValueError('Permutations must preserve valid nodes, within each molecule.')
                delta = delta.gather(1,shuffled[...,None].expand_as(delta))
            gate = torch.sigmoid(self.ctx_gate(torch.cat([graph,atoms],dim=-1)))
            atoms = atoms + gate*self.ctx_proj(torch.cat([delta,graph*delta],dim=-1))
        h = self.fusion(mix(graph,atoms))
        count = valid.sum(1,keepdim=True).float()
        total = (h*valid[...,None]).sum(1)
        x = torch.cat([total/count,total/count.sqrt(),h.masked_fill(~valid[...,None],-torch.inf).amax(1),
                       self.pairs(h,b['bins'])],dim=1)
        z = self.head(x)
        if self.tasks>1:
            keys = torch.cat([graph,atoms],dim=-1)
            scores = (keys @ self.query.T).masked_fill(~valid[...,None],-torch.inf)
            pooled = scores.softmax(dim=1).transpose(1,2) @ atoms
            residual = (pooled*self.readout.weight).sum(-1)+self.readout.bias
            z = z + self.residual_scale*residual
        if hasattr(self,'scales'):
            z = z + self.scales(states,valid,last='L' in self.flags)
        return z
