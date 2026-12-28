"""P1 atom controls and P2 joint pretraining. Ground truth distances are never CNN inputs."""
import sys

import torch
from torch import nn
from torch.nn import functional as F

from corpus import HERE, V3

sys.path.insert(0, str(HERE.parent/'smilesgnn-v6'))
sys.path.insert(0, str(V3/'vendor'))
from model import DistancePool
from pretrained_gnn import HuGNNBackbone

PRE = ('joint','graph','sequence','independent','no_distance','no_consistency')
CASES = ('P1a','P1b','P1c','P1d','P1s')
HU = V3/'ckpt/hu_multi.pt'


def tokens_for(b, view, mask=None):
    rows = torch.arange(len(view), device=view.device)
    ids, pos, ring = (b[k][rows,view].long() for k in ('ids','pos','ring'))
    if mask is not None:
        # Padded positions also point to token zero. Accumulate rather than overwrite.
        chosen = torch.zeros_like(ids).scatter_add_(1, pos, (mask & b['valid']).long())
        ids = ids.masked_fill(chosen.bool(), 2)
    return ids, pos, ring


class Sequence(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 64, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(64,64,5,padding=2*k,dilation=k) for k in (1,2,4))
        self.norm = nn.LayerNorm(64)

    def forward(self, ids, pos, ring, need_plain=False):
        valid = ids.ne(0).unsqueeze(1)
        x = self.emb(ids).transpose(1,2)
        for conv in self.convs[:2]:
            x = (x + F.gelu(conv(x))) * valid

        def read(h):
            z = (h + F.gelu(self.convs[2](h))) * valid
            return self.norm(z.transpose(1,2).gather(1,pos[...,None].expand(-1,-1,64)))

        # Token id is the same for all rings. Mate indices carry no ring numbering.
        # Only reconstruction and downstream tasks see explicit closure pointers.
        mate = x.gather(2,(ring-1).clamp_min(0)[:,None].expand(-1,64,-1))
        mix = x + .5 * mate * ring.gt(0)[:,None]
        return read(mix), read(x) if need_plain else None


class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.hu = HuGNNBackbone(300,5,drop_ratio=.1)
        self.local = nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,64))
        self.node = nn.Sequential(nn.Linear(300,128),nn.GELU(),nn.Linear(128,64))
        self.norm = nn.LayerNorm(64)
        self.register_buffer('scale',torch.tensor([3,4,1,1,6,6,1,1.]))

    def forward(self,b,mask=None):
        valid = b['valid']
        nodes = b['nodes'][valid].long()
        elem = (nodes[:,0]-1).clamp_min(0)
        x = torch.stack([torch.where(nodes[:,0]>0,elem,118),nodes[:,1]],1)
        local = nodes[:,2:].float()/self.scale
        if mask is not None:
            hidden = mask[valid]
            x[hidden,0] = 119
            x[hidden,1] = 0
            local = local.masked_fill(hidden[:,None],0)
        offset = valid.sum(1).cumsum(0)-valid.sum(1)
        mol, edge = torch.where(b['edges'][:,:,0]>=0)
        e = b['edges'][mol,edge].long()
        uv = e[:,:2]+offset[mol,None]
        edge_index = torch.cat([uv,uv.flip(1)]).T.contiguous()
        edge_attr = e[:,2:].repeat(2,1)
        h = self.hu(x,edge_index,edge_attr)
        # Reconstruction is scored only at masked nodes. Give them the
        # unmasked neighbours' properties, never their own hidden properties.
        features = self.local(local)
        src, dst = edge_index
        neighbours = torch.zeros_like(features).index_add_(0, dst, features[src])
        degree = features.new_zeros((len(features),1)).index_add_(
            0, dst, features.new_ones((len(dst),1)))
        z = self.norm(self.node(h) + features + neighbours / degree.clamp_min(1).sqrt())
        out = z.new_zeros((*valid.shape,64))
        out[valid] = z
        return out


def mix(g,s):
    return torch.cat([g,s,g*s],-1)


class DistanceTask(nn.Module):
    """Predict four topological distance bands from contextual sequence vectors only."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(64, 4*16*2)
        self.bias = nn.Parameter(torch.zeros(4))

    def logits(self,s):
        x = self.project(s).view(len(s),s.size(1),4,2,16).transpose(1,2)
        l,r = x.unbind(dim=3)
        out = l @ r.transpose(-1,-2)
        return (out+out.transpose(-1,-2))/8 + self.bias[None,:,None,None]

    def forward(self,s,pos,b):
        pred = self.logits(s)
        d = b['bins'].long()
        err = F.cross_entropy(pred,d-1,ignore_index=-1,reduction='none')
        # Add a matched contrast among pairs far apart in token space. Match
        # unordered element pair and gap band, balancing short vs long paths.
        gap = (pos[:,:,None]-pos[:,None,:]).abs()
        elems = b['nodes'][:,:,0].long()
        low = torch.minimum(elems[:,:,None],elems[:,None,:])
        high = torch.maximum(elems[:,:,None],elems[:,None,:])
        key = 3*(low*120+high) + (gap>=12).long() + (gap>=24).long()
        short = ((gap>=6) & (d==1)).float()
        far = ((gap>=6) & (d>=3)).float()
        counts = torch.zeros((2,120*120*3),device=s.device)
        counts.scatter_add_(1,key.flatten()[None].expand(2,-1),torch.stack([short,far]).flatten(1))
        a,c = counts[:,key].unbind(0)
        both = torch.minimum(a,c)
        weights = both * (short/a.clamp_min(1) + far/c.clamp_min(1))
        return err.sum()/d.gt(0).sum().clamp_min(1) + (weights*err).sum()/weights.sum().clamp_min(1)


ENV = (119,7,6,2,2,8)  # element, formal charge, H, aromatic, ring, degree


def environment(logits, node, selected):
    truth = node[selected].long()
    targets = [truth[:,0],(truth[:,2]+3).clamp(0,6),truth[:,3].clamp_max(5),
               truth[:,4],truth[:,5],truth[:,6].clamp_max(7)]
    return torch.stack([F.cross_entropy(z,y) for z,y in zip(logits[selected].split(ENV,-1),targets)]).mean()


class Pretrain(nn.Module):
    def __init__(self,vocab,mode):
        super().__init__()
        if mode not in PRE:
            raise ValueError(mode)
        self.mode = mode
        if mode!='sequence':
            self.graph = Graph()
        if mode!='graph':
            self.seq = Sequence(vocab)
            if mode!='no_distance':
                self.dist = DistanceTask()
        if mode in ('joint','no_distance','no_consistency'):
            self.both = nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Linear(128,sum(ENV)))
        else:
            if mode!='sequence':
                self.only_g = nn.Linear(64,sum(ENV))
            if mode!='graph':
                self.only_s = nn.Linear(64,sum(ENV))

    def forward(self,b):
        valid = b['valid']
        u = torch.rand(valid.shape,device=valid.device).masked_fill(~valid,2)
        selected = (u<.15) | u.eq(u.amin(1,keepdim=True))
        terms = {}
        if hasattr(self,'graph'):
            g = self.graph(b,selected)
        if hasattr(self,'seq'):
            n = len(valid)
            # Always pair the canonical and a randomized traversal, not the same index twice.
            v0 = torch.zeros(n,device=valid.device,dtype=torch.long)
            v1 = torch.randint(1,b['ids'].size(1),(n,),device=valid.device)
            views = [tokens_for(b,v,selected) for v in (v0,v1)]
            h, plain = self.seq(*(torch.cat([a,c]) for a,c in zip(*views)),need_plain=hasattr(self,'dist'))
            s,t = h.chunk(2)
            if hasattr(self,'dist'):
                # No ring pointer or graph state in the predictions of this head.
                terms['distance'] = .5*sum(self.dist(f,v[1],b) for f,v in zip(plain.chunk(2),views))
            if self.mode!='no_consistency':
                use = valid & ~selected & (views[0][0]!=views[1][0]).any(1,keepdim=True)
                terms['consistency'] = ((1-F.cosine_similarity(s,t,dim=-1))*use).sum()/use.sum().clamp_min(1)
            s = (s+t)/2
        if hasattr(self,'both'):
            rec = [self.both(mix(g,s))]
        else:
            rec = []
            if hasattr(self,'only_g'):
                rec.append(self.only_g(g))
            if hasattr(self,'only_s'):
                rec.append(self.only_s(s))
        terms['environment'] = sum(environment(z,b['nodes'],selected) for z in rec)/len(rec)
        total = terms['environment'] + .5*terms.get('distance',0.) + .1*terms.get('consistency',0.)
        return total, terms


class Predictor(nn.Module):
    def __init__(self,vocab,tasks,case):
        super().__init__()
        if case not in CASES:
            raise ValueError(case)
        self.case = case
        if case!='P1s':
            self.graph = Graph()
            self.pairs = DistancePool(128)
        if case in ('P1a','P1b'):
            if case=='P1b':
                self.emb = nn.Embedding(vocab,64,padding_idx=0)
            hidden = 480 if case=='P1b' else 480+vocab//2
            self.atom = nn.Sequential(nn.Linear(64,hidden),nn.GELU(),nn.Linear(hidden,64),nn.LayerNorm(64))
        else:
            self.seq = Sequence(vocab)
        self.fusion = nn.Sequential(nn.Linear(64 if case=='P1s' else 192,128),nn.GELU(),nn.Dropout(.1))
        size = 384 if case=='P1s' else 480
        self.head = nn.Sequential(nn.BatchNorm1d(size),nn.Dropout(.25),nn.Linear(size,192),
                                  nn.BatchNorm1d(192),nn.GELU(),nn.Dropout(.4),nn.Linear(192,tasks))

    def forward(self,b,view):
        if hasattr(self,'graph'):
            g = self.graph(b)
        if self.case=='P1a':
            s = self.atom(g)
        else:
            ids,pos,ring = tokens_for(b,view)
            s = (self.atom(self.emb(ids.gather(1,pos))) if self.case=='P1b'
                 else self.seq(ids,pos,ring)[0])
        x = self.fusion(s if self.case=='P1s' else mix(g,s))
        keep = b['valid']
        count = keep.sum(1,keepdim=True).float()
        total = (x*keep[...,None]).sum(1)
        parts = [total/count,total/count.sqrt(),x.masked_fill(~keep[...,None],-torch.inf).amax(1)]
        if self.case!='P1s':
            parts.append(self.pairs(x,b['bins']))
        return self.head(torch.cat(parts,1))
