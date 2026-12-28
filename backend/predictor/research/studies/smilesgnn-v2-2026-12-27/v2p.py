"""Exploratory H6: pretrained Hu et al. GIN (supervised + masking) as an extra graph view.

Kept outside v2lib.py so that runs in progress are untouched. `run_p.py` monkey-patches v2lib (featuriser and
model class) and then executes run.py unchanged.
  views letters: s, g, e as in v2lib; p = Hu GIN initialised from the released checkpoint;
                 r = same architecture, random initialisation (control: architecture without pretraining).
"""
import copy
import dataclasses
import torch
import torch.nn as nn
import v2lib as L
from torch_geometric.nn import global_mean_pool
from research.legacy_backend.pretrained_gnn import HuGNNBackbone, mol_to_graph_hu2020

CKPT = f"{L.ROOT}/data/pretrained_gnns/supervised_masking.pth"
HU_DIM = 300


def _attach(d, smi):
    h = mol_to_graph_hu2020(smi)
    assert h is not None and h.x.size(0) == d.x.size(0), f"atom count mismatch for {smi}"
    d.hu_x, d.hu_edge_index, d.hu_edge_attr = h.x, h.edge_index, h.edge_attr


_orig_featurise = L.featurise


def featurise_p(smi, tok):
    f = _orig_featurise(smi, tok)
    if f is not None and not hasattr(f[0], "hu_x"):
        _attach(f[0], smi)
    return f


class V2P(L.V2):
    def __init__(self, cfg, nf, ef, vocab):
        v = cfg.views
        super().__init__(dataclasses.replace(cfg, views=v.replace("p", "").replace("r", "")), nf, ef, vocab)
        assert cfg.fusion == "concat", "xattn is not defined for the pretrained view"
        self.fcfg = cfg
        self.hu = HuGNNBackbone(HU_DIM, 5, drop_ratio=0.5, jk="last")
        if "p" in v:
            ck = torch.load(CKPT, map_location="cpu")
            missing, unexpected = self.hu.load_state_dict(ck, strict=False)
            assert not unexpected and set(missing) <= {f"gnns.{i}.eps" for i in range(5)}, (missing, unexpected)
            assert torch.equal(self.hu.x_embedding1.weight, ck["x_embedding1.weight"]), "checkpoint did not load"
        width = (cfg.d if "s" in v else 0) + (96 * 3 * 2 if "g" in v else 0) + (128 if "e" in v else 0) + HU_DIM
        self.head = self._build_predictor_head(input_dim=width, hidden_dim=96, dropout=cfg.dropout, output_dim=L.T_ALL)

    def forward(self, data, ids, msk, ecfp):
        v, parts = self.fcfg.views, []
        if "s" in v:
            enc = self.smiles_encoder
            t = enc.token_embedding(ids) + enc.pos_encoder[: ids.size(1)].unsqueeze(0)
            t = enc.transformer(t, src_key_padding_mask=(msk == 0))
            m = msk.unsqueeze(-1).float()
            parts.append(enc.output_norm((t * m).sum(1) / m.sum(1).clamp(min=1.0)))
        if "g" in v:
            parts.append(self.encode_graph(data))
        if "e" in v:
            parts.append(self.ecfp_mlp(ecfp.float()))
        parts.append(global_mean_pool(self.hu(data.hu_x, data.hu_edge_index, data.hu_edge_attr), data.batch))
        return torch.clamp(self.head(torch.cat(parts, dim=1)), -20.0, 20.0)


def install():
    L.featurise = featurise_p
    L.V2 = V2P
