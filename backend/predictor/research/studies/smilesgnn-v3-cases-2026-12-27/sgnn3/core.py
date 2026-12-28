"""SMILESGNN v3 core: portable data loading, multi-view featurisation, model, training, evaluation.

Self-contained: reads frozen splits from data/splits/*.csv (no TDC / DeepChem needed) and uses the four
vendored legacy modules in vendor/. One 14-column target space [hERG, 12 Tox21 tasks, ClinTox]; a run only
receives loss on the columns of the datasets it trains on.

View letters (cfg.views):
  s  SMILES token Transformer            g  GATv2 graph encoder (v1)       n  GINE graph, SUM readout (counts)
  m  GINE graph, MEAN readout (control)  e  MLP on ECFP4 counts            b  "anchor bank": multi-fingerprint + RDKit descriptors
  c  frozen external embedding (ChemBERTa etc., see embed_ext.py)
  p  Hu et al. GIN, released pretrained weights   r  same architecture, random init (control)
  q  Hu GIN initialised from a checkpoint made by pretrain_ecfp.py (cfg.pt_path)
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
import warnings
import zlib
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BUNDLE, "vendor"))
SPLITS = os.environ.get("SGNN3_SPLITS", os.path.join(BUNDLE, "data", "splits"))

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.nn import GATv2Conv, GINEConv, JumpingKnowledge, global_add_pool, global_max_pool, global_mean_pool  # noqa: E402

from graph_data import get_feature_dims, smiles_to_pyg_data  # noqa: E402  (vendored)
from graph_models_hybrid import SimpleSMILESEncoder  # noqa: E402  (vendored)
from pretrained_gnn import HuGNNBackbone, mol_to_graph_hu2020  # noqa: E402  (vendored)
from smiles_tokenizer import create_tokenizer_from_smiles  # noqa: E402  (vendored)

TOX21 = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
COLS = {"herg": [0], "tox21": list(range(1, 13)), "clintox": [13]}
DSID = {"herg": 0, "tox21": 1, "clintox": 2}
T_ALL = 14
L_MAX = 160
N_VAR = 10           # random SMILES per molecule (index 0 = canonical)
ECFP_DIM = 2048
HU_DIM = 300
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_ECFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP_DIM)
_ECFP3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_FCFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
BANK_FP_DIM = 2048 + 1024 + 1024 + 167


def hu_checkpoint() -> str:
    for p in (os.environ.get("SGNN3_HU_CKPT", ""), os.path.join(BUNDLE, "data", "pretrained_gnns", "supervised_masking.pth"),
              os.path.join(BUNDLE, "..", "..", "..", "..", "..", "data", "pretrained_gnns", "supervised_masking.pth")):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("supervised_masking.pth not found: put it in data/pretrained_gnns/ or set SGNN3_HU_CKPT")


# ------------------------------------------------------------------ chemistry helpers
def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCH = rdMolStandardize.Uncharger()
_NORM = rdMolStandardize.Normalizer()
_STD: dict = {}


def standardise(smi):
    """Normalise, keep the largest organic fragment, neutralise charges (permanent charges stay)."""
    if smi in _STD:
        return _STD[smi]
    out = None
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            m = _UNCH.uncharge(_LFC.choose(_NORM.normalize(m)))
            Chem.SanitizeMol(m)
            out = Chem.MolToSmiles(m)
    except Exception:
        out = None
    _STD[smi] = out
    return out


# ------------------------------------------------------------------ data
def _read(name, split, cols):
    df = pd.read_csv(f"{SPLITS}/{name}_{split}.csv")
    Y = np.full((len(df), T_ALL), np.nan, dtype=np.float32)
    for c, j in cols.items():
        Y[:, j] = df[c].values
    return df.smiles.tolist(), Y


def load_data(clintox_fold=0, datasets=("herg", "tox21", "clintox")):
    """clintox_fold >= 0: standardised 5-fold scaffold CV (CTS5); -1: the SMILESGNN paper's raw scaffold split."""
    out = {}
    if "herg" in datasets:
        out["herg"] = {s: _read("herg", s, {"y": 0}) for s in ("train", "val", "test")}
    if "tox21" in datasets:
        out["tox21"] = {s: _read("tox21", s, {t: 1 + i for i, t in enumerate(TOX21)}) for s in ("train", "val", "test")}
    if "clintox" in datasets:
        pre = "clintox_paper" if clintox_fold < 0 else f"clintox_cts5_f{clintox_fold}"
        out["clintox"] = {s: _read(pre, s, {"y": 13}) for s in ("train", "val", "test")}
    return out


def leakage_guard(data, names, against=None):
    """For each dataset: standardised parents of every other dataset's val/test molecules."""
    blocked = {n: set() for n in names}
    for n in names:
        for m in (against or names):
            if m == n or m not in data:
                continue
            for sp in ("val", "test"):
                blocked[n] |= {standardise(s) for s in data[m][sp][0]} - {None}
    return blocked


def make_items(data, split, names, blocked=None):
    items, removed = [], 0
    for n in names:
        smiles, Y = data[n][split]
        for s, y in zip(smiles, Y):
            if blocked is not None and standardise(s) in blocked[n]:
                removed += 1
                continue
            items.append((s, y, n))
    return items, removed


# ------------------------------------------------------------------ featurisation
ALPHABET = "CNOSPFIBrclnosp[]()=#-+\\/@.%0123456789HaeiAgKLMRTVWXYZdfhkmtuyz*:"


def build_tokenizer():
    """Fixed vocabulary built from a synthetic corpus, independent of every dataset (no vocabulary exposure of val/test).
    The vendored tokenizer reads a run of digits as ONE token, so the corpus lists the numbers 0-99 separately."""
    corpus = ["".join(sorted(c for c in set(ALPHABET) if not c.isdigit()))] + [f"C{n}" for n in range(100)]
    return create_tokenizer_from_smiles(corpus, vocab_size=400, max_length=L_MAX, min_freq=1)


def random_variants(m, key, n=N_VAR):
    rng = np.random.RandomState(zlib.crc32(key.encode()) & 0x7FFFFFFF)
    out = [Chem.MolToSmiles(m)]
    for _ in range(n):
        out.append(Chem.MolToSmiles(Chem.RenumberAtoms(m, rng.permutation(m.GetNumAtoms()).tolist()), canonical=False))
    return out


_BASE: dict = {}
_BANK: dict = {}


def featurise(smi, tok):
    """(graph with Hu attributes, int16 tokens (N_VAR+1, L), float16 log1p ECFP4 counts) or None."""
    if smi in _BASE:
        return _BASE[smi]
    m = Chem.MolFromSmiles(smi)
    d = smiles_to_pyg_data(smi, label=0.0) if m is not None else None
    hu = mol_to_graph_hu2020(smi) if m is not None else None
    if m is None or d is None or hu is None or hu.x.size(0) != d.x.size(0):
        _BASE[smi] = None
        return None
    d.hu_x, d.hu_edge_index, d.hu_edge_attr = hu.x, hu.edge_index, hu.edge_attr
    ids = np.array([tok.encode(v)[0] for v in random_variants(m, smi)], dtype=np.int16)
    ecfp = np.log1p(_ECFP.GetCountFingerprintAsNumPy(m).astype(np.float32)).astype(np.float16)
    _BASE[smi] = (d, ids, ecfp)
    return _BASE[smi]


def bank_features(smi):
    """Multi-fingerprint block (ECFP6 counts, FCFP4 counts, atom-pair counts, MACCS) and RDKit 2D descriptors."""
    if smi in _BANK:
        return _BANK[smi]
    m = Chem.MolFromSmiles(smi)
    fp = np.concatenate([np.log1p(g.GetCountFingerprintAsNumPy(m).astype(np.float32)) for g in (_ECFP3, _FCFP, _AP)]
                        + [np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)]).astype(np.float16)
    desc = []
    for _, f in Descriptors._descList:
        try:
            desc.append(float(f(m)))
        except Exception:
            desc.append(0.0)
    desc = np.clip(np.nan_to_num(np.array(desc, dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6).astype(np.float32)
    _BANK[smi] = (fp, desc)
    return _BANK[smi]


class Pool:
    """Molecules with graphs on the CPU and token / fingerprint / label tensors on the device."""

    def __init__(self, items, tok, need="", ext=None):
        graphs, T, E, Y, ds, FP, DS, X = [], [], [], [], [], [], [], []
        for smi, y, name in items:
            f = featurise(smi, tok)
            if f is None or ("c" in need and (ext is None or smi not in ext)):
                continue
            d = copy.copy(f[0])
            d.idx = torch.tensor([len(graphs)])
            graphs.append(d)
            T.append(f[1]); E.append(f[2]); Y.append(y); ds.append(name)
            if "b" in need:
                bf = bank_features(smi); FP.append(bf[0]); DS.append(bf[1])
            if "c" in need:
                X.append(ext[smi])
        self.n, self.graphs = len(graphs), graphs
        self.TOK = torch.tensor(np.stack(T), dtype=torch.int16, device=DEV)
        self.ECFP = torch.tensor(np.stack(E), dtype=torch.float16, device=DEV)
        self.Y = torch.tensor(np.stack(Y), dtype=torch.float32, device=DEV)
        self.ds = np.array(ds)
        self.DSID = torch.tensor([DSID[d] for d in ds], dtype=torch.long, device=DEV)
        self.FPB = torch.tensor(np.stack(FP), dtype=torch.float16, device=DEV) if FP else None
        self.DESC_RAW = np.stack(DS) if DS else None
        self.DESC = None
        self.EXT = torch.tensor(np.stack(X), dtype=torch.float16, device=DEV) if X else None

    def set_desc(self, qt):
        if self.DESC_RAW is not None:
            self.DESC = torch.tensor(qt.transform(self.DESC_RAW).astype(np.float32), dtype=torch.float16, device=DEV)

    def inputs(self, idx, k=None):
        """ids, mask and the dict of vector inputs for pool rows idx (k: SMILES variant per row, default canonical)."""
        ids = self.TOK[idx, k if k is not None else torch.zeros_like(idx)].long()
        X = {"ecfp": self.ECFP[idx].float()}
        if self.FPB is not None:
            X["bank"] = torch.cat([self.FPB[idx].float(), self.DESC[idx].float()], dim=1)
        if self.EXT is not None:
            X["ext"] = self.EXT[idx].float()
        return ids, (ids != 0).long(), X


def fit_desc_transform(train: Pool, *pools: Pool):
    """Quantile-normalise RDKit descriptors with statistics from the training pool only."""
    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100000, random_state=0).fit(train.DESC_RAW)
    for p in (train, *pools):
        p.set_desc(qt)


def load_ext(path):
    z = np.load(path, allow_pickle=True)
    return {s: v for s, v in zip(z["smiles"].tolist(), z["X"])}


# ------------------------------------------------------------------ config
@dataclass
class Cfg:
    name: str
    views: str = "e"
    aug: bool = False            # random-SMILES augmentation of the s view while training
    tta: int = 0                 # extra random SMILES averaged at evaluation time
    d: int = 96                  # sequence model width
    seq_layers: int = 2
    dropout: float = 0.4         # head and vector-MLP dropout
    enc_dropout: float = 0.4     # dropout inside the s / g / n / m encoders
    hu_drop: float = 0.5         # dropout inside the Hu GIN (p / r / q)
    lr: float = 5e-4
    bb_mult: float = 1.0         # learning-rate multiplier of the Hu GIN backbone (0 = frozen)
    wd: float = 1e-4
    bs: int = 64
    epochs: int = 60
    patience: int = 10
    sched: str = "none"          # none | cos (cosine with 200-step warm-up)
    ema: float = 0.0             # weight-average decay (0 = off)
    posw: bool = False
    fusion: str = "concat"       # concat | anchor (logit = anchor logit + gate * rest logit)
    aux: float = 0.0             # weight of per-view auxiliary losses
    view_drop: float = 0.0       # probability to blank a whole non-anchor view per sample (training only)
    joint_mode: str = "plain"    # plain | pcgrad (only matters with several datasets)
    pt_path: str = ""            # checkpoint for view q
    ext_name: str = "chemberta"  # embedding file for view c
    note: str = ""


# ------------------------------------------------------------------ model
def mlp_head(inp, hid, drop, out):
    return nn.Sequential(nn.Linear(inp, hid * 2), nn.BatchNorm1d(hid * 2), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(hid * 2, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(hid, hid // 2), nn.BatchNorm1d(hid // 2), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(hid // 2, out))


class VecMLP(nn.Module):
    def __init__(self, inp, hid, drop, out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class GATEnc(nn.Module):
    """The v1 graph encoder: 3 x GATv2 (4 heads) + LayerNorm + residual, jumping knowledge (cat), mean+max readout."""

    def __init__(self, nf, ef, drop, hid=96, layers=3):
        super().__init__()
        self.drop = drop
        self.node = nn.Linear(nf, hid); self.edge = nn.Linear(ef, hid)
        self.convs = nn.ModuleList([GATv2Conv(hid, hid // 4, heads=4, edge_dim=hid, dropout=drop, add_self_loops=True, share_weights=False, residual=False) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.jk = JumpingKnowledge("cat", channels=hid, num_layers=layers)
        self.out_dim = hid * layers * 2

    def forward(self, b):
        x = F.dropout(F.relu(self.node(b.x)), self.drop, self.training)
        ea = F.relu(self.edge(b.edge_attr)); res, outs = x, []
        for conv, norm in zip(self.convs, self.norms):
            xn = F.dropout(F.relu(norm(conv(x, b.edge_index, edge_attr=ea))), self.drop, self.training) + res
            res = x = xn; outs.append(x)
        h = self.jk(outs)
        return torch.cat([global_mean_pool(h, b.batch), global_max_pool(h, b.batch)], dim=1)


class GINEEnc(nn.Module):
    """Count-aware graph encoder: GINE message passing (sum aggregation) and a SUM (or MEAN, as control) readout.
    Sum aggregation is injective on multisets (Xu et al. 2019); mean and max are not."""

    def __init__(self, nf, ef, drop, readout="sum", hid=96, layers=3):
        super().__init__()
        self.drop, self.readout = drop, readout
        self.node = nn.Linear(nf, hid)
        self.convs = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(hid, hid * 2), nn.ReLU(), nn.Linear(hid * 2, hid)), train_eps=True, edge_dim=ef) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.jk = JumpingKnowledge("cat", channels=hid, num_layers=layers)
        self.pool_norm = nn.BatchNorm1d(hid * layers) if readout == "sum" else None
        self.out_dim = hid * layers * 2 if readout == "sum" else hid * layers

    def forward(self, b):
        x = F.dropout(F.relu(self.node(b.x)), self.drop, self.training)
        res, outs = x, []
        for conv, norm in zip(self.convs, self.norms):
            xn = F.dropout(F.relu(norm(conv(x, b.edge_index, b.edge_attr))), self.drop, self.training) + res
            res = x = xn; outs.append(x)
        h = self.jk(outs)
        if self.readout == "sum":
            return torch.cat([self.pool_norm(global_add_pool(h, b.batch)), global_mean_pool(h, b.batch)], dim=1)
        return global_mean_pool(h, b.batch)


class HuEnc(nn.Module):
    """Hu et al. 5-layer GIN (300-d). mode p: released pretrained weights, r: random init, q: pretrain_ecfp.py checkpoint."""

    def __init__(self, mode, drop, pt_path=""):
        super().__init__()
        self.net = HuGNNBackbone(HU_DIM, 5, drop_ratio=drop, jk="last")
        self.out_dim = HU_DIM
        if mode in ("p", "q"):
            path = hu_checkpoint() if mode == "p" else pt_path
            ck = torch.load(path, map_location="cpu")
            ck = ck.get("backbone", ck) if isinstance(ck, dict) else ck
            missing, unexpected = self.net.load_state_dict(ck, strict=False)
            assert not unexpected and set(missing) <= {f"gnns.{i}.eps" for i in range(5)}, (missing, unexpected)
            assert torch.equal(self.net.x_embedding1.weight, ck["x_embedding1.weight"]), "checkpoint did not load"

    def forward(self, b):
        return global_mean_pool(self.net(b.hu_x, b.hu_edge_index, b.hu_edge_attr), b.batch)


class V3(nn.Module):
    def __init__(self, cfg: Cfg, nf, ef, vocab, bank_dim=0, ext_dim=0):
        super().__init__()
        self.cfg, v = cfg, cfg.views
        self.enc = nn.ModuleDict()
        if "s" in v:
            self.enc["s"] = SimpleSMILESEncoder(vocab_size=vocab, d_model=cfg.d, nhead=4, num_layers=cfg.seq_layers, dim_feedforward=2 * cfg.d, dropout=cfg.enc_dropout, max_seq_len=L_MAX)
        if "g" in v:
            self.enc["g"] = GATEnc(nf, ef, cfg.enc_dropout)
        if "n" in v:
            self.enc["n"] = GINEEnc(nf, ef, cfg.enc_dropout, "sum")
        if "m" in v:
            self.enc["m"] = GINEEnc(nf, ef, cfg.enc_dropout, "mean")
        for letter in "prq":
            if letter in v:
                self.enc[letter] = HuEnc(letter, cfg.hu_drop, cfg.pt_path)
        if "e" in v:
            self.enc["e"] = VecMLP(ECFP_DIM, 512, cfg.dropout)
        if "b" in v:
            self.enc["b"] = VecMLP(bank_dim, 512, cfg.dropout)
        if "c" in v:
            self.enc["c"] = VecMLP(ext_dim, 512, cfg.dropout)
        self.order = [k for k in "sgnmprqebc" if k in self.enc]
        dims = {k: (cfg.d if k == "s" else self.enc[k].out_dim if hasattr(self.enc[k], "out_dim") else 128) for k in self.order}
        self.anchor = next((k for k in "ebc" if k in self.enc), None)
        self.fused = cfg.fusion == "anchor" and self.anchor is not None and len(self.order) > 1
        if self.fused:
            rest = [k for k in self.order if k != self.anchor]
            self.head_anchor = mlp_head(dims[self.anchor], 96, cfg.dropout, T_ALL)
            self.head_rest = mlp_head(sum(dims[k] for k in rest), 96, cfg.dropout, T_ALL)
            self.gate = nn.Parameter(torch.full((T_ALL,), -2.0))  # sigmoid(-2) = 0.12 at start
        else:
            self.head = mlp_head(sum(dims.values()), 96, cfg.dropout, T_ALL)
        self.aux_heads = nn.ModuleDict({k: nn.Linear(dims[k], T_ALL) for k in self.order}) if cfg.aux > 0 else None

    def views(self, b, ids, msk, X):
        out = {}
        for k in self.order:
            if k == "s":
                out[k] = self.enc[k](ids, msk)
            elif k in "gnmprq":
                out[k] = self.enc[k](b)
            elif k == "e":
                out[k] = self.enc[k](X["ecfp"])
            elif k == "b":
                out[k] = self.enc[k](X["bank"])
            else:
                out[k] = self.enc[k](X["ext"])
        return out

    def forward(self, b, ids, msk, X, return_aux=False):
        vs = self.views(b, ids, msk, X)
        feats = dict(vs)
        if self.training and self.cfg.view_drop > 0:
            for k in self.order:
                if k != self.anchor:
                    keep = (torch.rand(vs[k].size(0), 1, device=vs[k].device) >= self.cfg.view_drop).float()
                    feats[k] = vs[k] * keep
        if self.fused:
            rest = torch.cat([feats[k] for k in self.order if k != self.anchor], dim=1)
            z = self.head_anchor(feats[self.anchor]) + torch.sigmoid(self.gate) * self.head_rest(rest)
        else:
            z = self.head(torch.cat([feats[k] for k in self.order], dim=1))
        z = torch.clamp(z, -20.0, 20.0)
        if return_aux:
            return z, ({k: self.aux_heads[k](vs[k]) for k in self.order} if self.aux_heads is not None else {})
        return z


# ------------------------------------------------------------------ training
def masked_loss(z, y, posw=None):
    m = ~torch.isnan(y)
    l = F.binary_cross_entropy_with_logits(z, torch.nan_to_num(y), reduction="none", pos_weight=posw) * m
    return (l.sum(0) / m.sum(0).clamp(min=1))[m.any(0)].mean()


def pos_weights(pool, cols):
    pw = torch.ones(T_ALL, device=DEV)
    for c in cols:
        v = pool.Y[:, c][~torch.isnan(pool.Y[:, c])]
        pos, neg = float((v == 1).sum()), float((v == 0).sum())
        if pos > 0:
            pw[c] = min(5.0, max(1.0, (neg / pos) ** 0.5))
    return pw


def auroc(y, p):
    ok = ~np.isnan(y)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() and len(set(y[ok])) > 1 else float("nan")


def score(name, Y, P):
    if name == "herg":
        return auroc(Y[:, 0], P[:, 0])
    if name == "clintox":
        return auroc(Y[:, 13], P[:, 13])
    return float(np.nanmean([auroc(Y[:, c], P[:, c]) for c in COLS["tox21"]]))


def pool_scores(pool, P, names):
    Y = pool.Y.cpu().numpy()
    return {n: score(n, Y[pool.ds == n], P[pool.ds == n]) for n in names}


@torch.no_grad()
def predict(model, pool, tta=0, bs=256):
    model.eval()
    out = torch.zeros(pool.n, T_ALL, device=DEV)
    ks = range(tta + 1) if "s" in model.cfg.views else range(1)
    for b in DataLoader(pool.graphs, batch_size=bs):
        b = b.to(DEV); idx = b.idx.view(-1); acc = 0
        for k in ks:
            ids, msk, X = pool.inputs(idx, torch.full_like(idx, k))
            acc = acc + torch.sigmoid(model(b, ids, msk, X))
        out[idx] = acc / len(ks)
    return out.cpu().numpy()


def dead_parameters(model, b, pool):
    model.train()
    idx = b.idx.view(-1); ids, msk, X = pool.inputs(idx)
    model.zero_grad()
    z, aux = model(b, ids, msk, X, return_aux=True)
    (z.sum() + sum(a.sum() for a in aux.values())).backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    model.zero_grad()
    return dead


class EMA:
    def __init__(self, model, decay):
        self.m, self.decay = copy.deepcopy(model).eval(), decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.m.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for be, b in zip(self.m.buffers(), model.buffers()):
            be.copy_(b)


def pcgrad_step(model, losses):
    """Project each task gradient off the others it conflicts with (Yu et al. 2020), then sum into .grad."""
    params = [p for p in model.parameters() if p.requires_grad]
    grads = []
    for l in losses:
        g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
        grads.append(torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, params)]))
    order = list(range(len(grads)))
    final = [g.clone() for g in grads]
    for i in range(len(grads)):
        random.shuffle(order)
        for j in order:
            if j == i:
                continue
            dot = torch.dot(final[i], grads[j])
            if dot < 0:
                final[i] = final[i] - dot / (grads[j].norm() ** 2 + 1e-12) * grads[j]
    total = torch.stack(final).sum(0)
    off = 0
    for p in params:
        n = p.numel(); p.grad = total[off:off + n].view_as(p).clone(); off += n


def train_one(cfg: Cfg, train, val, names, seed, vocab, bank_dim=0, ext_dim=0, max_epochs=None, check_dead=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    nf, ef = get_feature_dims()
    model = V3(cfg, nf, ef, vocab, bank_dim, ext_dim).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    cols = [c for n in names for c in COLS[n]]
    posw = pos_weights(train, cols) if cfg.posw else None
    bb = [p for k in "prq" if k in model.enc for p in model.enc[k].parameters()]
    bb_ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    groups = [{"params": rest, "lr": cfg.lr}] + ([{"params": bb, "lr": cfg.lr * cfg.bb_mult}] if bb else [])
    if bb and cfg.bb_mult == 0:
        for p in bb:
            p.requires_grad_(False)
        groups = [{"params": rest, "lr": cfg.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.wd)
    loader = DataLoader(train.graphs, batch_size=cfg.bs, shuffle=True, drop_last=True)
    n_ep = max_epochs or cfg.epochs
    total = n_ep * len(loader)
    sched = None
    if cfg.sched == "cos":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, total)))))
    ema = EMA(model, cfg.ema) if cfg.ema > 0 else None
    dead = dead_parameters(model, next(iter(loader)).to(DEV), train) if check_dead else None
    best, best_state, bad, best_ep, t0, curve = -1.0, None, 0, -1, time.time(), []
    for ep in range(n_ep):
        model.train(); run_loss, nb = 0.0, 0
        if cfg.bb_mult == 0:  # frozen backbone: weights fixed, dropout and batch-norm updates off
            for k_ in "prq":
                if k_ in model.enc:
                    model.enc[k_].eval()
        for b in loader:
            b = b.to(DEV); idx = b.idx.view(-1)
            k = torch.randint(0, N_VAR + 1, (idx.numel(),), device=DEV) if (cfg.aug and "s" in cfg.views) else None
            ids, msk, X = train.inputs(idx, k)
            y = train.Y[idx]
            opt.zero_grad()
            z, aux = model(b, ids, msk, X, return_aux=True)
            lo = masked_loss(z, y, posw)
            if cfg.aux > 0:
                lo = lo + cfg.aux * sum(masked_loss(a, y, posw) for a in aux.values()) / max(1, len(aux))
            if cfg.joint_mode == "pcgrad" and len(names) > 1:
                dsid = train.DSID[idx]
                parts = [masked_loss(z[dsid == i], y[dsid == i], posw) for i in dsid.unique().tolist()]
                if len(parts) > 1:
                    pcgrad_step(model, parts)
                else:
                    lo.backward()
            else:
                lo.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched:
                sched.step()
            if ema:
                ema.update(model)
            run_loss += float(lo.detach()); nb += 1
        ev = ema.m if ema else model
        sc = pool_scores(val, predict(ev, val, cfg.tta if cfg.aug else 0), names)
        v = float(np.nanmean(list(sc.values())))
        curve.append((round(run_loss / max(1, nb), 4), round(v, 4)))
        if v > best:
            best, bad, best_ep = v, 0, ep
            best_state = {k_: t.clone() for k_, t in ev.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    final = ema.m if ema else model
    final.load_state_dict(best_state)
    return final, dict(params=n_params, best_epoch=best_ep, epochs_run=ep + 1, val=best, seconds=round(time.time() - t0), dead=dead, curve=curve)


def setup_pools(data, names, tok, need, clintox_guard=True, guard_against=None, ext=None):
    blocked = leakage_guard(data, names, guard_against) if (len(names) > 1 or guard_against) else None
    tr, removed = make_items(data, "train", names, blocked)
    va, _ = make_items(data, "val", names)
    te, _ = make_items(data, "test", names)
    train, val, test = Pool(tr, tok, need, ext), Pool(va, tok, need, ext), Pool(te, tok, need, ext)
    if "b" in need:
        fit_desc_transform(train, val, test)
    return train, val, test, removed
