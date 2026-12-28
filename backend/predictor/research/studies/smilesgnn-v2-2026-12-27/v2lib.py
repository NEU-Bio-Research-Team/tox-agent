"""SMILESGNN v2 experiment library: frozen-split data, multi-view model, masked multi-task training.

Design notes (see docs/research/smilesgnn-v2-experiments-2026-12-27.md for the pre-registered protocol):
  * one 14-column target space: [hERG, 12 Tox21 tasks, ClinTox]; a single-dataset run only
    receives loss on its own columns, a joint run on all of them;
  * views of a molecule: s = SMILES token sequence, g = atom/bond graph, e = ECFP4 counts;
  * the SMILES view can be augmented with random (atom-order) SMILES and test-time averaged;
  * splits are the frozen ones used everywhere else in ToxAgent (hERG: TDC scaffold seed 42,
    Tox21: DeepChem scaffold, both identical to evals/benchmark/manifests/eval-split-v1.json;
    ClinTox: the paper's scaffold 80/10/10 split).
"""
from __future__ import annotations

import copy
import json
import random
import sys
import time
import warnings
import zlib
from collections import defaultdict
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
ROOT = "/home/minhquang/tox-agent"
sys.path.insert(0, f"{ROOT}/backend/predictor")

from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.utils import to_dense_batch  # noqa: E402

from research.legacy_backend.graph_data import get_feature_dims, smiles_to_pyg_data  # noqa: E402
from research.legacy_backend.graph_models_hybrid import (  # noqa: E402
    SMILESGraphHybridPredictor,
    SimpleSMILESEncoder,
)
from research.legacy_backend.smiles_tokenizer import create_tokenizer_from_smiles  # noqa: E402

TOX21 = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
COLS = {"herg": [0], "tox21": list(range(1, 13)), "clintox": [13]}
T_ALL = 14
L_MAX = 160          # token sequence length (v1 used 128; random SMILES are a little longer)
N_VARIANTS = 10      # random SMILES per molecule, fixed once (index 0 is the canonical SMILES)
ECFP_DIM = 2048
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP_DIM)


def canon(s: str):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


# --------------------------------------------------------------------------- standardisation
_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCH = rdMolStandardize.Uncharger()
_NORM = rdMolStandardize.Normalizer()
_STD_CACHE: dict = {}


def standardise(smi: str):
    """Normalise functional groups, keep the largest organic fragment, neutralise charges.

    Quaternary ammonium and other permanent charges stay charged (they are chemistry, not format).
    Returns a canonical SMILES or None when RDKit cannot process the molecule.
    """
    if smi in _STD_CACHE:
        return _STD_CACHE[smi]
    out = None
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            m = _NORM.normalize(m)
            m = _LFC.choose(m)
            m = _UNCH.uncharge(m)
            Chem.SanitizeMol(m)
            out = Chem.MolToSmiles(m)
    except Exception:
        out = None
    _STD_CACHE[smi] = out
    return out


# --------------------------------------------------------------------------- datasets
def _frame(smiles, ycols):
    """Y: (N, 14) float32 with NaN where the dataset has no label for that column."""
    Y = np.full((len(smiles), T_ALL), np.nan, dtype=np.float32)
    for col, v in ycols.items():
        Y[:, col] = v
    return list(smiles), Y


def load_herg():
    from tdc.single_pred import Tox
    sp = Tox(name="hERG_Karim", path=f"{ROOT}/data").get_split(method="scaffold", seed=42, frac=[0.7, 0.1, 0.2])
    out = {}
    for k, name in (("train", "train"), ("val", "valid"), ("test", "test")):
        d = sp[name]
        out[k] = _frame(d.Drug.tolist(), {0: d.Y.astype(np.float32).values})
    man = json.load(open(f"{ROOT}/backend/predictor/evals/benchmark/manifests/eval-split-v1.json"))["datasets"]["herg"]["test"]
    same = {canon(s) for s in out["test"][0]} == {canon(e["canonical_smiles"]) for e in man}
    assert same, "hERG test split differs from the frozen manifest"
    return out


def load_tox21():
    from research.legacy_backend.data import load_tox21 as _lt
    tr, va, te = _lt(cache_dir=f"{ROOT}/data", split_type="scaffold", seed=42, enforce_workspace_mode=False)
    man = json.load(open(f"{ROOT}/backend/predictor/evals/benchmark/manifests/eval-split-v1.json"))["datasets"]["tox21"]["test"]
    assert {canon(s) for s in te.smiles} == {canon(e["canonical_smiles"]) for e in man}, "Tox21 test differs from the manifest"
    out = {}
    for k, d in (("train", tr), ("val", va), ("test", te)):
        out[k] = _frame(d.smiles.tolist(), {1 + j: d[t].astype(np.float32).values for j, t in enumerate(TOX21)})
    return out


def load_clintox(norm: bool = False, log=print):
    """The paper's scaffold split (reproduced: 1184/148/148). With norm=True the SMILES are
    standardised and de-duplicated *after* the split was assigned, so only the format changes."""
    df = pd.read_csv(f"{ROOT}/data/clintox.csv.gz")
    df["y"] = df.CT_TOX.astype(int)
    mols = [Chem.MolFromSmiles(s) for s in df.smiles]
    df = df[[m is not None for m in mols]].reset_index(drop=True)
    mols = [m for m in mols if m is not None]
    sc = defaultdict(list)
    for i, m in enumerate(mols):
        try:
            s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception:
            s = ""
        sc[s].append(i)
    n = len(df)
    a, b, c = [], [], []
    for s in sorted(sc.values(), key=lambda x: (len(x), x[0]), reverse=True):
        if len(a) + len(s) > 0.8 * n:
            if len(a) + len(b) + len(s) > 0.9 * n:
                c += s
            else:
                b += s
        else:
            a += s
    parts = {"train": a, "val": b, "test": c}
    assert (len(a), len(b), len(c)) == (1184, 148, 148), (len(a), len(b), len(c))
    if not norm:
        return {k: _frame([df.smiles[i] for i in ix], {13: [float(df.y[i]) for i in ix]}) for k, ix in parts.items()}
    rank = {"test": 0, "val": 1, "train": 2}
    rows = []
    for k, ix in parts.items():
        for i in ix:
            rows.append((standardise(df.smiles[i]), rank[k], k, int(df.y[i])))
    failed = sum(1 for r in rows if r[0] is None)
    groups = defaultdict(list)
    for r in rows:
        if r[0] is not None:
            groups[r[0]].append(r)
    conflict = dup_cross = dup_within = 0
    kept = {"train": [], "val": [], "test": []}
    for key, g in groups.items():
        if len({r[3] for r in g}) > 1:
            conflict += len(g)
            continue
        best = min(g, key=lambda r: r[1])
        dup_cross += sum(1 for r in g if r[2] != best[2])
        dup_within += sum(1 for r in g if r[2] == best[2]) - 1
        kept[best[2]].append((key, best[3]))
    log(f"[clintox norm] failed={failed} conflicting-label rows dropped={conflict} "
        f"cross-split duplicates removed={dup_cross} within-split duplicates collapsed={dup_within} | "
        + " ".join(f"{k}={len(v)}(pos {sum(y for _, y in v)})" for k, v in kept.items()))
    return {k: _frame([s for s, _ in v], {13: [float(y) for _, y in v]}) for k, v in kept.items()}


def load_clintox_cv(fold: int, k: int = 5, log=print):
    """Standardised ClinTox, 5-fold scaffold-grouped CV (test = fold, val = next fold, train = rest).

    Rows are standardised, conflicting-label parents dropped, duplicates collapsed. Scaffold groups are assigned
    greedily (positives first, then size) to the fold with the lowest combined load, so every fold has about 12
    positives and no scaffold crosses folds. Deterministic: no random numbers are involved.
    """
    df = pd.read_csv(f"{ROOT}/data/clintox.csv.gz")
    df["std"] = [standardise(s) for s in df.smiles]
    df = df[df["std"].notna()]
    g = df.groupby("std").CT_TOX.agg(["nunique", "first"])
    keep = g[g["nunique"] == 1]["first"]
    smiles, y = keep.index.tolist(), keep.values.astype(float)
    sc = defaultdict(list)
    for i, s in enumerate(smiles):
        try:
            key = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False)
        except Exception:
            key = ""
        sc[key].append(i)
    N, P = len(smiles), float(y.sum())
    load = [[0, 0] for _ in range(k)]
    fold_of = {}
    for key, ix in sorted(sc.items(), key=lambda kv: (-sum(y[i] for i in kv[1]), -len(kv[1]), kv[0])):
        pos = sum(y[i] for i in ix)
        f = min(range(k), key=lambda j: (load[j][0] / N + load[j][1] / P, j))
        load[f][0] += len(ix); load[f][1] += pos
        for i in ix:
            fold_of[i] = f
    parts = {"test": [i for i in range(N) if fold_of[i] == fold],
             "val": [i for i in range(N) if fold_of[i] == (fold + 1) % k],
             "train": [i for i in range(N) if fold_of[i] not in (fold, (fold + 1) % k)]}
    log(f"[clintox cv] fold {fold}: " + " ".join(f"{n}={len(ix)}(pos {int(sum(y[i] for i in ix))})" for n, ix in parts.items()))
    return {n: _frame([smiles[i] for i in ix], {13: [y[i] for i in ix]}) for n, ix in parts.items()}


def load_all(clintox_norm: bool, log=print, clintox_fold: int = -1):
    ct = load_clintox_cv(clintox_fold, 5, log) if clintox_fold >= 0 else load_clintox(clintox_norm, log)
    return {"herg": load_herg(), "tox21": load_tox21(), "clintox": ct}


# --------------------------------------------------------------------------- featurisation
def random_variants(m, smi_key: str, n: int = N_VARIANTS):
    rng = np.random.RandomState(zlib.crc32(smi_key.encode()) & 0x7FFFFFFF)
    out = [Chem.MolToSmiles(m)]
    for _ in range(n):
        perm = rng.permutation(m.GetNumAtoms()).tolist()
        out.append(Chem.MolToSmiles(Chem.RenumberAtoms(m, perm), canonical=False))
    return out


_FEAT: dict = {}


def build_tokenizer(train_smiles):
    strings = []
    for s in train_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            strings += random_variants(m, s, 3)
    return create_tokenizer_from_smiles(strings, vocab_size=300, max_length=L_MAX, min_freq=1)


def featurise(smi: str, tok):
    """-> (PyG graph, int16 token matrix (N_VARIANTS+1, L), float16 log1p ECFP counts) or None."""
    if smi in _FEAT:
        return _FEAT[smi]
    m = Chem.MolFromSmiles(smi)
    d = smiles_to_pyg_data(smi, label=0.0) if m is not None else None
    if m is None or d is None:
        _FEAT[smi] = None
        return None
    ids = np.array([tok.encode(v)[0] for v in random_variants(m, smi)], dtype=np.int16)
    ecfp = np.log1p(_GEN.GetCountFingerprintAsNumPy(m).astype(np.float32)).astype(np.float16)
    _FEAT[smi] = (d, ids, ecfp)
    return _FEAT[smi]


class Pool:
    """A set of molecules with graphs on the CPU and token/ECFP/label tensors on the device."""

    def __init__(self, items, tok):
        graphs, T, E, Y, ds = [], [], [], [], []
        for smi, y, name in items:
            f = featurise(smi, tok)
            if f is None:
                continue
            d = copy.copy(f[0])
            d.idx = torch.tensor([len(graphs)])
            graphs.append(d)
            T.append(f[1]); E.append(f[2]); Y.append(y); ds.append(name)
        self.n = len(graphs)
        self.graphs = graphs
        self.TOK = torch.tensor(np.stack(T), dtype=torch.int16, device=DEV)
        self.ECFP = torch.tensor(np.stack(E), dtype=torch.float16, device=DEV)
        self.Y = torch.tensor(np.stack(Y), dtype=torch.float32, device=DEV)
        self.ds = np.array(ds)


def make_items(data, split, names, blocked=None):
    items, removed = [], 0
    for name in names:
        smiles, Y = data[name][split]
        for s, y in zip(smiles, Y):
            if blocked is not None and standardise(s) in blocked[name]:
                removed += 1
                continue
            items.append((s, y, name))
    return items, removed


def leakage_guard(data, names, against=None):
    """For each dataset, the standardised parents of every *other* dataset's val and test molecules.
    `against` (default: names) lets a single-dataset control apply the same removal as a joint run."""
    blocked = {n: set() for n in names}
    for n in names:
        for m in (against or names):
            if m == n:
                continue
            for sp in ("val", "test"):
                blocked[n] |= {standardise(s) for s in data[m][sp][0]} - {None}
    return blocked


# --------------------------------------------------------------------------- model
@dataclass
class Cfg:
    name: str
    views: str = "sg"            # any of s, g, e
    fusion: str = "concat"       # concat | xattn
    aug: bool = False            # random-SMILES augmentation of the sequence view during training
    tta: int = 0                 # extra random SMILES averaged at evaluation time
    d: int = 96
    seq_layers: int = 2
    dropout: float = 0.4
    lr: float = 5e-4
    wd: float = 1e-4
    bs: int = 64
    epochs: int = 60
    patience: int = 10
    posw: bool = False           # sqrt inverse-prevalence positive weight per column
    ecfp_hidden: int = 512
    note: str = ""


class V2(SMILESGraphHybridPredictor):
    def __init__(self, cfg: Cfg, nf: int, ef: int, vocab: int):
        super().__init__(num_node_features=nf, num_edge_features=ef, hidden_dim=96, num_graph_layers=3,
                         graph_model="gatv2", num_heads=4, dropout=cfg.dropout, use_residual=True, use_jk=True,
                         jk_mode="cat", graph_pooling="meanmax", smiles_vocab_size=vocab,
                         smiles_d_model=cfg.d, smiles_num_layers=cfg.seq_layers, fusion_method="concat", output_dim=1)
        self.cfg, v, d = cfg, cfg.views, cfg.d
        del self.predictor
        if "s" in v:
            self.smiles_encoder = SimpleSMILESEncoder(vocab_size=vocab, d_model=d, nhead=4, num_layers=cfg.seq_layers,
                                                      dim_feedforward=2 * d, dropout=cfg.dropout, max_seq_len=L_MAX)
        else:
            del self.smiles_encoder
        if "g" not in v:
            for a in ("node_embedding", "convs", "norms", "edge_embedding", "jk"):
                delattr(self, a)
        gdim = 96 * 3 * 2
        width = (d if "s" in v else 0) + (gdim if "g" in v else 0)
        if "e" in v:
            self.ecfp_mlp = nn.Sequential(nn.Linear(ECFP_DIM, cfg.ecfp_hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
                                          nn.Linear(cfg.ecfp_hidden, 128), nn.ReLU())
            width += 128
        if cfg.fusion == "xattn":
            assert "s" in v and "g" in v
            self.node_proj = nn.Sequential(nn.Linear(96 * 3, d), nn.LayerNorm(d))
            self.xattn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
            width += d
        self.head = self._build_predictor_head(input_dim=width, hidden_dim=96, dropout=cfg.dropout, output_dim=T_ALL)

    def node_states(self, data):
        x = F.dropout(F.relu(self.node_embedding(data.x)), p=self.dropout_param, training=self.training)
        ea = F.relu(self.edge_embedding(data.edge_attr)) if (data.edge_attr is not None and self.edge_embedding is not None) else None
        res, outs = x, []
        for conv, norm in zip(self.convs, self.norms):
            xn = F.dropout(F.relu(norm(conv(x, data.edge_index, edge_attr=ea))), p=self.dropout_param, training=self.training)
            xn = xn + res
            res = x = xn
            outs.append(x)
        return self.jk(outs)

    def forward(self, data, ids, msk, ecfp):
        v, parts = self.cfg.views, []
        t = None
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
        if self.cfg.fusion == "xattn":
            nodes, nmask = to_dense_batch(self.node_proj(self.node_states(data)), data.batch)
            att, _ = self.xattn(t, nodes, nodes, key_padding_mask=~nmask, need_weights=False)
            parts.append((att * m).sum(1) / m.sum(1).clamp(min=1.0))
        return torch.clamp(self.head(torch.cat(parts, dim=1)), -20.0, 20.0)


# --------------------------------------------------------------------------- training / evaluation
def masked_loss(z, y, posw):
    m = ~torch.isnan(y)
    l = F.binary_cross_entropy_with_logits(z, torch.nan_to_num(y), reduction="none", pos_weight=posw) * m
    per_col = l.sum(0) / m.sum(0).clamp(min=1)
    return per_col[m.any(0)].mean()


def pos_weights(pool, cols):
    y = pool.Y
    pw = torch.ones(T_ALL, device=DEV)
    for c in cols:
        v = y[:, c][~torch.isnan(y[:, c])]
        pos, neg = float((v == 1).sum()), float((v == 0).sum())
        if pos > 0:
            pw[c] = min(5.0, max(1.0, (neg / pos) ** 0.5))
    return pw


@torch.no_grad()
def predict(model, pool, tta=0, bs=256):
    model.eval()
    out = torch.zeros(pool.n, T_ALL, device=DEV)
    for b in DataLoader(pool.graphs, batch_size=bs):
        b = b.to(DEV)
        idx = b.idx.view(-1)
        acc = 0
        ks = range(tta + 1) if "s" in model.cfg.views else range(1)
        for k in ks:
            ids = pool.TOK[idx, k].long()
            acc = acc + torch.sigmoid(model(b, ids, (ids != 0).long(), pool.ECFP[idx]))
        out[idx] = acc / len(ks)
    return out.cpu().numpy()


def auroc(y, p):
    ok = ~np.isnan(y)
    if ok.sum() == 0 or len(set(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], p[ok]))


def score(name, Y, P):
    """Headline metric for one dataset from label matrix Y and probability matrix P (both (n, 14))."""
    if name == "herg":
        return auroc(Y[:, 0], P[:, 0])
    if name == "clintox":
        return auroc(Y[:, 13], P[:, 13])
    v = [auroc(Y[:, c], P[:, c]) for c in COLS["tox21"]]
    return float(np.nanmean(v))


def pool_scores(pool, P, names):
    Y = pool.Y.cpu().numpy()
    return {n: score(n, Y[pool.ds == n], P[pool.ds == n]) for n in names}


def dead_parameters(model, b, pool_like):
    """Names of trainable parameters that receive no gradient on one batch (the v1 fusion bug check)."""
    model.train()
    idx = b.idx.view(-1)
    ids = pool_like.TOK[idx, 0].long()
    model.zero_grad()
    z = model(b, ids, (ids != 0).long(), pool_like.ECFP[idx])
    z.sum().backward()
    dead = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    model.zero_grad()
    return dead


def train_one(cfg: Cfg, train, val, names, seed, log=print, max_epochs=None, check_dead=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    nf, ef = get_feature_dims()
    model = V2(cfg, nf, ef, VOCAB[0]).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    cols = [c for n in names for c in COLS[n]]
    posw = pos_weights(train, cols) if cfg.posw else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    loader = DataLoader(train.graphs, batch_size=cfg.bs, shuffle=True, drop_last=True)
    dead = None
    if check_dead:
        dead = dead_parameters(model, next(iter(loader)).to(DEV), train)
    best, best_state, bad, best_ep, t0 = -1.0, None, 0, -1, time.time()
    for ep in range(max_epochs or cfg.epochs):
        model.train()
        for b in loader:
            b = b.to(DEV)
            idx = b.idx.view(-1)
            k = torch.randint(0, N_VARIANTS + 1, (idx.numel(),), device=DEV) if cfg.aug else torch.zeros_like(idx)
            ids = train.TOK[idx, k].long()
            opt.zero_grad()
            loss = masked_loss(model(b, ids, (ids != 0).long(), train.ECFP[idx]), train.Y[idx], posw)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sc = pool_scores(val, predict(model, val, cfg.tta if cfg.aug else 0), names)
        v = float(np.nanmean(list(sc.values())))
        if v > best:
            best, bad, best_ep = v, 0, ep
            best_state = {k_: t.clone() for k_, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, dict(params=n_params, best_epoch=best_ep, epochs_run=ep + 1, val=best, seconds=round(time.time() - t0), dead=dead)


VOCAB = [0]  # filled by setup()


def setup(data, log=print):
    """Build the shared tokenizer (train molecules of all datasets) and report truncation."""
    tok = build_tokenizer([s for n in data for s in data[n]["train"][0]])
    VOCAB[0] = len(tok.token_to_id)
    lens = [len(Chem.MolToSmiles(Chem.MolFromSmiles(s))) for s in data["herg"]["train"][0][:2000]]
    log(f"[setup] vocab={VOCAB[0]} L_MAX={L_MAX} | hERG canonical SMILES longer than L_MAX-2: "
        f"{np.mean(np.array(lens) > L_MAX - 2):.3%} (sample of {len(lens)})")
    return tok
