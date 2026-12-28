"""Controlled ablation of the SMILESGNN fusion on ToxAgent's own splits (read-only w.r.t. the repo)."""
import sys, os, json, time, random, argparse, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/home/minhquang/tox-agent/backend/predictor")
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.loader import DataLoader
from research.legacy_backend.graph_data import smiles_to_pyg_data, get_feature_dims
from research.legacy_backend.smiles_tokenizer import create_tokenizer_from_smiles
from research.legacy_backend.graph_models_hybrid import SMILESGraphHybridPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["herg", "clintox"], required=True)
ap.add_argument("--variants", default="attn,concat,smiles_only,graph_only")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = "/home/minhquang/tox-agent"

def canon(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m else None

# ---------------- data
if args.dataset == "herg":
    from tdc.single_pred import Tox
    sp = Tox(name="hERG_Karim", path=f"{ROOT}/data").get_split(method="scaffold", seed=42, frac=[0.7, 0.1, 0.2])
    tr, va, te = [(d.Drug.tolist(), d.Y.astype(int).tolist()) for d in (sp["train"], sp["valid"], sp["test"])]
    man = json.load(open(f"{ROOT}/backend/predictor/evals/benchmark/manifests/eval-split-v1.json"))["datasets"]["herg"]["test"]
    same = set(canon(s) for s in te[0]) == set(canon(e["canonical_smiles"]) for e in man)
    print(f"hERG split sizes {len(tr[0])}/{len(va[0])}/{len(te[0])}; test identical to the frozen manifest: {same}", flush=True)
    focal, sampler_on = False, False
else:
    df = pd.read_csv(f"{ROOT}/data/clintox.csv.gz"); df["y"] = df.CT_TOX.astype(int)
    mols = [Chem.MolFromSmiles(s) for s in df.smiles]; keep = [m is not None for m in mols]
    df = df[keep].reset_index(drop=True); mols = [m for m in mols if m is not None]
    sc = defaultdict(list)
    for i, m in enumerate(mols):
        try: s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        except Exception: s = ""
        sc[s].append(i)
    n = len(df); a, b, c = [], [], []
    for s in sorted(sc.values(), key=lambda x: (len(x), x[0]), reverse=True):
        if len(a) + len(s) > 0.8 * n:
            if len(a) + len(b) + len(s) > 0.9 * n: c += s
            else: b += s
        else: a += s
    tr, va, te = [([df.smiles[i] for i in ix], [int(df.y[i]) for i in ix]) for ix in (a, b, c)]
    print(f"ClinTox split sizes {len(tr[0])}/{len(va[0])}/{len(te[0])}; test positives {sum(te[1])}", flush=True)
    focal, sampler_on = True, True

tok = create_tokenizer_from_smiles(tr[0], vocab_size=100, max_length=128, min_freq=1)
def build(smiles, ys):
    out = []
    for s, y in zip(smiles, ys):
        d = smiles_to_pyg_data(s, label=float(y))
        if d is None: continue
        ids, mk = tok.encode(s)
        d.tok = torch.tensor(ids, dtype=torch.long).unsqueeze(0); d.msk = torch.tensor(mk, dtype=torch.long).unsqueeze(0)
        out.append(d)
    return out
t0 = time.time(); D = {k: build(*v) for k, v in (("tr", tr), ("va", va), ("te", te))}
print({k: len(v) for k, v in D.items()}, "graphs built in", round(time.time() - t0), "s | vocab", len(tok.token_to_id), flush=True)
nf, ef = get_feature_dims()


from torch_geometric.utils import to_dense_batch
class XAttn(SMILESGraphHybridPredictor):
    """Non-degenerate cross-attention: every SMILES token queries every atom of the same molecule."""
    def __init__(self, variant="xattn", **kw):
        super().__init__(**kw); self.variant = variant
        d = kw["smiles_d_model"]; gdim = kw["hidden_dim"] * kw["num_graph_layers"]
        self.node_proj = nn.Sequential(nn.Linear(gdim, d), nn.LayerNorm(d))
        self.xattn = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.last_attn = None
    def node_states(self, data):
        x = F.dropout(F.relu(self.node_embedding(data.x)), p=self.dropout_param, training=self.training)
        ea = F.relu(self.edge_embedding(data.edge_attr)) if (data.edge_attr is not None and self.edge_embedding is not None) else None
        res = x; outs = []
        for conv, norm in zip(self.convs, self.norms):
            xn = F.dropout(F.relu(norm(conv(x, data.edge_index, edge_attr=ea))), p=self.dropout_param, training=self.training)
            xn = xn + res; res = xn; x = xn; outs.append(x)
        return self.jk(outs)
    def forward(self, data, ids, mask):
        enc = self.smiles_encoder
        t = enc.token_embedding(ids) + enc.pos_encoder[: ids.size(1)].unsqueeze(0)
        t = enc.transformer(t, src_key_padding_mask=(mask == 0))                 # (B, L, d)
        m = mask.unsqueeze(-1).float()
        smiles_repr = enc.output_norm((t * m).sum(1) / m.sum(1).clamp(min=1.0))
        nodes, nmask = to_dense_batch(self.node_proj(self.node_states(data)), data.batch)   # (B, N, d)
        att, w = self.xattn(t, nodes, nodes, key_padding_mask=~nmask, need_weights=True, average_attn_weights=True)
        self.last_attn = (w.detach(), mask.detach(), nmask.detach())
        att_repr = (att * m).sum(1) / m.sum(1).clamp(min=1.0)
        return torch.clamp(self.predictor(torch.cat([smiles_repr, att_repr], dim=1)), -20.0, 20.0)

class Variant(SMILESGraphHybridPredictor):
    def __init__(self, variant, **kw):
        super().__init__(**kw); self.variant = variant
    def encode_graph(self, data):
        g = super().encode_graph(data)
        return g * 0 if self.variant == "smiles_only" else g

def make(variant):
    if variant == "xattn":
        return XAttn("xattn", num_node_features=nf, num_edge_features=ef, hidden_dim=96, num_graph_layers=3, graph_model="gatv2", num_heads=4, dropout=0.4, use_residual=True, use_jk=True, jk_mode="cat", graph_pooling="meanmax", smiles_vocab_size=100, smiles_d_model=96, smiles_num_layers=2, fusion_method="attention", output_dim=1).to(dev)
    return Variant(variant, num_node_features=nf, num_edge_features=ef, hidden_dim=96, num_graph_layers=3, graph_model="gatv2",
                   num_heads=4, dropout=0.4, use_residual=True, use_jk=True, jk_mode="cat", graph_pooling="meanmax",
                   smiles_vocab_size=100, smiles_d_model=96, smiles_num_layers=2,
                   fusion_method="attention" if variant == "attn" else "concat", output_dim=1).to(dev)

def logits(model, b, variant):
    if variant == "graph_only": return model(b, None, None).squeeze(-1)
    return model(b, b.tok, b.msk).squeeze(-1)

@torch.no_grad()
def predict(model, data, variant):
    model.eval(); P, Y = [], []
    for b in DataLoader(data, batch_size=256):
        b = b.to(dev); P.append(torch.sigmoid(logits(model, b, variant)).cpu()); Y.append(b.y.view(-1).cpu())
    return torch.cat(Y).numpy(), torch.cat(P).numpy()

def focal_loss(z, y, a=0.25, g=2.0):
    p = torch.sigmoid(z); pt = torch.where(y == 1, p, 1 - p); at = torch.where(y == 1, torch.full_like(p, a), torch.full_like(p, 1 - a))
    return (-(at) * (1 - pt) ** g * torch.log(pt.clamp_min(1e-8))).mean()

results = []
for variant in args.variants.split(","):
    for seed in map(int, args.seeds.split(",")):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model = make(variant); nparams = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        ytr = np.array([int(d.y.item()) for d in D["tr"]])
        sampler = None
        if sampler_on:
            w = np.where(ytr == 1, 0.5 / max(1, ytr.sum()), 0.5 / max(1, (1 - ytr).sum()))
            sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(ytr), replacement=True)
        loader = DataLoader(D["tr"], batch_size=64 if args.dataset == "herg" else 32, shuffle=(sampler is None), sampler=sampler)
        best, best_state, bad, t0 = -1, None, 0, time.time()
        for ep in range(args.epochs):
            model.train()
            for b in loader:
                b = b.to(dev); opt.zero_grad()
                z = logits(model, b, variant); y = b.y.view(-1)
                loss = focal_loss(z, y) if focal else F.binary_cross_entropy_with_logits(z, y)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            yv, pv = predict(model, D["va"], variant); sc_ = roc_auc_score(yv, pv)
            if sc_ > best: best, bad, best_state, best_ep = sc_, 0, {k: v.clone() for k, v in model.state_dict().items()}, ep
            else:
                bad += 1
                if bad >= args.patience: break
        model.load_state_dict(best_state); yt, pt = predict(model, D["te"], variant)
        r = dict(dataset=args.dataset, variant=variant, seed=seed, params=nparams, best_epoch=best_ep, epochs_run=ep + 1,
                 val_auroc=best, test_auroc=float(roc_auc_score(yt, pt)), test_auprc=float(average_precision_score(yt, pt)),
                 test_n=int(len(yt)), test_pos=int(yt.sum()), seconds=round(time.time() - t0))
        results.append(r); print(json.dumps(r), flush=True); json.dump(results, open(args.out, "w"), indent=1)
        del model, opt; torch.cuda.empty_cache()
