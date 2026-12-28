"""Case G: pretrain the Hu GIN graph encoder to predict ECFP4 counts on a *decontaminated* unlabelled corpus.

    python -m sgnn3.pretrain_ecfp --corpus data/corpus/zinc250k.csv --smiles_col smiles --out ckpt/hu_ecfp.pt --epochs 20

Why: ECFP count vectors are the strongest single input on every dataset here. A graph encoder that has been
taught to reproduce them from the molecular graph (on millions of unlabelled molecules) can express ECFP-like
substructure counts and still be fine-tuned, instead of having to discover them from ~10^3 to 10^4 labels.

Leakage control (the corpus is public and overlaps the benchmarks): a corpus molecule is dropped if
  (1) its standardised parent equals the parent of ANY molecule of hERG val/test, Tox21 val/test, or ClinTox (whole file,
      paper split and all CTS5 folds, because any fold may be the test fold), or
  (2) its ECFP4 Tanimoto similarity to any of those molecules is >= --max_sim (default 0.8).
Counts are written to <out>.report.json. No labels of any dataset are used.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); BUNDLE = os.path.dirname(HERE)
sys.path.insert(0, BUNDLE)
from sgnn3 import core as C  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.nn import global_mean_pool  # noqa: E402


def target_molecules():
    """All molecules that must not be (near-)present in the pretraining corpus."""
    out = set()
    for f in glob.glob(f"{C.SPLITS}/*.csv"):
        b = os.path.basename(f)
        if b.startswith("herg_train") or b.startswith("tox21_train"):
            continue                       # training rows of hERG/Tox21 are allowed (labels are never used here)
        out |= set(pd.read_csv(f).smiles)  # hERG/Tox21 val+test, every ClinTox file
    return sorted(out)


def fp_matrix(smiles):
    rows, keep = [], []
    for i, s in enumerate(smiles):
        m = C.Chem.MolFromSmiles(s)
        if m is not None:
            rows.append(C._ECFP.GetFingerprintAsNumPy(m)); keep.append(i)
    return np.stack(rows).astype(np.float16), keep


@torch.no_grad()
def max_tanimoto(A, B, dev, chunk=20000):
    """Row-wise max Tanimoto of binary matrices A (n x d) against B (m x d), on the GPU if present."""
    dt = torch.float16 if str(dev).startswith("cuda") else torch.float32
    Bt = torch.tensor(B, device=dev, dtype=dt); nb = Bt.sum(1)
    out = []
    for i in range(0, len(A), chunk):
        a = torch.tensor(A[i:i + chunk], device=dev, dtype=dt); na = a.sum(1, keepdim=True)
        inter = (a @ Bt.T).float()
        sim = inter / (na.float() + nb.float().unsqueeze(0) - inter).clamp(min=1.0)
        out.append(sim.max(1).values.cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True); ap.add_argument("--smiles_col", default="smiles")
    ap.add_argument("--out", default="ckpt/hu_ecfp.pt")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--init", choices=["random", "masking"], default="random", help="start from random weights or from the released Hu checkpoint")
    ap.add_argument("--max_sim", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N corpus rows")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = C.DEV; t0 = time.time()
    df = pd.read_csv(a.corpus)
    smiles = df[a.smiles_col].astype(str).str.strip().tolist()
    if a.limit:
        smiles = smiles[: a.limit]
    rep = {"corpus_rows": len(smiles)}
    std = [C.standardise(s) for s in smiles]
    ok = [i for i, s in enumerate(std) if s is not None]
    rep["unparsable"] = len(smiles) - len(ok)
    uniq = {}
    for i in ok:
        uniq.setdefault(std[i], smiles[i])
    rep["unique_parents"] = len(uniq)
    tgt = target_molecules()
    tgt_parents = {C.standardise(s) for s in tgt} - {None}
    kept = [p for p in uniq if p not in tgt_parents]
    rep["removed_exact_parent"] = len(uniq) - len(kept)
    A, ka = fp_matrix(kept); B, _ = fp_matrix(sorted(tgt_parents))
    ms = max_tanimoto(A, B, dev)
    keep_idx = [ka[j] for j in range(len(ka)) if ms[j] < a.max_sim]
    rep["removed_similar"] = len(ka) - len(keep_idx); rep["max_sim"] = a.max_sim; rep["pretrain_molecules"] = len(keep_idx)
    final = [kept[i] for i in keep_idx]
    print(json.dumps(rep), flush=True)
    assert len(final) >= 100, "corpus too small after decontamination"

    graphs = []
    for s in final:
        g = C.mol_to_graph_hu2020(s)
        m = C.Chem.MolFromSmiles(s)
        if g is None or m is None:
            continue
        g.y = torch.tensor(np.log1p(C._ECFP.GetCountFingerprintAsNumPy(m).astype(np.float32))).unsqueeze(0)
        graphs.append(g)
    net = C.HuGNNBackbone(C.HU_DIM, 5, drop_ratio=0.1, jk="last").to(dev)
    if a.init == "masking":
        net.load_state_dict(torch.load(C.hu_checkpoint(), map_location="cpu"), strict=False)
    head = nn.Sequential(nn.Linear(C.HU_DIM, 512), nn.ReLU(), nn.Linear(512, C.ECFP_DIM)).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=1e-5)
    loader = DataLoader(graphs, batch_size=a.bs, shuffle=True, drop_last=True)
    for ep in range(a.epochs):
        net.train(); tot = n = 0
        for b in loader:
            b = b.to(dev)
            pred = head(global_mean_pool(net(b.hu_x if hasattr(b, "hu_x") else b.x, b.edge_index, b.edge_attr), b.batch))
            loss = F.mse_loss(pred, b.y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); n += 1
        print(f"epoch {ep + 1}/{a.epochs} mse={tot / max(1, n):.4f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"backbone": {k: v.cpu() for k, v in net.state_dict().items()}, "meta": {"init": a.init, "epochs": a.epochs, **rep}}, a.out)
    json.dump({**rep, "epochs": a.epochs, "init": a.init, "final_mse": tot / max(1, n)}, open(a.out + ".report.json", "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
