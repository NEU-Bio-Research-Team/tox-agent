"""Does the restored ClinTox SMILESGNN checkpoint read toxicity or the way molecules are written?

Same checkpoint, same rebuilt tokenizer, same labels. Only the SMILES strings of the 148 test molecules change:
  raw          = as in the paper split (what the recorded 0.9993 was measured on)
  standardised = v3's `standardise` (normalise, largest organic fragment, neutralise; sgnn4/core.py), same 148 labels
  clean        = standardised, restricted to molecules whose standardised parent does NOT occur among the standardised
                 train/val parents (so a salt/charge variant of a training molecule cannot carry the score)
Read-only. The checkpoint was trained on RAW train SMILES, so the clean subset is the fair one.

usage: python -I clintox_probe.py BUNDLE_DIR CKPT
"""
import csv, sys
from pathlib import Path

bundle, ckpt = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(bundle / "vendor"))

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch
from smiles_tokenizer import create_tokenizer_from_smiles
from graph_data import smiles_to_pyg_data, get_feature_dims
from graph_models_hybrid import create_hybrid_model

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(2)
_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCH = rdMolStandardize.Uncharger()
_NORM = rdMolStandardize.Normalizer()


def standardise(smi):          # copied verbatim in behaviour from sgnn4/core.py
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        m = _UNCH.uncharge(_LFC.choose(_NORM.normalize(m)))
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def rd(name):
    return [(r["smiles"], float(r["y"])) for r in csv.DictReader(open(bundle / "data/splits" / name))]


train, val, test = rd("clintox_paper_train.csv"), rd("clintox_paper_val.csv"), rd("clintox_paper_test.csv")
tok = create_tokenizer_from_smiles([s for s, _ in train], vocab_size=100, max_length=128)    # raw-train vocabulary (as trained)
nf, ef = get_feature_dims()
model = create_hybrid_model(num_node_features=nf, num_edge_features=ef, hidden_dim=96, num_graph_layers=3, graph_model="gatv2",
                            num_heads=4, dropout=0.4, use_residual=True, use_jk=True, jk_mode="cat", graph_pooling="meanmax",
                            smiles_vocab_size=len(tok.token_to_id), smiles_d_model=96, smiles_num_layers=2, fusion_method="attention")
print("strict load ->", model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True))
model.eval()


def score(smiles):
    gs, ids, ms, keep = [], [], [], []
    for i, s in enumerate(smiles):
        g = smiles_to_pyg_data(s, label=0.0) if s else None
        if g is None:
            continue
        t, m = tok.encode(s)
        gs.append(g); ids.append(t); ms.append(m); keep.append(i)
    ps = []
    with torch.no_grad():
        for i in range(0, len(gs), 32):
            out = model(Batch.from_data_list(gs[i:i + 32]), torch.tensor(ids[i:i + 32]), torch.tensor(ms[i:i + 32]))
            ps.extend(torch.sigmoid(out.view(-1)).tolist())
    p = np.full(len(smiles), np.nan); p[keep] = ps
    return p


def unk_rate(smiles):
    u = tot = 0
    for s in smiles:
        if not s:
            continue
        for t in tok._tokenize_smiles(s):
            tot += 1; u += t not in tok.token_to_id
    return u / max(tot, 1)


def auc_ci(y, p, B=4000, seed=0):
    m = ~np.isnan(p); y, p = y[m], p[m]
    a = roc_auc_score(y, p)
    rng = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            v.append(roc_auc_score(y[i], p[i]))
    return a, np.percentile(v, 2.5), np.percentile(v, 97.5), int(len(y)), int(y.sum())


y = np.array([l for _, l in test])
raw = [s for s, _ in test]


def mol(s):
    return Chem.MolFromSmiles(s)


def v_canon(s):                     # same molecule, canonical writing
    m = mol(s); return Chem.MolToSmiles(m) if m else None


def v_keep(s):                      # same molecule, input atom order kept, RDKit writer
    m = mol(s); return Chem.MolToSmiles(m, canonical=False) if m else None


def v_neutral_keep(s):              # only neutralise charges, input atom order kept
    m = mol(s)
    if m is None: return None
    m = _UNCH.uncharge(m); Chem.SanitizeMol(m); return Chem.MolToSmiles(m, canonical=False)


def v_neutral_canon(s):             # only neutralise charges, canonical writing
    m = mol(s)
    if m is None: return None
    m = _UNCH.uncharge(m); Chem.SanitizeMol(m); return Chem.MolToSmiles(m)


def v_std_keep(s):                  # full standardisation, input order kept
    try:
        m = mol(s)
        m = _UNCH.uncharge(_LFC.choose(_NORM.normalize(m))); Chem.SanitizeMol(m); return Chem.MolToSmiles(m, canonical=False)
    except Exception:
        return None


def v_random(seed):
    def f(s):
        m = mol(s)
        if m is None: return None
        import random; random.seed(seed)
        order = list(range(m.GetNumAtoms())); random.shuffle(order)
        return Chem.MolToSmiles(Chem.RenumberAtoms(m, order), canonical=False)
    return f


variants = [
    ("raw (as measured: 0.9993)", lambda s: s, "-"),
    ("canonical SMILES, same molecule", v_canon, "writing only"),
    ("RDKit writer, input atom order kept", v_keep, "writing only"),
    ("random atom order #1", v_random(1), "writing only"),
    ("random atom order #2", v_random(2), "writing only"),
    ("neutralise charges only, order kept", v_neutral_keep, "charge"),
    ("neutralise charges only, canonical", v_neutral_canon, "charge + writing"),
    ("full standardise, order kept", v_std_keep, "charge + fragment"),
    ("full standardise, canonical (v3 `standardise`)", standardise, "charge + fragment + writing"),
]
frag = np.array(["." in s for s in raw]); chrg = np.array([("+" in s) or ("-]" in s) for s in raw])
print(f"\nmolecules: {len(raw)} test | {int(y.sum())} positives | raw has '.': positives {int(frag[y==1].sum())}/{int(y.sum())}, negatives {int(frag[y==0].sum())}/{int((y==0).sum())} | raw has charge: positives {int(chrg[y==1].sum())}/{int(y.sum())}, negatives {int(chrg[y==0].sum())}/{int((y==0).sum())}")
par_trval = {standardise(s) for s, _ in train + val} - {None}
print(f"test molecules whose standardised parent is also a train/val parent: {sum((standardise(s) in par_trval) for s in raw)}")
print(f"\n{'condition':50s} {'changes':28s} {'AUROC [95% CI]':22s} {'mean P(tox) pos':>15s} {'neg':>6s} {'changed strings':>16s}")
store = {}
for name, fn, what in variants:
    ss = [fn(s) for s in raw]
    p = score(ss)
    a, lo, hi, n, npos = auc_ci(y, p)
    chg = int(sum(a_ != b_ for a_, b_ in zip(raw, ss)))
    print(f"{name:50s} {what:28s} {a:.3f} [{lo:.3f}, {hi:.3f}]   {np.nanmean(p[y==1]):15.3f} {np.nanmean(p[y==0]):6.3f} {chg:10d}/{len(raw)}")
    store[name] = p
np.savez(Path(sys.argv[0]).parent.parent / "out/clintox_probe_preds.npz", y=y, **{k.split(" ")[0] + str(i): v for i, (k, v) in enumerate(store.items())})
