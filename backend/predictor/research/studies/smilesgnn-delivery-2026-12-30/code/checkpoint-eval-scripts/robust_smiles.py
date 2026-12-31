"""Do hERG / Tox21 scores survive rewriting the same molecule? (the control that exposed ClinTox)

Same molecules and labels, only the SMILES string changes: canonical (as served) vs random atom order.
Checkpoints: ChemBERTa-v1 and PubChem-v1 through the handoff's provider; MolFormer-full (deterministic_eval=True)
through scripts/molformer_eval.py. Frozen test splits only; never the external hERG set.

usage: python -I robust_smiles.py
"""
import os, random, sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/checkpoint-eval-2026-12-28")
ROOT = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/explainer-run/explainer-handoff-2026-12-28")
PRED = ROOT / "backend/predictor"
os.environ.update(MODELS_ROOT=str(ROOT / ".data/models"), TOXPRED_DEVICE="cpu", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NTHREADS="10")
sys.path.insert(0, str(W / "scripts"))
import molformer_eval as me                               # registers the pinned MolFormer classes, gives loader + predict
sys.path.insert(0, str(PRED / "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("token_faithfulness", PRED / "evals/xai/token_faithfulness.py")
tf = importlib.util.module_from_spec(spec); sys.modules["token_faithfulness"] = tf; spec.loader.exec_module(tf)
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score

TASKS = me.TASKS
torch.set_num_threads(10)


def rewrite(smi, seed):
    m = Chem.MolFromSmiles(smi)
    r = random.Random(seed)
    order = list(range(m.GetNumAtoms())); r.shuffle(order)
    return Chem.MolToSmiles(Chem.RenumberAtoms(m, order), canonical=False)


def macro(y, p):
    v = [roc_auc_score(y[~np.isnan(y[:, j]), j], p[~np.isnan(y[:, j]), j]) for j in range(12)
         if len(set(y[~np.isnan(y[:, j]), j])) == 2]
    return float(np.mean(v))


hdf, hcan = me.load_split("herg", "test"); tdf, tcan = me.load_split("tox21", "test")
yh = hdf["y"].values; yt = tdf[TASKS].values.astype(float)
hrnd = [rewrite(s, 100 + i) for i, s in enumerate(hcan)]
trnd = [rewrite(s, 900000 + i) for i, s in enumerate(tcan)]
print(f"strings changed by random atom order: hERG {np.mean([a != b for a, b in zip(hcan, hrnd)]):.3f}, Tox21 {np.mean([a != b for a, b in zip(tcan, trnd)]):.3f}", flush=True)


def provider_predict(probe, smis, kind):
    rows = probe.prov.predict(smis).rows
    if kind == "herg":
        return np.array([r.herg_probability_blocker for r in rows])
    return np.array([[r.tox21_probability_activity[t] for t in TASKS] for r in rows])


def boot_delta(y, a, b, multi, B=500, seed=1):
    rng = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        try:
            d.append((macro(y[i], a[i]) - macro(y[i], b[i])) if multi else (roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i])))
        except ValueError:
            pass
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


results = []
def report(name, ph_c, ph_r, pt_c, pt_r):
    ac, ar = roc_auc_score(yh, ph_c), roc_auc_score(yh, ph_r)
    lo, hi = boot_delta(yh, ph_r, ph_c, False)
    tc, tr = macro(yt, pt_c), macro(yt, pt_r)
    tlo, thi = boot_delta(yt, pt_r, pt_c, True, B=300)
    print(f"{name:28s} hERG canonical {ac:.3f} -> random order {ar:.3f} (delta {ar-ac:+.3f} [{lo:+.3f}, {hi:+.3f}]) | Tox21 macro {tc:.3f} -> {tr:.3f} (delta {tr-tc:+.3f} [{tlo:+.3f}, {thi:+.3f}])", flush=True)
    results.append((name, ac, ar, tc, tr))

for label, mid in (("ChemBERTa-v1", "herg-tox21-chemberta-v1"), ("PubChem-v1", "herg-tox21-pubchem-v1")):
    probe = tf._Probe(model_id=mid)
    report(label, provider_predict(probe, hcan, "herg"), provider_predict(probe, hrnd, "herg"),
           provider_predict(probe, tcan, "tox"), provider_predict(probe, trnd, "tox"))
    del probe

model, tok, max_len, _ = me.load("molformer-full")
me.set_deterministic(model, True)
ph_c, _ = me.predict(model, tok, hcan, max_len); ph_r, _ = me.predict(model, tok, hrnd, max_len)
_, pt_c = me.predict(model, tok, tcan, max_len); _, pt_r = me.predict(model, tok, trnd, max_len)
report("MolFormer-full (det)", ph_c, ph_r, pt_c, pt_r)
