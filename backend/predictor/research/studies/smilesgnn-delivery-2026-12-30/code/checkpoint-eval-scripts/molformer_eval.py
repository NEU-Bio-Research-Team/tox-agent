"""Score the MolFormer dual-head checkpoints on the frozen hERG / Tox21 splits.

Loads each best_model.pt with strict=True through the handoff's own dual-head class (no change to the handoff).
The pinned MolFormer classes are REGISTERED with transformers' Auto* so no trust_remote_code is needed.
Two inference modes: deterministic_eval=True (random-feature buffer = the one stored in the checkpoint) and
deterministic_eval=False (the library default: fresh random features each forward), 5 draws on the test splits.

Never touches the external hERG set. Read-only on checkpoints and data.

usage: python -I molformer_eval.py
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

W = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/checkpoint-eval-2026-12-28")
ROOT = Path("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/explainer-run/explainer-handoff-2026-12-28")
MODELS = Path("/home/mluser/BRT-FDA/MinhQuang/tox-agent/.data/models")
SPL = ROOT / "backend/predictor/research/studies/smilesgnn-v3-cases-2026-12-27/data/splits"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(ROOT / "backend/predictor/src"))
sys.path.insert(0, str(W))

import torch
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(int(os.environ.get("NTHREADS", "10")))

from molformer_hf.configuration_molformer import MolformerConfig          # pinned third-party code (user-approved)
from molformer_hf.modeling_molformer import MolformerModel, MolformerFeatureMap
AutoConfig.register("molformer", MolformerConfig)
AutoModel.register(MolformerConfig, MolformerModel)
from toxpred.scientific.models.chemberta_dual_head import create_chemberta_dual_head_model

TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
         "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
CKPTS = {"molformer-full": "pretrained_2head_herg_molformer_model", "molformer-quick": "pretrained_2head_herg_molformer_quick"}


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def load(name):
    d = MODELS / CKPTS[name]
    ck = torch.load(d / "best_model.pt", map_location="cpu", weights_only=True)
    mc = ck["model_config"]
    model = create_chemberta_dual_head_model(
        pretrained_model=ck["pretrained_model"], num_tox21_tasks=12, dropout=float(mc["dropout"]),
        use_herg_mlp=bool(mc["use_herg_mlp"]), herg_hidden_dim=int(mc["herg_hidden_dim"]),
        base_config_dir=str(W / "molformer_hf"))
    print(f"[{name}] load_state_dict strict=True ->", model.load_state_dict(ck["model_state_dict"], strict=True), flush=True)
    model.eval()
    # The saved tokenizer_config.json points at remote tokenizer classes; tokenizer.json is self-contained
    # (WordLevel + regex pre-tokenizer + TemplateProcessing that adds <bos>/<eos>), so build the fast tokenizer directly.
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(d / "tokenizer" / "tokenizer.json"), bos_token="<bos>", eos_token="<eos>",
        pad_token="<pad>", mask_token="<mask>", unk_token="<unk>", cls_token="<bos>", sep_token="<eos>")
    probe = tok(["CCO"], padding=True, truncation=True, max_length=int(ck["max_length"]))["input_ids"][0]
    print(f"[{name}] tokenizer check: 'CCO' -> {probe} (expect <bos>=0 first, <eos>=1 last, pad id {tok.pad_token_id})", flush=True)
    return model, tok, int(ck["max_length"]), ck


def set_deterministic(model, flag):
    n = 0
    for m in model.modules():
        if isinstance(m, MolformerFeatureMap):
            m.deterministic = flag; n += 1
    return n


def predict(model, tok, smiles, max_length, bs=64):
    order = np.argsort([len(s) for s in smiles])
    herg = np.zeros(len(smiles)); tox = np.zeros((len(smiles), 12))
    for i in range(0, len(smiles), bs):
        idx = order[i:i + bs]
        enc = tok([smiles[j] for j in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            h = model.forward_heads(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        herg[idx] = torch.sigmoid(h["herg_logits"]).numpy().reshape(-1)
        tox[idx] = torch.sigmoid(h["tox21_logits"]).numpy()
    return herg, tox


def load_split(ep, sp):
    df = pd.read_csv(SPL / f"{ep}_{sp}.csv")
    can = [canon(s) for s in df["smiles"]]
    assert all(c is not None for c in can), "unparseable molecule in a frozen split"
    return df, can


def macro_auc(y, p):
    out = []
    for j, t in enumerate(TASKS):
        v = ~np.isnan(y[:, j])
        if v.sum() and len(set(y[v, j])) == 2:
            out.append(roc_auc_score(y[v, j], p[v, j]))
    return float(np.mean(out)), len(out)


if __name__ == "__main__":
    data = {(ep, sp): load_split(ep, sp) for ep in ("herg", "tox21") for sp in ("val", "test")}
    out, summary = {}, {}
    for name in CKPTS:
        t0 = time.time()
        model, tok, max_len, ck = load(name)
        rec = json.load(open(MODELS / CKPTS[name] / "pretrained_2head_herg_tox21_metrics.json"))["test"]
        rec_herg = rec["herg"]["auc_roc"] if "auc_roc" in rec["herg"] else None
        rec_tox = rec["tox21"]["macro_auc_roc"]
        n_fm = set_deterministic(model, True)
        print(f"[{name}] feature-map modules: {n_fm}; max_length {max_len}", flush=True)
        res = {}
        # deterministic mode on val and test
        for sp in ("val", "test"):
            _, can = data[("herg", sp)]
            h, _ = predict(model, tok, can, max_len); out[f"{name}|det|herg|{sp}"] = h
            _, can = data[("tox21", sp)]
            _, t = predict(model, tok, can, max_len); out[f"{name}|det|tox21|{sp}"] = t
        yh = data[("herg", "test")][0]["y"].values
        yt = data[("tox21", "test")][0][TASKS].values.astype(float)
        res["det"] = {"herg_test_auc": float(roc_auc_score(yh, out[f"{name}|det|herg|test"])),
                      "tox21_test_macro": macro_auc(yt, out[f"{name}|det|tox21|test"])[0]}
        print(f"[{name}] deterministic: {res['det']}  | recorded: hERG {rec_herg}, Tox21 {rec_tox}  ({time.time()-t0:.0f}s)", flush=True)
        # stochastic mode: 5 draws on test
        set_deterministic(model, False)
        draws = []
        for k in range(5):
            torch.manual_seed(1000 + k)
            _, can = data[("herg", "test")]; h, _ = predict(model, tok, can, max_len)
            _, can = data[("tox21", "test")]; _, t = predict(model, tok, can, max_len)
            out[f"{name}|sto{k}|herg|test"] = h; out[f"{name}|sto{k}|tox21|test"] = t
            draws.append((float(roc_auc_score(yh, h)), macro_auc(yt, t)[0]))
            print(f"[{name}] stochastic draw {k}: hERG {draws[-1][0]:.4f}  Tox21 {draws[-1][1]:.4f}", flush=True)
        a = np.array(draws)
        res["sto"] = {"herg_mean": a[:, 0].mean(), "herg_sd": a[:, 0].std(ddof=1), "tox21_mean": a[:, 1].mean(), "tox21_sd": a[:, 1].std(ddof=1)}
        # how much do individual predictions move between draws and vs the deterministic mode?
        hs = np.stack([out[f"{name}|sto{k}|herg|test"] for k in range(5)])
        res["sto"]["herg_prob_sd_between_draws_mean"] = float(hs.std(axis=0, ddof=1).mean())
        res["sto"]["herg_prob_absdiff_vs_det_mean"] = float(np.abs(hs - out[f"{name}|det|herg|test"]).mean())
        res["recorded"] = {"herg_test_auc": rec_herg, "tox21_test_macro": rec_tox}
        summary[name] = res
        print(f"[{name}] summary: {json.dumps(res, default=float)}", flush=True)
    np.savez_compressed(W / "out/preds_molformer.npz", **out)
    json.dump(summary, open(W / "out/molformer_summary.json", "w"), indent=1, default=float)
    print("saved")
