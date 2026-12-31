"""Extract, for every ClinTox string used by any version, the production dual-head checkpoints' pooled embedding, Tox21 probabilities
(12) and hERG probability. Read-only on checkpoints. Backbones: ChemBERTa-v1, ChemBERTa-quick, PubChem-v1 (explainer handoff copies),
MolFormer-full, MolFormer-quick (tox-agent weights, pinned MolFormer classes from checkpoint-eval). Deterministic MolFormer features.
Output: runs/final/prod_emb_<backbone>.npz with strings, emb, tox21, herg."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
ROOT = Path('/home/mluser/BRT-FDA/MinhQuang/smilesgnn')
HANDOFF = ROOT / 'explainer-run/explainer-handoff-2026-12-28'
sys.path.insert(0, str(HANDOFF / 'backend/predictor/src'))
sys.path.insert(0, str(ROOT / 'checkpoint-eval-2026-12-28/scripts'))
sys.path.insert(0, str(ROOT / 'checkpoint-eval-2026-12-28'))
sys.dont_write_bytecode = True
import molformer_eval as ME  # noqa: E402
from toxpred.scientific.models.chemberta_dual_head import create_chemberta_dual_head_model  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
import json  # noqa: E402

OUT = Path('/home/mluser/BRT-FDA/MinhQuang/smilesgnn/smilesgnn-v8/runs/final')
DEV = torch.device('cpu')
torch.set_num_threads(10)


def load_chemberta(dirname):
    d = HANDOFF / '.data/models' / dirname
    ck = torch.load(d / 'best_model.pt', map_location='cpu', weights_only=True)
    mc = ck['model_config']
    model = create_chemberta_dual_head_model(pretrained_model=ck['pretrained_model'], num_tox21_tasks=12, dropout=float(mc['dropout']),
                                             use_herg_mlp=bool(mc['use_herg_mlp']), herg_hidden_dim=int(mc['herg_hidden_dim']),
                                             base_config_dir=str(d / 'base_model'))
    print(dirname, model.load_state_dict(ck['model_state_dict'], strict=True), flush=True)
    tok = AutoTokenizer.from_pretrained(str(d / 'tokenizer'), local_files_only=True)
    return model.eval(), tok, int(ck['max_length'])


def extract(model, tok, max_len, strings, bs=64):
    model.to(DEV)
    order = np.argsort([len(x) for x in strings])
    emb, tox, herg = [None] * len(strings), np.zeros((len(strings), 12)), np.zeros(len(strings))
    for i in range(0, len(strings), bs):
        idx = order[i:i + bs]
        enc = tok([strings[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(DEV)
        with torch.inference_mode():
            e = model.encode(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'])
            h = model.forward_heads(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'])
        for k, j in enumerate(idx):
            emb[j] = e[k].float().cpu().numpy()
        tox[idx] = torch.sigmoid(h['tox21_logits']).float().cpu().numpy()
        herg[idx] = torch.sigmoid(h['herg_logits']).float().cpu().numpy().reshape(-1)
    return np.stack(emb), tox, herg


def main():
    strings = json.load(open(OUT / 'clintox_prod_strings.json'))
    print(len(strings), 'unique strings', flush=True)
    jobs = {'chemberta-v1': lambda: load_chemberta('pretrained_2head_herg_chemberta_model'),
            'chemberta-quick': lambda: load_chemberta('pretrained_2head_herg_chemberta_quick'),
            'pubchem-v1': lambda: load_chemberta('pretrained_2head_herg_pubchem_model')}
    for name in ('molformer-full', 'molformer-quick'):
        def mk(n=name):
            model, tok, ml, _ = ME.load(n)
            ME.set_deterministic(model, True)
            return model, tok, ml
        jobs[name] = mk
    for name, make in jobs.items():
        path = OUT / f'prod_emb_{name}.npz'
        if path.exists():
            continue
        model, tok, ml = make()
        e, t, h = extract(model, tok, ml, strings)
        np.savez_compressed(path, strings=np.array(strings, dtype=object), emb=e, tox21=t, herg=h)
        print(name, 'saved', e.shape, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
