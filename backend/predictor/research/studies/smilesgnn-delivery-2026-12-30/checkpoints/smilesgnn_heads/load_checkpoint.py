"""Rebuild an exported SMILESGNN head and predict from SMILES strings. Self-contained: needs only this package's code/ folder.
    python load_checkpoint.py checkpoints/herg/dist_C_hard_s0.pt "CCO" "c1ccccc1O"
    # or: from load_checkpoint import load_net, predict_smiles
Python >= 3.11 with torch, torch_geometric, rdkit, numpy. Set SMILESGNN_CODE to the code/ folder if it is not at ../../code.
Outputs are sigmoid probabilities, shape (n, n_tasks). Tox21 heads were trained with the pos_weight-balanced loss, so use them for ranking, not as
calibrated risks. hERG/Tox21 inputs: canonical RDKit SMILES. ClinTox heads: standardised SMILES (see cfg['input']); raw strings give meaningless scores."""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get('SMILESGNN_CODE', HERE.parent.parent / 'code'))
os.environ.setdefault('SMILESGNN_WS', str(CODE))
for p in (CODE / 'smilesgnn-v8', CODE / 'smilesgnn-v7', CODE / 'smilesgnn-v6'):
    sys.path.insert(0, str(p))
import s8paths  # noqa: F401,E402  (puts v6/v7 on sys.path; does not verify data)
from batches import DEVICE, vocabulary  # noqa: E402
from features import chunk  # noqa: E402
from s8models import MODELS  # noqa: E402


def load_net(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['cfg']
    ds = 'tox21' if cfg['dataset'] == 'tox21' else 'herg'
    case, build = MODELS[ds][cfg['model']]
    net = build(len(vocabulary()), len(cfg['tasks']), case)
    net.load_state_dict(ck['state_dict'], strict=True)
    return net.to(DEVICE).eval(), cfg


def _encode(strings):
    vocab = vocabulary()
    parts = [chunk((strings[i:i + 256], vocab)) for i in range(0, len(strings), 256)]
    out = {}
    for key in parts[0]:
        blocks = [p[key] for p in parts]
        size = np.max([b.shape[1:] for b in blocks], axis=0).astype(int)
        arr = np.full((len(strings), *size), -1 if key == 'edges' else 0, blocks[0].dtype)
        s = 0
        for b in blocks:
            arr[(slice(s, s + len(b)), *[slice(0, d) for d in b.shape[1:]])] = b
            s += len(b)
        out[key] = arr
    return out


def predict_smiles(net, cfg, smiles, batch=128):
    from batches import Pool
    arrays = _encode(list(smiles))
    pool = object.__new__(Pool)
    pool.x = {k: torch.as_tensor(v, device=DEVICE) for k, v in arrays.items()}
    pool.n = len(smiles)
    pool.y = None
    pool.axes = torch.arange(pool.x['nodes'].size(1), device=DEVICE)
    out = []
    with torch.inference_mode():
        for ix in torch.arange(pool.n, device=DEVICE).split(batch):
            out.append(net(pool.batch(ix), torch.zeros_like(ix)).sigmoid().cpu().numpy())
    return np.concatenate(out)


if __name__ == '__main__':
    net, cfg = load_net(sys.argv[1])
    for s, p in zip(sys.argv[2:], predict_smiles(net, cfg, sys.argv[2:])):
        print(s, np.round(p, 4))
