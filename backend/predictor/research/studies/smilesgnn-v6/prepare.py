"""Make train/validation atom-aligned inputs. No benchmark labels enter the frozen GIN."""
import hashlib
import json
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger, rdBase

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / 'v3-cases-run' / 'smilesgnn-v3-cases'
SPLITS = BUNDLE / 'data/splits'
CKPT = BUNDLE / 'ckpt/hu_multi.pt'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CACHE = Path(os.environ.get('V6_CACHE', HERE / '.cache'))
DATASETS = ('herg', 'tox21')
LEX = re.compile(r'\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops*]|%\d{2}|\d|[-=#:/.\\()~<>$]')
ATOM = re.compile(r'\[?\d*(Br|Cl|[A-Z][a-z]?|[a-z]+|\*)')
N_REWRITES = 3


def split_path(ds, part):
    assert ds in DATASETS and part in ('train', 'val')
    return SPLITS / f'{ds}_{part}.csv'


def signature(ds):
    h = hashlib.sha256(rdBase.rdkitVersion.encode())
    for p in [Path(__file__), CKPT, BUNDLE/'vendor/pretrained_gnn.py',
              split_path(ds, 'train'), split_path(ds, 'val')]:
        h.update(p.read_bytes())
    return h.hexdigest()


def smiles_view(mol, perm=None):
    """Return tokens and graph-index -> token-index, including non-canonical traversals."""
    n = mol.GetNumAtoms()
    if perm is None:
        m = mol
        perm = np.arange(n)
        s = Chem.MolToSmiles(m)
    else:
        m = Chem.RenumberAtoms(mol, perm.tolist())
        s = Chem.MolToSmiles(m, canonical=False)
    order = perm[json.loads(m.GetProp('_smilesAtomOutputOrder'))]
    tokens = LEX.findall(s)
    if ''.join(tokens) != s or sorted(order) != list(range(n)):
        raise ValueError(f'Uncovered SMILES or incomplete atom permutation: {s}')
    pos = np.full(n, -1, dtype=np.int64)
    i = 0
    for j, t in enumerate(tokens):
        atom = ATOM.match(t)
        if atom:
            k = int(order[i])
            if atom.group(1).capitalize() != mol.GetAtomWithIdx(k).GetSymbol():
                raise ValueError(f'Misaligned atom in {s} at {j}')
            pos[k] = j
            i += 1
        elif t.isdigit() or t.startswith('%'):
            tokens[j] = '<ring>'
    if i != n or (pos < 0).any():
        raise ValueError(f'Missing atom position in {s}')
    return tokens, pos, s


def featurize(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f'Invalid SMILES: {s}')
    n = mol.GetNumAtoms()
    rng = np.random.default_rng(zlib.crc32(s.encode()))
    views = [smiles_view(mol)] + [smiles_view(mol, rng.permutation(n)) for _ in range(N_REWRITES)]
    # Bucket 0 means self, disconnected pair or padding. All other pairs are counted once per direction.
    dist = Chem.GetDistanceMatrix(mol)
    bins = np.where((dist > 0) & (dist < n), np.digitize(dist, [1, 3, 6, 10]), 0)
    return views, bins.astype(np.uint8), rng.permutation(n)


@torch.inference_mode()
def graph_nodes(strings, counts):
    sys.path.insert(0, str(BUNDLE / 'vendor'))
    from pretrained_gnn import HuGNNBackbone, mol_to_graph_hu2020
    from torch_geometric.data import Batch

    net = HuGNNBackbone(300, 5, drop_ratio=0.0)
    weights = torch.load(CKPT, map_location='cpu', weights_only=True)
    net.load_state_dict(weights['backbone'], strict=True)
    net = net.to(DEV).eval()
    result = []
    for start in range(0, len(strings), 256):
        graphs = [mol_to_graph_hu2020(s) for s in strings[start:start+256]]
        assert [g.num_nodes for g in graphs] == counts[start:start+256]
        b = Batch.from_data_list(graphs).to(DEV)
        out = net(b.x, b.edge_index, b.edge_attr)
        result.append(out.half().cpu())
    nodes = torch.cat(result)
    assert len(nodes) == sum(counts) and torch.isfinite(nodes).all()
    return nodes


def prepare(ds):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    # Use a small separate process pool for RDKit before initializing any model.
    frames = [pd.read_csv(split_path(ds, part)) for part in ('train', 'val')]
    assert frames[0].columns.equals(frames[1].columns)
    data = pd.concat(frames, ignore_index=True)
    strings, n_train = data.smiles.tolist(), len(frames[0])
    with ProcessPoolExecutor(4, mp_context=get_context('spawn')) as ex:
        feats = list(ex.map(featurize, strings, chunksize=128))
    vocab = sorted({t for views, _, _ in feats[:n_train] for tokens, _, _ in views for t in tokens})
    ids = {t: i+2 for i, t in enumerate(vocab)}  # pad=0, unknown=1
    counts = [len(x[1]) for x in feats]
    n, v, a = len(data), N_REWRITES + 1, max(counts)
    l = max(len(tok) for views, _, _ in feats for tok, _, _ in views)
    token = np.zeros((n, v, l), dtype=np.int16)
    pos = np.zeros((n, v, a), dtype=np.int16)
    bins = np.zeros((n, a, a), dtype=np.uint8)
    shuffle = np.zeros((n, a), dtype=np.int16)
    for i, (views, dist, perm) in enumerate(feats):
        k = counts[i]
        bins[i, :k, :k] = dist
        shuffle[i, :k] = perm
        for j, (tok, loc, _) in enumerate(views):
            token[i, j, :len(tok)] = [ids.get(t, 1) for t in tok]
            pos[i, j, :k] = loc
    print(ds, 'rows', n_train, n - n_train, 'max atoms/tokens', a, l,
          'vocab', len(ids), 'unseen canonical validation tokens',
          int((token[n_train:, 0] == 1).sum()), flush=True)
    del feats
    h = graph_nodes(strings, counts)
    return dict(signature=signature(ds), nodes=h, counts=torch.tensor(counts),
                tokens=torch.from_numpy(token), pos=torch.from_numpy(pos),
                bins=torch.from_numpy(bins), shuffle=torch.from_numpy(shuffle),
                y=torch.tensor(data.iloc[:, 1:].values, dtype=torch.float32),
                vocab=ids, train_n=n_train, tasks=list(data.columns[1:]))


def load(ds):
    f = CACHE / f'{ds}_{signature(ds)[:16]}.pt'
    if not f.exists():
        CACHE.mkdir(exist_ok=True, parents=True)
        x = prepare(ds)
        tmp = f.with_suffix(f'.{os.getpid()}.tmp')
        torch.save(x, tmp)
        tmp.replace(f)
        return x
    x = torch.load(f, weights_only=True, map_location='cpu')
    assert x['signature'] == signature(ds)
    return x


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.warning')
    for name in DATASETS:
        print(name, load(name)['signature'], flush=True)
