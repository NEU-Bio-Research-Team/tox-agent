"""Cache atom-aligned SMILES, Hu-style graph inputs, local properties and distance labels."""
import json
from multiprocessing import get_context
import re
import zlib

import numpy as np
from rdkit import Chem

from corpus import CLEAN, DATA, SPLITS, sha, smiles, verify

LEX = re.compile(r'\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops*]|%\d{2}|\d|[-=#:/.\\()~<>$]')
ATOM = re.compile(r'\[?\d*(Br|Cl|[A-Z][a-z]?|[a-z]+|\*)')
BONDS = ['SINGLE','DOUBLE','TRIPLE','AROMATIC']
DIRS = ['NONE','ENDUPRIGHT','ENDDOWNRIGHT']
SPECIAL = ('<pad>', '<unk>', '<mask>', '<ring>')
SETS = ('zinc','herg_train','herg_val','tox21_train','tox21_val')
VIEWS = 4


def dictionary():
    # No downstream vocabulary fitting. Reserve ids for syntax, elements and ZINC tokens.
    table = Chem.GetPeriodicTable()
    syms = {f'[{table.GetElementSymbol(i)}]' for i in range(1,119)}
    extra = set('BCNOPSFIbcnops*/\\.#:-=()~<>$') | {'Cl', 'Br', '[C@H]', '[C@@H]', '[C@]', '[C@@]'}
    for line in CLEAN.read_text().splitlines():
        extra.update(t for t in LEX.findall(line) if not t.isdigit() and not t.startswith('%'))
    return {t:i for i,t in enumerate([*SPECIAL, *sorted(syms|extra)])}


def view(m, vocab, perm):
    n = m.GetNumAtoms()
    if perm is None:
        order = np.arange(n)
        s = Chem.MolToSmiles(m)
    else:
        order = perm
        m = Chem.RenumberAtoms(m, perm.tolist())
        s = Chem.MolToSmiles(m, canonical=False)
    written = json.loads(m.GetProp('_smilesAtomOutputOrder'))
    a = order[written]
    tokens = LEX.findall(s)
    if ''.join(tokens) != s or sorted(a) != list(range(n)):
        raise ValueError(f'Unmapped SMILES {s}')
    pos = np.full(n, -1, np.int16)
    twin = np.zeros(len(tokens), dtype=np.int16)  # 1-based, zero if not a ring token
    stack, i = {}, 0
    for j, t in enumerate(tokens):
        atom = ATOM.match(t)
        if atom:
            if atom.group(1).capitalize() != m.GetAtomWithIdx(written[i]).GetSymbol():
                raise ValueError(f'Bad atom map in {s}')
            pos[a[i]] = j
            i += 1
        elif t.isdigit() or t.startswith('%'):
            if t in stack:
                k = stack.pop(t)
                twin[k], twin[j] = j+1, k+1
            else:
                stack[t] = j
            tokens[j] = '<ring>'
    if i != n or (pos<0).any() or stack:
        raise ValueError(f'Missing atom or unmatched ring in {s}')
    return [vocab.get(t, 1) for t in tokens], pos, twin, s


def encode(s, vocab):
    m = Chem.MolFromSmiles(s)
    if not m or not m.GetNumAtoms():
        raise ValueError(f'Cannot parse {s}')
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    n = m.GetNumAtoms()
    rng = np.random.default_rng(zlib.crc32(s.encode()))
    versions = [view(m, vocab, None)]
    seen = {versions[0][-1]}
    for _ in range(VIEWS-1):
        for attempt in range(4):
            alternate = view(m, vocab, rng.permutation(n))
            if alternate[-1] not in seen:
                break
        versions.append(alternate)
        seen.add(alternate[-1])
    nodes = []
    for atom in m.GetAtoms():
        z = atom.GetAtomicNum()
        chir = min(2, int(atom.GetChiralTag()))
        cip = atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else ''
        nodes.append([z,chir,atom.GetFormalCharge(),atom.GetTotalNumHs(),atom.GetIsAromatic(),
                      atom.IsInRing(),atom.GetDegree(),int(atom.GetHybridization()),cip=='R',cip=='S'])
    edges = []
    for b in m.GetBonds():
        typ, direction = str(b.GetBondType()), str(b.GetBondDir())
        edges.append([b.GetBeginAtomIdx(),b.GetEndAtomIdx(),BONDS.index(typ) if typ in BONDS else 4,
                      DIRS.index(direction) if direction in DIRS else 2])
    d = Chem.GetDistanceMatrix(m)
    bins = np.where((d > 0) & (d < n), np.digitize(d, [1,3,6,10]), 0).astype('uint8')
    return nodes, edges, versions, bins


def chunk(args):
    strings, vocab = args
    mols = [encode(s, vocab) for s in strings]
    b = len(mols)
    a = max(len(m[0]) for m in mols)
    e = max(len(m[1]) for m in mols)
    l = max(len(v[0]) for m in mols for v in m[2])
    out = dict(nodes=np.zeros((b,a,10),'int16'), edges=np.full((b,e,4),-1,'int16'),
               pos=np.zeros((b,VIEWS,a),'int16'), ids=np.zeros((b,VIEWS,l),'int16'),
               ring=np.zeros((b,VIEWS,l),'int16'), bins=np.zeros((b,a,a),'uint8'),
               n=np.zeros(b,'int16'))
    for i, (nodes, edges, versions, bins) in enumerate(mols):
        n = out['n'][i] = len(nodes)
        out['nodes'][i,:n] = nodes
        if edges:
            out['edges'][i,:len(edges)] = edges
        out['bins'][i,:n,:n] = bins
        for j, (tok, pos, ring, _) in enumerate(versions):
            out['pos'][i,j,:n] = pos
            out['ids'][i,j,:len(tok)] = tok
            out['ring'][i,j,:len(tok)] = ring
    return out


def source(name):
    if name not in SETS:
        raise ValueError(name)
    return CLEAN if name=='zinc' else SPLITS / f'{name}.csv'


def metadata(name):
    return dict(code=sha(__file__), source=sha(source(name)), vocab=sha(DATA/'vocab.json'))


def check(name):
    info = json.loads((DATA/f'{name}.json').read_text())
    if info['inputs'] != metadata(name):
        raise RuntimeError(f'Rebuild features for {name}')
    return info


def prepare(name, vocab, pool):
    marker = DATA/f'{name}.json'
    f = DATA/f'{name}.npz'
    if marker.exists() and f.exists() and json.loads(marker.read_text())['inputs']==metadata(name):
        if check(name)['sha']==sha(f):
            print('Verified', name, flush=True)
            return
    rows = CLEAN.read_text().splitlines() if name=='zinc' else smiles(source(name))
    jobs = ((rows[i:i+512],vocab) for i in range(0,len(rows),512))
    parts = []
    for ix, part in enumerate(pool.imap(chunk, jobs)):
        parts.append(part)
        if (ix+1)%100==0:
            print(name, (ix+1)*512, flush=True)
    full = {}
    for key in list(parts[0]):
        blocks = [part.pop(key) for part in parts]
        size = np.max([b.shape[1:] for b in blocks],axis=0).astype(int)
        full[key] = np.full((len(rows), *size), -1 if key=='edges' else 0, blocks[0].dtype)
        start = 0
        for b in blocks:
            full[key][(slice(start,start+len(b)),*[slice(0,d) for d in b.shape[1:]])] = b
            start += len(b)
    tmp = f.with_suffix('.tmp.npz')
    np.savez(tmp, **full)
    tmp.replace(f)
    info = dict(inputs=metadata(name), sha=sha(f), rows=len(rows), max_atoms=full['bins'].shape[1],
                max_tokens=full['ids'].shape[2], unknown=int((full['ids']==1).sum()),
                different=int((full['ids'][:,0]!=full['ids'][:,1]).any(1).sum()))
    marker.write_text(json.dumps(info,indent=2)+'\n')
    print(name, info, flush=True)


def main():
    verify()
    vocab = dictionary()
    (DATA/'vocab.json').write_text(json.dumps(vocab, indent=1)+'\n')
    with get_context('spawn').Pool(10) as pool:
        for name in (*SETS[1:], 'zinc'):
            prepare(name, vocab, pool)


if __name__ == '__main__':
    main()
