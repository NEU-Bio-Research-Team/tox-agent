"""Filter unlabeled ZINC against the union of all folds. Reads only SMILES."""
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize as std
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / 'v3-cases-run' / 'smilesgnn-v3-cases'
SPLITS = V3 / 'data/splits'
SOURCE = V3 / 'data/corpus/zinc250k.csv'
EXT = V3 / 'data/external/herg_chembl37_2021plus.csv'
DATA = HERE / 'data'
CLEAN = DATA / 'zinc_clean.smi'
AUDIT = DATA / 'audit.json'
RDLogger.DisableLog('rdApp.*')
norm = std.Normalizer()
lfc = std.LargestFragmentChooser(preferOrganic=True)
unch = std.Uncharger()
morgan = GetMorganGenerator(radius=2, fpSize=2048)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    files = sorted(SPLITS.glob('*.csv')) + [EXT]
    assert all((SPLITS/f'{ds}_{sp}.csv') in files
               for ds in ['herg','tox21','clintox_paper',*[f'clintox_cts5_f{i}' for i in range(5)]]
               for sp in ['train','val','test'])
    return files


def provenance():
    return dict(source=sha(SOURCE), structures={f.name:sha(f) for f in inputs()},
                script=sha(__file__), rdkit=rdBase.rdkitVersion)


def verify():
    report = json.loads(AUDIT.read_text())
    if report['inputs'] != provenance() or report['clean_sha'] != sha(CLEAN):
        raise RuntimeError('Corpus or inputs changed. Rebuild the filtered corpus first.')
    return report


def smiles(file):
    return pd.read_csv(file, usecols=['smiles']).smiles.str.strip().tolist()


def standard(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        raise ValueError('Unparseable input in corpus or exclusion set')
    try:
        p = unch.uncharge(lfc.choose(norm.normalize(m)))
        Chem.SanitizeMol(p)
        return Chem.MolToSmiles(p), False
    except Exception:
        return Chem.MolToSmiles(m), True


def fingerprint(s):
    return np.packbits(morgan.GetFingerprintAsNumPy(Chem.MolFromSmiles(s))).tobytes()


def packed(pool, strings):
    raw = b''.join(pool.map(fingerprint, strings, chunksize=256))
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(strings), 256)


def reject_similar(a, b):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if dev == 'cuda' else torch.float32
    ref = torch.as_tensor(np.unpackbits(b, axis=1), dtype=dtype, device=dev)
    rejected = []
    for start in range(0, len(a), 2048):
        x = torch.as_tensor(np.unpackbits(a[start:start+2048], axis=1), dtype=dtype, device=dev)
        total = x.sum(1).float()[:, None] + ref.sum(1).float()[None]
        overlap = (x @ ref.T).float()
        # Intersection / union >= 4/5, with no floating point threshold ambiguity.
        rejected.append((9 * overlap >= 4 * total).any(1).cpu().numpy())
    return np.concatenate(rejected)


def main():
    DATA.mkdir(exist_ok=True)
    if CLEAN.exists() and AUDIT.exists():
        print(verify()['kept'], 'verified')
        return
    raw = smiles(SOURCE)
    blocked = sorted({s for p in inputs() for s in smiles(p)})
    report = dict(inputs=provenance(), source_rows=len(raw), blocked_raw_unique=len(blocked),
                  threshold=0.8, fingerprint='binary Morgan radius 2, 2048 bits',
                  scope='all hERG, Tox21 and ClinTox splits plus ChEMBL37 external, no labels')
    with get_context('spawn').Pool(10) as pool:
        ref = pool.map(standard, blocked, chunksize=128)
        reference = sorted(set(s for s, _ in ref))
        report.update(reference_parents=len(reference), reference_fallbacks=sum(f for _, f in ref))
        print('Reference parents', len(reference), flush=True)
        zinc = pool.map(standard, raw, chunksize=128)
        unique = sorted(set(s for s, failed in zinc if not failed))
        candidates = sorted(set(unique) - set(reference))
        report.update(zinc_failed=sum(f for _, f in zinc), zinc_unique=len(unique),
                      removed_exact=len(unique)-len(candidates))
        print('Unique ZINC parents', len(unique), flush=True)
        a, b = packed(pool, candidates), packed(pool, reference)
    bad = reject_similar(a, b)
    final = [s for s, fail in zip(candidates, bad) if not fail]
    assert len(final) > 1000 and set(final).isdisjoint(reference)
    tmp = CLEAN.with_suffix('.tmp')
    tmp.write_text('\n'.join(final)+'\n')
    tmp.replace(CLEAN)
    report.update(kept=len(final), removed_near=int(bad.sum()), clean_sha=sha(CLEAN))
    AUDIT.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='inputs'}))


if __name__ == '__main__':
    main()
