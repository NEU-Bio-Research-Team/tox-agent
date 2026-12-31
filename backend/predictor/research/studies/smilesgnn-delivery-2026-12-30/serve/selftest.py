"""Run after porting: python selftest.py [--write-golden]. Compares every endpoint/model on 12 fixed molecules with golden.json (scores within 2e-3,
labels identical). CPU and GPU agree to about 1e-4."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from smilesgnn_service import MODELS, SmilesGNNService  # noqa: E402

SMILES = ['CCO', 'c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1CCC[C@H]1c1cccnc1', 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
          'CN(C)CCCN1c2ccccc2CCc2ccccc21', 'O=C(O)c1ccccc1O', 'CC(=O)Nc1ccc(O)cc1', 'Clc1ccc(cc1)C(c1ccc(Cl)cc1)C(Cl)(Cl)Cl',
          'CC(=O)Oc1ccccc1C(=O)O.[Na+]', 'C1CCCCC1N', 'not a smiles']


def run(svc):
    out = {}
    for ep, models in MODELS.items():
        for m in models:
            recs = svc.predict(ep, SMILES, model=m)
            out[f'{ep}|{m}'] = [r['tasks'] if 'tasks' in r else ({k: r[k] for k in ('score', 'probability', 'label')} if r['valid'] else None) for r in recs]
    return out


if __name__ == '__main__':
    got = run(SmilesGNNService())
    gp = HERE / 'golden.json'
    if '--write-golden' in sys.argv:
        json.dump(got, open(gp, 'w'), indent=1)
        print('golden written', len(got), 'model/endpoint sets')
        sys.exit(0)
    gold = json.load(open(gp))
    bad = 0
    def flat(x):
        if x is None:
            return None
        if 'score' in x:
            return [x['score'], x['probability'], x['label']]
        return [v for t in x.values() for v in (t['score'], t.get('probability', 0.0), t.get('label', 0))]
    for k in gold:
        for i, (a, b) in enumerate(zip(gold[k], got[k])):
            fa, fb = flat(a), flat(b)
            if (fa is None) != (fb is None):
                print('MISMATCH validity', k, i); bad += 1; continue
            if fa is None:
                continue
            fa, fb = np.array(fa, float), np.array(fb, float)
            # compare scores/probabilities by tolerance, labels exactly (labels are every third value)
            lab = np.arange(len(fa)) % 3 == 2
            if not np.allclose(fa[~lab], fb[~lab], atol=2e-3) or (fa[lab] != fb[lab]).sum() > 0:
                print('MISMATCH', k, i, SMILES[i]); bad += 1
    print('selftest', 'PASSED' if not bad else f'FAILED ({bad} mismatches)', f'({len(gold)} sets x {len(SMILES)} molecules)')
    sys.exit(1 if bad else 0)
