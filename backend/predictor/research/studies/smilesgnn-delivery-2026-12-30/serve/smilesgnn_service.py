"""Single entry point for the SMILESGNN models in this package: validation, standardisation (ClinTox), scoring, calibration and labels.

    from smilesgnn_service import SmilesGNNService
    svc = SmilesGNNService()                                   # package root is found from this file's location
    svc.predict('herg', ['CCO', 'bad smiles'])                  # model defaults to DEFAULT['herg']
    svc.predict('tox21', [...], model='RF + TRcnn')              # per-task dicts
    svc.predict('clintox', [...], model='P1d_joint_comp_aug')
CLI: python smilesgnn_service.py herg "CCO" "c1ccccc1O"   (prints JSON)

Every record: smiles, valid, error, model, and for hERG/ClinTox score, probability (Platt-calibrated), label, threshold; for Tox21 tasks:{task:{score,
probability,label,threshold}}. Labels use the Youden thresholds in checkpoints/decision/*.json (hERG, Tox21: fitted on the validation split; ClinTox: from
pooled CV out-of-fold scores, 59 positives: indicative only). Scores of GP2 models are ranking scores. Invalid SMILES never raise."""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('SMILESGNN_PACKAGE', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'checkpoints/hybrid'))
sys.path.insert(0, str(ROOT / 'checkpoints/smilesgnn_heads'))
from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog('rdApp.*')
import hybrid_models as H  # noqa: E402

TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
DEFAULT = {'herg': 'C8 + GP2', 'tox21': 'RF + TRcnn', 'clintox': 'P1d_joint_comp_aug'}
MODELS = {'herg': ['C8', 'KD8', 'RF', 'GP2', 'RF + C8', 'C8 + GP2', 'KD8 + GP2'], 'tox21': ['TRcnn', 'RF', 'RF + TRcnn', 'GP2_ICM'],
          'clintox': ['P1d_joint_comp_aug', 'P1d_joint_std', 'RF', 'GP2']}


class SmilesGNNService:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.h = H.Hybrid(self.root / 'checkpoints/hybrid', heads=self.root / 'checkpoints/smilesgnn_heads')
        self.dec = {d: json.load(open(self.root / f'checkpoints/decision/{d}.json'))['models'] for d in DEFAULT}

    def _scores(self, endpoint, smiles):
        return getattr(self.h, endpoint)(smiles)

    @staticmethod
    def _sig(e, s):
        return float(1 / (1 + np.exp(-(e['platt_coef'] * s + e['platt_intercept']))))

    def predict(self, endpoint, smiles, model=None):
        if endpoint not in DEFAULT:
            raise ValueError(f'endpoint must be one of {list(DEFAULT)}')
        model = model or DEFAULT[endpoint]
        if model not in MODELS[endpoint]:
            raise ValueError(f'model for {endpoint} must be one of {MODELS[endpoint]}')
        smiles = list(smiles)
        recs = [dict(smiles=s, valid=False, error=None, model=model) for s in smiles]
        good = []
        for i, s in enumerate(smiles):
            try:
                if not isinstance(s, str) or Chem.MolFromSmiles(s.strip()) is None:
                    raise ValueError('unparseable SMILES')
                if endpoint == 'clintox':
                    H.standardise(s.strip())
                good.append(i)
            except Exception as e:  # noqa: BLE001
                recs[i]['error'] = str(e)
        scored = {}
        try:
            chunk_results = self._scores(endpoint, [smiles[i].strip() for i in good]) if good else None
        except Exception:  # isolate a molecule the encoder cannot handle
            chunk_results = None
            for i in good:
                try:
                    r = self._scores(endpoint, [smiles[i].strip()])
                    scored[i] = r[model][0]
                except Exception as e:  # noqa: BLE001
                    recs[i]['error'] = f'featurisation failed: {e}'
        if chunk_results is not None:
            for k, i in enumerate(good):
                scored[i] = chunk_results[model][k]
        for i, v in scored.items():
            r = recs[i]
            r['valid'] = True
            if endpoint == 'tox21':
                r['tasks'] = {}
                for j, t in enumerate(TASKS):
                    e = self.dec['tox21'][model].get(t)
                    d = dict(score=float(v[j]))
                    if e:
                        p = self._sig(e, v[j])
                        d.update(probability=p, threshold=e['threshold_probability'], label=int(p >= e['threshold_probability']))
                    r['tasks'][t] = d
            else:
                e = self.dec[endpoint][model]
                p = self._sig(e, v)
                r.update(score=float(v), probability=p, threshold=e['threshold_probability'], label=int(p >= e['threshold_probability']))
        return recs


if __name__ == '__main__':
    print(json.dumps(SmilesGNNService().predict(sys.argv[1], sys.argv[2:]), indent=1))
