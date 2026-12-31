"""Runtime for the fitted non-neural parts of the hybrid models: RandomForest and the GP2 graph memory (hERG, Tox21 and ClinTox).
Self-contained next to checkpoints/smilesgnn_heads/load_checkpoint.py (same code/ folder rules).

    from hybrid_models import Hybrid
    h = Hybrid('hybrid')                                   # folder with the fitted artifacts
    h.herg(['CCO', ...])        -> dict of scores: RF, GP2, C8, KD8, 'RF + C8', 'C8 + GP2', 'KD8 + GP2'
    h.tox21([...])              -> RF (n,12), TRcnn (n,12), GP2_ST / GP2_ICM (n,12), 'RF + TRcnn' (n,12)
    h.clintox([...])            -> standardised internally: RF, GP2, P1d_joint_comp_aug, P1d_joint_std
Scores combine per molecule (probability means), unlike the rank-mean mixes of the evaluation tables, which need a batch. Memory and RF
files contain representations of the training molecules; keep them inside your deployment. sklearn/numpy/scipy versions must match
hybrid/VERSIONS.txt (pickles)."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get('SMILESGNN_CODE', HERE.parent.parent / 'code'))
sys.path.insert(0, str(CODE / 'smilesgnn-v10-study'))
sys.path.insert(0, str(Path(os.environ.get('SMILESGNN_HEADS_CODE', HERE.parent / 'smilesgnn_heads'))))
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog('rdApp.*')
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_L, _U, _N = (rdMolStandardize.LargestFragmentChooser(preferOrganic=True), rdMolStandardize.Uncharger(), rdMolStandardize.Normalizer())


def standardise(smiles):
    m = Chem.MolFromSmiles(smiles)
    m = _U.uncharge(_L.choose(_N.normalize(m)))
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


def featurize(smiles):
    """ECFP4 counts (2048) + MACCS (167) + 217 RDKit descriptors (non-finite -> nan), the exact layout the forests were fitted on."""
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        cnt = _GEN.GetCountFingerprintAsNumPy(m).astype(np.float32)
        mac = np.zeros(167, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), mac)
        d = np.array([f(m) for _, f in Descriptors.descList], dtype=np.float64)
        d[~np.isfinite(d)] = np.nan
        rows.append(np.concatenate([cnt, mac, np.clip(d, -1e6, 1e6).astype(np.float32)]))
    return np.stack(rows)


def _graphs(smiles):
    from load_checkpoint import _encode
    a = _encode(list(smiles))
    return [(a['nodes'][i], a['edges'][i], a['n'][i]) for i in range(len(smiles))]


class GP2:
    """Graph memory (v10 G + P kernel). kind 'binary': one ridge (hERG, ClinTox); 'st'/'icm': 12 tasks (Tox21)."""

    def __init__(self, path):
        self.z = joblib.load(path)

    def _k(self, smiles):
        from v10_memory import encode, kernel
        _, q = encode(_graphs(smiles), self.z['vocab'])
        return kernel(q, self.z['reference'])

    def score(self, smiles):
        k = self._k(smiles)
        z = self.z
        if z['kind'] == 'binary':
            return z['mean'] + k @ z['alpha']
        return {'GP2_ST': k @ z['coef_st'], 'GP2_ICM': k @ z['coef_icm']}


class Forest:
    def __init__(self, path):
        self.z = joblib.load(path)

    def score(self, smiles):
        x = featurize(smiles)
        med = self.z['median']
        x = np.where(np.isfinite(x), x, med)
        if self.z['kind'] == 'binary':
            return self.z['model'].predict_proba(x)[:, 1]
        return np.column_stack([m.predict_proba(x)[:, 1] for m in self.z['model']])


class Hybrid:
    def __init__(self, folder=HERE, heads=None):
        self.f = Path(folder)
        self.heads = Path(heads) if heads else HERE.parent / 'smilesgnn_heads'
        self._cache = {}

    def _get(self, key, cls, rel):
        if key not in self._cache:
            self._cache[key] = cls(self.f / rel)
        return self._cache[key]

    def _nets(self, ds, names):
        from load_checkpoint import load_net, predict_smiles
        out = {}
        root = self.heads / ds
        for name in names:
            ps = []
            for s in range(3):
                key = (ds, name, s)
                if key not in self._cache:
                    self._cache[key] = load_net(root / f'{name}_s{s}.pt')
                net, cfg = self._cache[key]
                ps.append(predict_smiles(net, cfg, self._cur))
            out[name] = np.mean(ps, axis=0)
        return out

    def herg(self, smiles):
        self._cur = list(smiles)
        rf = self._get('rf_herg', Forest, 'herg/rf.joblib').score(smiles)
        gp = self._get('gp_herg', GP2, 'herg/gp2.joblib').score(smiles)
        n = self._nets('herg', ['dist_C_hard', 'dist_C_ens'])
        c8, kd8 = n['dist_C_hard'].reshape(-1), n['dist_C_ens'].reshape(-1)
        return {'RF': rf, 'GP2': gp, 'C8': c8, 'KD8': kd8, 'RF + C8': (rf + c8) / 2, 'C8 + GP2': (c8 + gp) / 2, 'KD8 + GP2': (kd8 + gp) / 2}

    def tox21(self, smiles):
        self._cur = list(smiles)
        rf = self._get('rf_tox', Forest, 'tox21/rf.joblib').score(smiles)
        gp = self._get('gp_tox', GP2, 'tox21/gp2.joblib').score(smiles)
        tr = self._nets('tox21', ['ft_joint_TRcnn', 'ft_joint_comp_TRcnn'])
        return {'RF': rf, **gp, 'TRcnn': tr['ft_joint_TRcnn'], 'TRcnn_joint_comp': tr['ft_joint_comp_TRcnn'], 'RF + TRcnn': (rf + tr['ft_joint_TRcnn']) / 2}

    def clintox(self, smiles):
        std = [standardise(s) for s in smiles]
        self._cur = std
        rf = self._get('rf_cl', Forest, 'clintox/rf.joblib').score(std)
        gp = self._get('gp_cl', GP2, 'clintox/gp2.joblib').score(std)
        n = self._nets('clintox', ['P1d_joint_comp_aug', 'P1d_joint_std'])
        return {'RF': rf, 'GP2': gp, 'P1d_joint_comp_aug': n['P1d_joint_comp_aug'].reshape(-1), 'P1d_joint_std': n['P1d_joint_std'].reshape(-1)}
