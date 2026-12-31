"""Check the saved hybrid artifacts reproduce the frozen-test scores of the evaluated runs (hERG, Tox21), and that featurize equals the ClinTox eval features."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import s8paths, final_test as F, final_test_clintox as C
import hybrid_models as H
h = H.Hybrid(HERE / 'hybrid', heads=HERE / 'checkpoints')
te = pd.read_csv(F.SPLITS / 'herg_test.csv'); y = te.y.values
r = h.herg(te.smiles.str.strip().tolist())
old = np.load(F.OUT / 'gp2_test_scores.npz'); rfold = np.load(F.OUT / 'rf_test_scores.npz')
print('hERG GP2 max |diff| vs evaluated', np.abs(r['GP2'] - old['GP2_(memory_alone)']).max())
print('hERG RF  max |diff| vs evaluated', np.abs(r['RF'] - rfold['herg']).max())
for k, v in r.items():
    print(f'  hERG {k:12s} AUROC {roc_auc_score(y, v):.4f}')
d = pd.read_csv(F.SPLITS / 'tox21_test.csv'); yt = d[F.TASKS].values.astype(float)
t = h.tox21(d.smiles.str.strip().tolist())
def macro(y, p):
    return np.mean([roc_auc_score(y[m, j], p[m, j]) for j in range(12) for m in [~np.isnan(y[:, j])] if len(set(y[m, j])) == 2])
gi = np.load(F.OUT / 'gp2_icm_test_scores.npz')
print('Tox21 GP2 ICM max |diff|', np.abs(t['GP2_ICM'] - gi['GP2-ICM_(multi-task)']).max(), '| ST', np.abs(t['GP2_ST'] - gi['GP2-ST_(weighted,_independent)']).max())
print('Tox21 RF max |diff|', np.abs(t['RF'] - rfold['tox']).max())
for k, v in t.items():
    print(f'  Tox21 {k:18s} macro AUROC {macro(yt, v):.4f}')
smi = ['CCO', 'c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1CCC[C@H]1c1cccnc1']
print('ClinTox featurize == eval features:', np.allclose(np.nan_to_num(H.featurize(smi)), np.nan_to_num(C.rf_features(smi)), atol=1e-4))
c = h.clintox(['CC(=O)Oc1ccccc1C(=O)O.[Na+]', 'CN1CCC[C@H]1c1cccnc1'])
print('ClinTox runs:', {k: np.round(v, 3).tolist() for k, v in c.items()})
