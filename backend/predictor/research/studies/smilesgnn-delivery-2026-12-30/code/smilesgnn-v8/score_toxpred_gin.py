"""Re-score the Tox_pred project's GIN ClinTox checkpoints on its own 146 held-out molecules, raw and standardised strings.
Read-only use of ~/Tox_pred (its scorer loader, its split json). Checks the raw AUROC against the project's recorded test_metrics.json."""
import json
import os
import sys
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, '/home/mluser/Tox_pred')
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from integration.scorer import _GINToxBackbone
from final_test_clintox import standardise

from final_test_clintox import toxpred_dataset
tab, held = toxpred_dataset()
raw = tab.smiles.iloc[held].tolist()
y = tab.y.iloc[held].values.astype(float)
std = [standardise(s) for s in raw]
out, rows = {}, []
for d in ['gnn_gin_clintox', 'gnn_gin_clintox_seed0', 'gnn_gin_clintox_seed1', 'gnn_gin_clintox_seed2',
          'gnn_gin_clintox_seed7', 'gnn_gin_clintox_seed42']:
    bb = _GINToxBackbone(f'/home/mluser/Tox_pred/results/{d}/model/gin.pt')
    pr, ps = bb.predict_proba(raw)[:, 0], bb.predict_proba(std)[:, 0]
    rec = json.load(open(f'/home/mluser/Tox_pred/results/{d}/test_metrics.json'))['auroc_mean']
    out[d] = (pr, ps)
    rows.append((d, rec, roc_auc_score(y, pr), roc_auc_score(y, ps), average_precision_score(y, pr), average_precision_score(y, ps)))
    print(d, 'recorded %.3f | rescored raw %.3f std %.3f | AP raw %.3f std %.3f' % rows[-1][1:], flush=True)
m = np.mean([v[0] for v in out.values()], 0), np.mean([v[1] for v in out.values()], 0)
print('mean of 6 GIN ckpts: raw %.3f std %.3f' % (roc_auc_score(y, m[0]), roc_auc_score(y, m[1])))
np.savez_compressed('runs/final/toxpred_gin_scores.npz', y=y, **{f'{k}|{r}': v[i] for k, v in out.items() for i, r in enumerate(('raw', 'std'))})
