"""Apply the v8 final reference RF recipe to the train-only v8 folds.

This is NOT the v6/CV RF, nor the v5 stack. Only keys named *_train_* are
accessed in the structure cache. No evaluation split labels are opened.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from rdkit import Chem, RDLogger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V8 = ROOT / 'smilesgnn-v8'
TR = ROOT / 'v3-cases-run/smilesgnn-v3-cases/data/splits'
CACHE = ROOT / 'checkpoint-eval-2026-12-28/out/feats.npz'


def train_only(ds, meta):
    path = TR / f'{ds}_train.csv'
    table = pd.read_csv(path)
    y = meta[ds + '_y']
    np.testing.assert_array_equal(table.iloc[:, 1:].values, y)
    for part in ['p2', 'p3']:
        protocol = json.loads((V8 / f'inputs/partition{part[-1]}_protocol.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol['datasets'][ds]['train_sha']
        csv = pd.read_csv(V8 / f'inputs/partition{part[-1]}_folds.csv')
        rows = csv[csv.dataset == ds]
        np.testing.assert_array_equal(rows.row, np.arange(len(y)))
        np.testing.assert_array_equal(rows.fold, meta[f'{ds}_{part}'])
    with np.load(CACHE, allow_pickle=False) as z:
        prefix = ds + '_train_'
        assert z[prefix + 'ok'].all()
        RDLogger.DisableLog('rdApp.warning')
        can = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in table.smiles]
        np.testing.assert_array_equal(can, z[prefix + 'can'])
        fp = np.hstack((z[prefix + 'cnt'], z[prefix + 'maccs']))
        desc = np.clip(z[prefix + 'desc'], -1e6, 1e6)
    assert len(y) == len(fp) == len(desc)
    return y, fp, desc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    print('sklearn', sklearn.__version__, 'n_jobs', args.jobs, flush=True)
    meta = dict(np.load(V8 / 'inputs/analysis_meta.npz', allow_pickle=False))
    out = HERE / 'cache'
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    for ds in ('herg', 'tox21'):
        y, fp, desc = train_only(ds, meta)
        for part in ['p2', 'p3']:
            fold = meta[f'{ds}_{part}']
            group = meta[f'{ds}_group']
            for f in np.unique(fold):
                tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                assert not set(group[tr]).intersection(group[ev])
                path = out / f'RFfinal_{ds}_{part}_f{f}.npz'
                h = hashlib.sha256()
                for a in [tr, ev, y, fp, desc]:
                    h.update(a.tobytes())
                h.update(Path(__file__).read_bytes())
                h.update(sklearn.__version__.encode())
                tag = h.hexdigest()
                if path.exists():
                    with np.load(path) as old:
                        assert old['tag'].item() == tag
                        np.testing.assert_array_equal(old['row'], ev)
                        p = old['p']
                else:
                    med = np.nanmedian(desc[tr], axis=0)
                    x = np.hstack([fp, np.where(np.isnan(desc), med, desc)]).astype(np.float32)
                    p = np.zeros((len(ev), y.shape[1]))
                    for j, a in enumerate(y.T):
                        ix = tr[np.isfinite(a[tr])]
                        clf = RandomForestClassifier(n_estimators=500 if ds == 'herg' else 300,
                                                     n_jobs=args.jobs, random_state=0,
                                                     class_weight=None if ds == 'herg' else 'balanced_subsample')
                        p[:, j] = clf.fit(x[ix], a[ix].astype(int)).predict_proba(x[ev])[:, 1]
                    tmp = path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp, row=ev, p=p, tag=tag)
                    os.replace(tmp, path)
                scores = [roc_auc_score(a[m], b[m]) for a, b in zip(y[ev].T, p.T) for m in [np.isfinite(a)]]
                print(ds, part, int(f), len(ev), f'{np.mean(scores):.6f}', round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    main()
