"""ClinTox paper split (train 1184 / test 148, 10 positives): v8/v10 model families retrained on clintox_paper_train and
scored once on clintox_paper_test. Descriptive; owner request 2026-12-30. Nothing is selected with it.

ClinTox labels are confounded with how molecules are written (checkpoint-eval-2026-12-28: the restored ClinTox checkpoint
falls from 0.999 on raw strings to 0.40-0.69 once strings are standardised), so every model is scored three ways:
  raw->raw   trained on raw train strings, scored on raw test strings (what the paper split measures)
  raw->std   same model, test strings standardised (normalise, largest organic fragment, neutralise, canonical)
  std->std   trained on standardised train strings, scored on standardised test strings
plus a "clean" subset of std->std: test molecules whose standardised parent is absent from the standardised train+val parents.
Models (fixed here): P1d from the v7 joint / joint_half / joint_comp checkpoint (plain BCE, 16 epochs, batch 128, v8 recipe, seeds 0-2
averaged), P1b from joint (atom-only control), GP2 (v10 GraphMemory, ridge 2I), RF (ECFP4 counts + MACCS + RDKit descriptors, 500 trees),
and the rank-mean of RF+P1d_joint, GP2+P1d_joint, RF+GP2. No validation rows are used for fitting or stopping.
Bootstrap: 2000 paired draws over test molecules, draws with one class dropped (count printed).
"""
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
from v10_memory import GraphMemory  # noqa: E402
import s8pre  # noqa: E402
from batches import DEVICE, Pool, vocabulary  # noqa: E402
from features import chunk  # noqa: E402
from s8models import MODELS  # noqa: E402
from s8recipe import fit_net, to_rows  # noqa: E402
import final_test as F  # noqa: E402

RDLogger.DisableLog('rdApp.*')
SPL = F.SPLITS
_L, _U, _N = (rdMolStandardize.LargestFragmentChooser(preferOrganic=True), rdMolStandardize.Uncharger(),
              rdMolStandardize.Normalizer())


def standardise(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    m = _U.uncharge(_L.choose(_N.normalize(m)))
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


def toxpred_dataset():
    """The Tox_pred project's ClinTox list: canonical SMILES, invalid rows dropped, duplicates removed (copy of its loaders._validate);
    its split json indexes into this list, not into the raw 1478-row file."""
    import json
    tab = pd.read_csv('/home/mluser/Tox_pred/data/clintox.tab', sep='\t')
    smiles, labels, seen = [], [], set()
    for smi, label in zip(tab.Drug, tab.Y.values.astype(np.float32)):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        can = Chem.MolToSmiles(m, canonical=True)
        if can not in seen:
            seen.add(can)
            smiles.append(can)
            labels.append(label)
    held = np.array(json.load(open('/home/mluser/Tox_pred/results/splits/clintox.json'))['test_idx'])
    assert len(smiles) == 1459 and int(np.asarray(labels)[held].sum()) == 12, (len(smiles), np.asarray(labels)[held].sum())
    return pd.DataFrame({'smiles': smiles, 'y': np.asarray(labels, dtype=float)}), held


def encode_strings(strings):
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


def make_pool(strings, y):
    arrays = encode_strings(strings)
    pool = object.__new__(Pool)
    pool.x = {k: torch.as_tensor(v, device=DEVICE) for k, v in arrays.items()}
    pool.n = len(strings)
    pool.tasks = ['y']
    pool.y = torch.as_tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), device=DEVICE)
    pool.axes = torch.arange(pool.x['nodes'].size(1), device=DEVICE)
    return pool, arrays


def rf_features(strings):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for s in strings:
        m = Chem.MolFromSmiles(s)
        fp = gen.GetCountFingerprintAsNumPy(m).astype(np.float32)
        mac = np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)
        d = np.array([f(m) for _, f in Descriptors.descList], dtype=np.float64)
        rows.append(np.concatenate([fp, mac, d]))
    X = np.array(rows)
    X[:, 2048 + 167:] = np.clip(X[:, 2048 + 167:], -1e6, 1e6)
    return X


def main():
    P.verify_environment()
    torch.set_float32_matmul_precision('high')
    mode = sys.argv[1] if len(sys.argv) > 1 else 'paper'
    if mode == 'paper':
        tr, va, te = (pd.read_csv(SPL / f'clintox_paper_{s}.csv') for s in ('train', 'val', 'test'))
    else:   # the separate Tox_pred project's split: its 146 held-out molecules, everything else is training data
        tab, held = toxpred_dataset()
        keep = np.setdiff1d(np.arange(len(tab)), held)
        tr, te, va = tab.iloc[keep].reset_index(drop=True), tab.iloc[held].reset_index(drop=True), tab.iloc[:0]
    ytr, yte = tr.y.values.astype(float), te.y.values.astype(float)
    sm_tr, sm_te = tr.smiles.str.strip().tolist(), te.smiles.str.strip().tolist()
    std_tr, std_te = [standardise(s) for s in sm_tr], [standardise(s) for s in sm_te]
    assert None not in std_tr and None not in std_te
    std_va = [standardise(s) for s in va.smiles.str.strip()]
    seen = set(std_tr) | {s for s in std_va if s}
    clean = np.array([s not in seen for s in std_te])
    print('test', len(yte), 'positives', int(yte.sum()), 'clean subset', int(clean.sum()), 'positives', int(yte[clean].sum()), flush=True)

    scores = {}   # (regime) -> {model: array}
    regimes = {'raw->raw': (sm_tr, sm_te, ytr), 'raw->std': (sm_tr, std_te, ytr), 'std->std': (std_tr, std_te, ytr)}
    nets = [('P1d_joint', 'P1d', 'joint'), ('P1d_joint_half', 'P1d', 'joint_half'), ('P1d_joint_comp', 'P1d', 'joint_comp'),
            ('P1b_joint', 'P1b', 'joint')]
    trained = {}   # (train format) -> per-model test scores for both test formats
    for fmt, train_strings in (('raw', sm_tr), ('std', std_tr)):
        tests = [('raw', sm_te), ('std', std_te)] if fmt == 'raw' else [('std', std_te)]
        for tname, tstr in tests:
            pool, arrays = make_pool(train_strings + tstr, np.concatenate([ytr, yte]))
            n = len(train_strings)
            tr_rows, te_rows = to_rows(np.arange(n)), to_rows(n + np.arange(len(tstr)))
            res = {}
            for name, model, init in nets:
                src = s8pre.load_source(init, F.PRE)[0]
                case, build = MODELS['herg'][model]
                ps = []
                for seed in F.SEEDS:
                    p, _ = fit_net(pool, tr_rows, te_rows, src=src, case=case, build=build, seed=seed, kind='plain',
                                   epochs=P.EPOCHS['herg'], tmax=32)
                    ps.append(p.reshape(-1))
                res[name] = np.mean(ps, axis=0)
                print(fmt, '->', tname, name, 'trained', flush=True)
            nodes, edges, nn = arrays['nodes'], arrays['edges'], arrays['n']
            graphs = lambda ix: ((nodes[i], edges[i], nn[i]) for i in ix)
            res['GP2'] = GraphMemory.fit(graphs(range(n)), ytr).predict(graphs(range(n, n + len(tstr))))
            Xtr, Xte = rf_features(train_strings), rf_features(tstr)
            med = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
            fill = lambda X: np.where(np.isfinite(X), X, med)
            res['RF'] = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0, class_weight='balanced_subsample'
                                               ).fit(fill(Xtr), ytr.astype(int)).predict_proba(fill(Xte))[:, 1]
            rk = lambda a: rankdata(a) / len(a)
            res['RF + P1d_joint'] = (rk(res['RF']) + rk(res['P1d_joint'])) / 2
            res['GP2 + P1d_joint'] = (rk(res['GP2']) + rk(res['P1d_joint'])) / 2
            res['RF + GP2'] = (rk(res['RF']) + rk(res['GP2'])) / 2
            scores[f'{fmt}->{tname}'] = res
    np.savez_compressed(F.OUT / f'clintox_{mode}_scores.npz', **{f'{r}|{m}': v for r, d in scores.items() for m, v in d.items()})

    idx = np.random.default_rng(20261230).integers(0, len(yte), (2000, len(yte)))
    ok = np.array([0 < yte[i].sum() < len(i) for i in idx])
    ci = lambda a: f'[{np.nanpercentile(a, 2.5):.3f}, {np.nanpercentile(a, 97.5):.3f}]'
    lines = [f'# ClinTox, {mode} split ({len(yte)} test molecules, {int(yte.sum())} positives): v8/v10 families retrained, one shot', '',
             f'AUROC [95% bootstrap CI over test molecules, {int(ok.sum())} valid draws of 2000] and AP. Descriptive only. '
             'With 10 positives the intervals are very wide.', '']
    for regime, d in scores.items():
        lines += [f'## {regime}', '', '| model | AUROC [CI] | AP |', '|---|---|---|']
        for m, p in d.items():
            b = np.array([roc_auc_score(yte[i], p[i]) for i in idx[ok]])
            lines.append(f'| {m} | {roc_auc_score(yte, p):.3f} {ci(b)} | {average_precision_score(yte, p):.3f} |')
        lines.append('')
    d = scores['std->std']
    lines += [f'## std->std, clean subset ({int(clean.sum())} molecules, {int(yte[clean].sum())} positives; point estimates only)', '',
              '| model | AUROC | AP |', '|---|---|---|']
    for m, p in d.items():
        lines.append(f'| {m} | {roc_auc_score(yte[clean], p[clean]):.3f} | {average_precision_score(yte[clean], p[clean]):.3f} |')
    (F.OUT / ('FINAL_TEST_CLINTOX.md' if mode == 'paper' else 'FINAL_TEST_CLINTOX_TOXPRED.md')).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
