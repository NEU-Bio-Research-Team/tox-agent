"""Production checkpoints (ChemBERTa-v1, ChemBERTa-quick, PubChem-v1, MolFormer-full, MolFormer-quick dual-head models and the Hu-masking
pretrained GIN Tox21 model) on the five ClinTox versions. None has a ClinTox head, so two fixed protocols, fixed before reading any score:
  zero-shot  score = mean of the model's 12 Tox21 probabilities (production weights untouched, no ClinTox training)
  probe      frozen pooled embedding -> StandardScaler -> LogisticRegression(C=0.1, balanced, max_iter 3000) trained on that version's train rows
  ensembles  rank-mean across members, for both protocols: ens3 = ChemBERTa-v1 + MolFormer-full + GIN (the members of production dualhead_ensemble3),
             ens5T = all five transformers.
Versions: V1 paper raw, V2 paper standardised, V3 Tox_pred raw (canonical), V4 Tox_pred standardised, V5 cts5 5-fold CV (strings already standardised).
For V1-V4 the 95% CI is a 2000-draw bootstrap over test molecules; V5 is the mean over the 5 folds (bootstrap within folds). Reference rows: the
retrained RF and SMILESGNN models from clintox_*_scores.npz / clintox_cv_scores.csv. Nothing is selected with these results."""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import s8paths  # noqa: F401
import final_test as F
import final_test_clintox as C

OUT = F.OUT
BACKBONES = ['chemberta-v1', 'chemberta-quick', 'pubchem-v1', 'molformer-full', 'molformer-quick']
rk = lambda a: rankdata(a) / len(a)


def gin_features(strings):
    spec = importlib.util.spec_from_file_location('pg', '/home/mluser/BRT-FDA/MinhQuang/tox-agent/backend/predictor/research/legacy_backend/pretrained_gnn.py')
    pg = importlib.util.module_from_spec(spec); sys.modules['pg'] = pg; spec.loader.exec_module(pg)
    d = '/home/mluser/BRT-FDA/MinhQuang/tox-agent/.data/models/tox21_pretrained_gin_model/'
    ck = torch.load(d + 'best_model.pt', map_location='cpu', weights_only=False)
    state = ck.get('model_state_dict', ck.get('state_dict', ck)) if isinstance(ck, dict) else ck
    backbone = pg.HuGNNBackbone(emb_dim=300, num_layers=5, drop_ratio=0.5, jk='last')
    model = pg.GNNPretrainedPredictor(backbone, num_tasks=12, head_dropout=0.1)
    print('GIN load', model.load_state_dict(state, strict=True), flush=True)
    model.eval()
    emb, tox, ok = np.zeros((len(strings), 300)), np.zeros((len(strings), 12)), np.zeros(len(strings), bool)
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_mean_pool
    for i in range(0, len(strings), 128):
        graphs, idx = [], []
        for j in range(i, min(i + 128, len(strings))):
            g = pg.mol_to_graph_hu2020(strings[j])
            if g is not None:
                graphs.append(g); idx.append(j)
        if not graphs:
            continue
        b = Batch.from_data_list(graphs)
        with torch.inference_mode():
            h = model.backbone(b.x, b.edge_index, b.edge_attr)
            e = global_mean_pool(h, b.batch)
            t = torch.sigmoid(model.head(e))
        emb[idx], tox[idx], ok[idx] = e.numpy(), t.numpy(), True
    print('GIN featurised', int(ok.sum()), 'of', len(strings), flush=True)
    return emb, tox, ok


def main():
    strings = json.load(open(OUT / 'clintox_prod_strings.json'))
    pos = {s: i for i, s in enumerate(strings)}
    feats = {}
    for b in BACKBONES:
        z = np.load(OUT / f'prod_emb_{b}.npz', allow_pickle=True)
        assert list(z['strings']) == strings
        feats[b] = (z['emb'], z['tox21'].mean(1))
    emb, tox, ok = gin_features(strings)
    feats['gin-masking'] = (emb, tox.mean(1))
    members = {'ens3': ['chemberta-v1', 'molformer-full', 'gin-masking'], 'ens5T': BACKBONES}

    def scores(tr_idx, ytr, te_idx):
        out = {}
        for b, (E, z) in feats.items():
            out[f'{b} | zero-shot'] = z[te_idx]
            sc = StandardScaler().fit(E[tr_idx])
            clf = LogisticRegression(C=0.1, class_weight='balanced', max_iter=3000).fit(sc.transform(E[tr_idx]), ytr.astype(int))
            out[f'{b} | probe'] = clf.decision_function(sc.transform(E[te_idx]))
        for name, mem in members.items():
            for mode in ('zero-shot', 'probe'):
                out[f'{name} | {mode}'] = np.mean([rk(out[f'{m} | {mode}']) for m in mem], axis=0)
        return out

    sp = F.SPLITS
    versions = {}
    ptr, pte = pd.read_csv(sp / 'clintox_paper_train.csv'), pd.read_csv(sp / 'clintox_paper_test.csv')
    for name, f in (('V1 paper raw', lambda s: s.strip()), ('V2 paper standardised', C.standardise)):
        versions[name] = ([pos[f(s)] for s in ptr.smiles], ptr.y.values.astype(float), [pos[f(s)] for s in pte.smiles], pte.y.values.astype(float))
    tab, held = C.toxpred_dataset()
    keep = np.setdiff1d(np.arange(len(tab)), held)
    for name, f in (('V3 Tox_pred raw', lambda s: s), ('V4 Tox_pred standardised', C.standardise)):
        versions[name] = ([pos[f(tab.smiles[i])] for i in keep], tab.y.values[keep], [pos[f(tab.smiles[i])] for i in held], tab.y.values[held])
    rng = np.random.default_rng(20261230)
    rows = []
    refs = {'V1 paper raw': ('paper', 'raw->raw'), 'V2 paper standardised': ('paper', 'std->std'),
            'V3 Tox_pred raw': ('toxpred', 'raw->raw'), 'V4 Tox_pred standardised': ('toxpred', 'std->std')}
    for vname, (tri, ytr, tei, yte) in versions.items():
        sc = scores(np.array(tri), ytr, np.array(tei))
        mode, regime = refs[vname]
        ref = np.load(OUT / f'clintox_{mode}_scores.npz')
        for k in ref.files:
            r, m = k.split('|', 1)
            if r == regime and m in ('RF', 'GP2', 'RF + GP2', 'P1d_joint', 'P1d_joint_half', 'P1d_joint_comp', 'P1b_joint'):
                sc[f'REF {m}'] = ref[k]
        idx = rng.integers(0, len(yte), (2000, len(yte)))
        ok_ = np.array([0 < yte[i].sum() < len(i) for i in idx])
        for m, p in sc.items():
            b = np.array([roc_auc_score(yte[i], p[i]) for i in idx[ok_]])
            rows.append(dict(version=vname, model=m, auroc=roc_auc_score(yte, p), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                             auprc=average_precision_score(yte, p)))
    # V5: cts5 CV
    fold_scores, fold_y = [], []
    for f in range(5):
        tr = pd.concat([pd.read_csv(sp / f'clintox_cts5_f{f}_train.csv'), pd.read_csv(sp / f'clintox_cts5_f{f}_val.csv')], ignore_index=True)
        te = pd.read_csv(sp / f'clintox_cts5_f{f}_test.csv')
        sc = scores(np.array([pos[s.strip()] for s in tr.smiles]), tr.y.values.astype(float), np.array([pos[s.strip()] for s in te.smiles]))
        z = np.load(OUT / f'clintox_cv_f{f}.npz')
        assert np.allclose(z['y'], te.y.values)
        for k in z.files:
            r, m = k.split('|', 1) if '|' in k else (None, None)
            if r == 'std' and m in ('RF', 'GP2', 'RF + GP2', 'P1d_joint', 'P1d_joint_half', 'P1d_joint_comp', 'P1b_joint'):
                sc[f'REF {m}'] = z[k]
        fold_scores.append(sc); fold_y.append(te.y.values.astype(float))
    idxs = [rng.integers(0, len(y), (2000, len(y))) for y in fold_y]
    okc = np.ones(2000, bool)
    for y, ii in zip(fold_y, idxs):
        okc &= np.array([0 < y[i].sum() < len(i) for i in ii])
    for m in fold_scores[0]:
        a = np.mean([roc_auc_score(y, s[m]) for y, s in zip(fold_y, fold_scores)])
        ap = np.mean([average_precision_score(y, s[m]) for y, s in zip(fold_y, fold_scores)])
        b = np.mean([[roc_auc_score(y[i], s[m][i]) for i in ii[okc]] for y, s, ii in zip(fold_y, fold_scores, idxs)], axis=0)
        rows.append(dict(version='V5 cts5 CV (std)', model=m, auroc=a, lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), auprc=ap))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'clintox_production_scores.csv', index=False)
    lines = ['# Production checkpoints on the five ClinTox versions', '',
             'zero-shot = mean of the 12 Tox21 probabilities of the production model; probe = logistic regression on its frozen embedding trained on the version\'s train rows (C=0.1, not tuned); '
             'ens3 = ChemBERTa-v1 + MolFormer-full + Hu-GIN (rank mean), ens5T = five transformers (rank mean). REF rows are retrained RF / SMILESGNN families from the earlier runs. '
             'AUROC [95% CI]; V5 is the mean over 5 folds (59 positives); V1-V4 have 10-12 positives.', '']
    for v, g in df.groupby('version', sort=True):
        g = g.sort_values('auroc', ascending=False).reset_index(drop=True)
        lines += [f'## {v}', '', '| # | model | AUROC [CI] | AUPRC |', '|---|---|---|---|']
        for i, r in g.iterrows():
            lines.append(f'| {i + 1} | {r.model} | {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}] | {r.auprc:.3f} |')
        lines.append('')
    (OUT / 'FINAL_CLINTOX_PRODUCTION.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
