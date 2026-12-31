"""Build the model rankings for hERG, Tox21 and ClinTox from every saved frozen-test prediction. Descriptive; no model is selected.
Paired bootstrap (hERG 2000 draws over 2,690 molecules, Tox21 1000 over 783); a model is 'tied with #1' when the paired CI of
(model - best) includes 0. Output: runs/final/RANKINGS.md and runs/final/ranking_{herg,tox21,clintox_paper,clintox_toxpred}.csv"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import s8paths as P
from s8paths import HERE
import final_test as F
from final_test_clintox import toxpred_dataset

OUT = F.OUT
import os
AP = os.environ.get('METRIC') == 'ap'
SUF = '_ap' if AP else ''
score = average_precision_score if AP else roc_auc_score
MNAME = 'AUPRC' if AP else 'AUROC'
Fe = np.load(F.CE / 'out/feats.npz', allow_pickle=True)
INV = np.load(F.INV / 'preds.npz')
MF = np.load(F.CE / 'out/preds_molformer.npz')
rk = lambda a: (rankdata(a) / len(a)) if a.ndim == 1 else np.column_stack([rankdata(c) / len(c) for c in a.T])
mean = lambda *a: np.mean(a, axis=0)


def rf_scores():
    cache = OUT / 'rf_test_scores.npz'
    if cache.exists():
        z = np.load(cache)
        return z['herg'], z['tox']
    def X(ep, sp, med):
        d = np.clip(Fe[f'{ep}_{sp}_desc'], -1e6, 1e6)
        return np.hstack([Fe[f'{ep}_{sp}_cnt'], Fe[f'{ep}_{sp}_maccs'], np.where(np.isnan(d), med, d)]).astype(np.float32)
    med = np.nanmedian(np.clip(Fe['herg_train_desc'], -1e6, 1e6), axis=0)
    ytr = pd.read_csv(F.SPLITS / 'herg_train.csv')['y'].values
    h = RandomForestClassifier(n_estimators=500, n_jobs=10, random_state=0).fit(X('herg', 'train', med), ytr).predict_proba(X('herg', 'test', med))[:, 1]
    med = np.nanmedian(np.clip(Fe['tox21_train_desc'], -1e6, 1e6), axis=0)
    Xt, Xs = X('tox21', 'train', med), X('tox21', 'test', med)
    dtr = pd.read_csv(F.SPLITS / 'tox21_train.csv')
    t = np.zeros((Xs.shape[0], 12))
    for j, c in enumerate(F.TASKS):
        m = dtr[c].notna().values
        t[:, j] = RandomForestClassifier(n_estimators=300, n_jobs=10, random_state=0, class_weight='balanced_subsample'
                                         ).fit(Xt[m], dtr[c].values[m]).predict_proba(Xs)[:, 1]
    np.savez_compressed(cache, herg=h, tox=t)
    return h, t


def net(ds, arm):
    a = np.mean([np.load(OUT / f'pred_{ds}_{arm}_s{s}.npz')['p'] for s in F.SEEDS], axis=0)
    return a.reshape(-1) if ds == 'herg' else a


def table(models, y, metric, nboot, seed=20261230):
    names = list(models)
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, (nboot, n))
    boot = {k: np.array([metric(y[i], p[i]) for i in idx]) for k, p in models.items()}
    rows = [dict(model=k, kind=models[k][1] if False else '', auroc=metric(y, models[k] if not isinstance(models[k], tuple) else models[k][0])) for k in names]
    return rows, boot


def build(models, kinds, y, metric, nboot, extra):
    pred = {k: v for k, v in models.items()}
    auc = {k: metric(y, p) for k, p in pred.items()}
    idx = np.random.default_rng(20261230).integers(0, len(y), (nboot, len(y)))
    boot = {k: np.array([metric(y[i], p[i]) for i in idx]) for k, p in pred.items()}
    order = sorted(pred, key=lambda k: -auc[k])
    top = order[0]
    rows = []
    for r, k in enumerate(order, 1):
        d = boot[k] - boot[top]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(rank=r, model=k, kind=kinds[k], auroc=round(auc[k], 4),
                         ci=f'[{np.nanpercentile(boot[k], 2.5):.3f}, {np.nanpercentile(boot[k], 97.5):.3f}]',
                         vs_best=('-' if k == top else f'{auc[k] - auc[top]:+.3f} [{lo:+.3f}, {hi:+.3f}]'),
                         tied_with_best='yes' if (k == top or lo <= 0 <= hi) else 'no'))
    for k, (a, note) in extra.items():
        rows.append(dict(rank='ref', model=k, kind=note, auroc=a, ci='', vs_best='', tied_with_best='n/a (no predictions here)'))
    return pd.DataFrame(rows)


def md(df, title, note=''):
    s = [f'## {title}', '', note, '', '| # | model | kind | {MNAME} [95% CI] | vs #1 [95% CI] | tied with #1 |', '|---|---|---|---|---|---|']
    for _, r in df.iterrows():
        a = f"{r.auroc:.3f} {r.ci}".strip() if r.ci else f'{r.auroc:.3f}'
        s.append(f'| {r["rank"]} | {r.model} | {r.kind} | {a} | {r.vs_best} | {r.tied_with_best} |')
    return '\n'.join(s) + '\n'


def main():
    P.verify_environment()
    rf_h, rf_t = rf_scores()
    yh = pd.read_csv(F.SPLITS / 'herg_test.csv')['y'].values.astype(float)
    yt = pd.read_csv(F.SPLITS / 'tox21_test.csv')[F.TASKS].values.astype(float)
    auc = lambda y, p: score(y, p) if len(set(y)) == 2 else np.nan

    def macro(y, p):
        v = [score(y[m, j], p[m, j]) for j in range(12) for m in [~np.isnan(y[:, j])] if m.sum() and len(set(y[m, j])) == 2]
        return float(np.mean(v))
    # ---------------- hERG
    g = np.load(OUT / 'gp2_test_scores.npz')
    H, K = {}, {}
    def add(d, k, p, kind):
        d[0][k], d[1][k] = p, kind
    d = (H, K)
    add(d, 'RF (ECFP4 counts + MACCS + descriptors)', rf_h, 'non-neural')
    for nm, key in (('ChemBERTa-v1', 'herg-tox21-chemberta-v1'), ('ChemBERTa-quick', 'herg-tox21-chemberta-quick-v1'), ('PubChem-v1', 'herg-tox21-pubchem-v1')):
        add(d, nm, INV[f'{key}|herg|test'], 'pretrained transformer')
    add(d, 'MolFormer-full', MF['molformer-full|det|herg|test'], 'pretrained transformer')
    add(d, 'MolFormer-quick', MF['molformer-quick|det|herg|test'], 'pretrained transformer')
    cb, mfm, pc = H['ChemBERTa-v1'], H['MolFormer-full'], H['PubChem-v1']
    add(d, 'ChemBERTa-v1 + MolFormer-full (prob mean)', mean(cb, mfm), 'transformer ensemble')
    add(d, 'ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean)', mean(cb, mfm, pc), 'transformer ensemble')
    rf = rf_h
    add(d, 'RF + ChemBERTa-v1 (rank mean)', mean(rk(rf), rk(cb)), 'hybrid')
    add(d, 'RF + MolFormer-full (rank mean)', mean(rk(rf), rk(mfm)), 'hybrid')
    add(d, 'RF + ChemBERTa-v1 + MolFormer-full (rank mean)', mean(rk(rf), rk(cb), rk(mfm)), 'hybrid')
    c8, kd8, half = net('herg', 'dist_C_hard'), net('herg', 'dist_C_ens'), net('herg', 'ft_joint_half_P1d')
    add(d, 'SMILESGNN C8 (v7 joint, hard labels)', c8, 'SMILESGNN network')
    add(d, 'SMILESGNN KD8 (distilled)', kd8, 'SMILESGNN network')
    add(d, 'SMILESGNN joint_half', half, 'SMILESGNN network')
    add(d, 'GP2 graph memory alone', g['GP2_(memory_alone)'], 'non-neural (graph kernel)')
    add(d, 'C8 + GP2', g['C8_+_GP2'], 'SMILESGNN + graph memory')
    add(d, 'KD8 + GP2', g['KD8_+_GP2'], 'SMILESGNN + graph memory')
    add(d, 'RF + C8 (prob mean)', (rf + c8) / 2, 'hybrid')
    add(d, 'RF + KD8 (prob mean)', (rf + kd8) / 2, 'hybrid')
    add(d, 'RF + joint_half (prob mean)', (rf + half) / 2, 'hybrid')
    ref_h = {'SMILESGNN v3 best (Z1_sg_d01)': (0.813, 'SMILESGNN network, earlier study'), 'SMILESGNN original paper model': (0.762, 'SMILESGNN network, earlier study'),
             'Fingerprint MLP F_b (not SMILESGNN)': (0.879, 'fingerprint network'), 'Stack S_b1 = RF logit + MLP residual (not SMILESGNN)': (0.890, 'hybrid, v3 study')}
    dfh = build(H, K, yh, auc, 2000, {} if AP else ref_h)
    # ---------------- Tox21
    T, KT = {}, {}
    d = (T, KT)
    add(d, 'RF (ECFP4 counts + MACCS + descriptors)', rf_t, 'non-neural')
    for nm, key in (('ChemBERTa-v1', 'herg-tox21-chemberta-v1'), ('ChemBERTa-quick', 'herg-tox21-chemberta-quick-v1'), ('PubChem-v1', 'herg-tox21-pubchem-v1')):
        add(d, nm, INV[f'{key}|tox21|test'], 'pretrained transformer')
    add(d, 'MolFormer-full', MF['molformer-full|det|tox21|test'], 'pretrained transformer')
    add(d, 'MolFormer-quick', MF['molformer-quick|det|tox21|test'], 'pretrained transformer')
    cb, mfm, pc = T['ChemBERTa-v1'], T['MolFormer-full'], T['PubChem-v1']
    add(d, 'ChemBERTa-v1 + MolFormer-full (prob mean)', mean(cb, mfm), 'transformer ensemble')
    add(d, 'ChemBERTa-v1 + MolFormer-full + PubChem-v1 (prob mean)', mean(cb, mfm, pc), 'transformer ensemble')
    add(d, 'RF + ChemBERTa-v1 (rank mean)', mean(rk(rf_t), rk(cb)), 'hybrid')
    add(d, 'RF + MolFormer-full (rank mean)', mean(rk(rf_t), rk(mfm)), 'hybrid')
    add(d, 'RF + ChemBERTa-v1 + MolFormer-full (rank mean)', mean(rk(rf_t), rk(cb), rk(mfm)), 'hybrid')
    trj, trh, trc = net('tox21', 'ft_joint_TRcnn'), net('tox21', 'ft_joint_half_TRcnn'), net('tox21', 'ft_joint_comp_TRcnn')
    add(d, 'SMILESGNN TRcnn (v7 joint)', trj, 'SMILESGNN network')
    add(d, 'SMILESGNN TRcnn joint_half', trh, 'SMILESGNN network')
    add(d, 'SMILESGNN TRcnn joint_comp', trc, 'SMILESGNN network')
    g2 = np.load(OUT / 'gp2_tox21_test_scores.npz')
    gi = np.load(OUT / 'gp2_icm_test_scores.npz')
    add(d, 'GP2 independent tasks (unweighted)', g2['GP2_(independent_tasks)'], 'non-neural (graph kernel)')
    add(d, 'GP2 independent tasks (class-weighted)', gi['GP2-ST_(weighted,_independent)'], 'non-neural (graph kernel)')
    add(d, 'GP2 multi-task ICM (class-weighted)', gi['GP2-ICM_(multi-task)'], 'non-neural (graph kernel)')
    add(d, 'TRcnn + GP2 (rank mean)', g2['ft_joint_TRcnn_+_GP2'], 'SMILESGNN + graph memory')
    add(d, 'TRcnn joint_comp + GP2 independent (rank mean)', gi['comp_+_GP2-ST'], 'SMILESGNN + graph memory')
    add(d, 'TRcnn joint_comp + GP2 multi-task ICM (rank mean)', gi['comp_+_GP2-ICM'], 'SMILESGNN + graph memory')
    add(d, 'RF + TRcnn (prob mean)', (rf_t + trj) / 2, 'hybrid')
    add(d, 'RF + TRcnn joint_comp (prob mean)', (rf_t + trc) / 2, 'hybrid')
    ref_t = {'SMILESGNN v3 best (Z1_sg_d01)': (0.744, 'SMILESGNN network, earlier study'), 'SMILESGNN original paper model': (0.711, 'SMILESGNN network, earlier study'),
             'Fingerprint MLP F_b (not SMILESGNN)': (0.748, 'fingerprint network'), 'Stack S_b1 (not SMILESGNN)': (0.781, 'hybrid, v3 study')}
    dft = build(T, KT, yt, macro, 1000, {} if AP else ref_t)
    dfh.to_csv(OUT / f'ranking_herg{SUF}.csv', index=False)
    dft.to_csv(OUT / f'ranking_tox21{SUF}.csv', index=False)

    # ---------------- ClinTox
    def clintox(mode):
        sc = np.load(OUT / f'clintox_{mode}_scores.npz')
        if mode == 'paper':
            y = pd.read_csv(F.SPLITS / 'clintox_paper_test.csv').y.values.astype(float)
        else:
            tab, held = toxpred_dataset()
            y = tab.y.values[held].astype(float)
        idx = np.random.default_rng(20261230).integers(0, len(y), (2000, len(y)))
        ok = np.array([0 < y[i].sum() < len(i) for i in idx])
        rows = {}
        for key in sc.files:
            regime, m = key.split('|', 1)
            p = sc[key]
            b = np.array([score(y[i], p[i]) for i in idx[ok]])
            rows.setdefault(m, {})[regime] = (score(y, p), np.percentile(b, 2.5), np.percentile(b, 97.5))
        return y, rows, sc, idx[ok]
    out_md = ['# Model rankings (frozen test sets, descriptive, 2026-12-30)', '',
              f'{MNAME}. hERG: 2,690 test molecules. Tox21: macro over 12 tasks, 783 molecules. Rankings are by point estimate; "tied with #1" means the paired bootstrap '
              'CI of the difference to the top model includes 0. p2/p3 CV results are in RESULTS.md and are not mixed in here. '
              'Hybrids (network + RF or graph kernel) are listed separately from single networks in the "kind" column; they are not the same kind of model.', '']
    out_md += [md(dfh, 'hERG (frozen test)'), md(dft, 'Tox21 (frozen test)')]
    # paper split
    y, rows, sc, ii = clintox('paper')
    cl = []
    for m, r in rows.items():
        cl.append(dict(model=m, raw_raw=r['raw->raw'][0], raw_raw_ci=f"[{r['raw->raw'][1]:.2f}, {r['raw->raw'][2]:.2f}]",
                       std_std=r['std->std'][0], std_std_ci=f"[{r['std->std'][1]:.2f}, {r['std->std'][2]:.2f}]", raw_std=r['raw->std'][0]))
    dp = pd.DataFrame(cl).sort_values('std_std', ascending=False).reset_index(drop=True)
    dp.insert(0, 'rank', range(1, len(dp) + 1))
    dp.to_csv(OUT / f'ranking_clintox_paper{SUF}.csv', index=False)
    lines = ['## ClinTox, paper split (148 test molecules, 10 positives)', '',
             f'Ranked by {MNAME} with standardised strings (std->std), the format-controlled score. raw->raw is what the paper split measures and is confounded with how molecules are written. '
             'All CIs are very wide (10 positives): no two models here are distinguishable. The Tox_pred project checkpoints cannot be scored on this split '
             '(114 of its 148 test molecules are in their training folds).', '',
             '| # | model | std->std ' + MNAME + ' [CI] | raw->raw ' + MNAME + ' [CI] | raw->std ' + MNAME + ' |', '|---|---|---|---|---|']
    for _, r in dp.iterrows():
        lines.append(f'| {r["rank"]} | {r.model} | {r.std_std:.3f} {r.std_std_ci} | {r.raw_raw:.3f} {r.raw_raw_ci} | {r.raw_std:.3f} |')
    if not AP:
        lines.append('| ref | restored ClinTox SMILESGNN checkpoint (checkpoint-eval-2026-12-28) | 0.404 (canonical + standardised) | 0.999 | 0.693 canonical only |')
    out_md.append('\n'.join(lines) + '\n')
    # toxpred split
    y2, rows2, sc2, ii2 = clintox('toxpred')
    g = np.load(OUT / 'toxpred_gin_scores.npz')
    tp = []
    for m, r in rows2.items():
        tp.append(dict(model=m + ' (v8/v10 family, retrained)', raw=r['raw->raw'][0], raw_ci=f"[{r['raw->raw'][1]:.2f}, {r['raw->raw'][2]:.2f}]", std=r['std->std'][0],
                       std_ci=f"[{r['std->std'][1]:.2f}, {r['std->std'][2]:.2f}]", how='retrained here'))
    gins = [k.split('|')[0] for k in g.files if k.endswith('|raw')]
    for d_ in gins:
        pr, ps = g[f'{d_}|raw'], g[f'{d_}|std']
        br = np.array([score(y2[i], pr[i]) for i in ii2]); bs = np.array([score(y2[i], ps[i]) for i in ii2])
        tp.append(dict(model=f'Tox_pred {d_}', raw=score(y2, pr), raw_ci=f'[{np.percentile(br, 2.5):.2f}, {np.percentile(br, 97.5):.2f}]',
                       std=score(y2, ps), std_ci=f'[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]', how='checkpoint re-scored here'))
    pr = np.mean([g[f'{d_}|raw'] for d_ in gins], 0); ps = np.mean([g[f'{d_}|std'] for d_ in gins], 0)
    tp.append(dict(model='Tox_pred GIN, mean of 6 checkpoints', raw=score(y2, pr), raw_ci='', std=score(y2, ps), std_ci='', how='checkpoint re-scored here'))
    import glob
    for f in sorted(glob.glob('/home/mluser/Tox_pred/results/*clintox*/test_metrics.json')):
        name = f.split('/')[-2]
        if name.startswith('gnn_gin_clintox'):
            continue
        a = json.load(open(f)).get('auprc_mean' if AP else 'auroc_mean')
        if a is not None:
            tp.append(dict(model=f'Tox_pred {name}', raw=a, raw_ci='', std=np.nan, std_ci='', how='recorded metric only (not re-scored)'))
    dq = pd.DataFrame(tp).sort_values('raw', ascending=False).reset_index(drop=True)
    dq.insert(0, 'rank', range(1, len(dq) + 1))
    dq.to_csv(OUT / f'ranking_clintox_toxpred{SUF}.csv', index=False)
    lines = ['## ClinTox, Tox_pred split (146 test molecules, 12 positives)', '',
             'The only split on which the Tox_pred checkpoints and the v8/v10 families can be compared (v8/v10 models were retrained on the same non-test rows). '
             f'Ranked by raw-string {MNAME}, the only column every row has; std->std (standardised strings) is shown where the model could be re-scored. '
             'Rows marked "recorded" come from the project\'s own test_metrics.json (best-fold model) and were not re-scored: they need HuggingFace base weights or '
             'model classes that are not loadable here; 114 of the paper-split test molecules are in their training folds, so nothing was scored on the paper split.', '',
             '| # | model | raw ' + MNAME + ' [CI] | std->std ' + MNAME + ' [CI] | how |', '|---|---|---|---|---|']
    for _, r in dq.iterrows():
        s = '-' if pd.isna(r['std']) else f'{r["std"]:.3f} {r.std_ci}'.strip()
        lines.append(f'| {r["rank"]} | {r.model} | {r.raw:.3f} {r.raw_ci} | {s} | {r.how} |'.replace('  ', ' '))
    out_md.append('\n'.join(lines) + '\n')
    (OUT / f'RANKINGS{SUF}.md').write_text('\n'.join(out_md))
    print('\n'.join(out_md))


if __name__ == '__main__':
    main()
