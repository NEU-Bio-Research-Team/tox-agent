"""Assemble runs/final/LEADERBOARD.md from the ranking CSVs (AUROC and AUPRC) and the ClinTox CV scores."""
import pandas as pd
import numpy as np
import final_test as F
O = F.OUT
rd = lambda n: pd.read_csv(O / n)


def merge(a, b):
    a, b = a[a['rank'] != 'ref'].copy(), b[b['rank'] != 'ref'].copy()
    b = b[['model', 'auroc', 'rank', 'tied_with_best']].rename(columns={'auroc': 'auprc', 'rank': 'rank_ap', 'tied_with_best': 'tied_ap'})
    m = a.merge(b, on='model')
    m['rank'] = m['rank'].astype(int)
    return m.sort_values('rank')


def table(m, top=None):
    s = ['| # | model | kind | AUROC [95% CI] | tied with #1 | AUPRC | AUPRC # |', '|---|---|---|---|---|---|---|']
    for _, r in (m if top is None else m.head(top)).iterrows():
        s.append(f'| {r["rank"]} | {r.model} | {r.kind} | {r.auroc:.3f} {r.ci} | {r.tied_with_best} | {r.auprc:.3f} | {r.rank_ap} |')
    return '\n'.join(s)


out = ['# SMILESGNN leaderboard (frozen test sets; descriptive; 2026-12-30)', '',
       'Ranked by AUROC; AUPRC and its rank are alongside. "tied with #1" = paired bootstrap CI of the difference to the top model includes 0, so rows marked yes '
       'cannot be told apart from #1 on these data. Test sets have been used many times and the GP2 / v8 configurations were chosen after seeing CV: '
       'treat all of it as description, not confirmation. "SMILESGNN network" rows are single networks; "hybrid" and "+ graph memory" rows mix a network with RF or a graph kernel.', '']
for ds, a, b, ref in (('hERG (2,690 test molecules)', 'ranking_herg.csv', 'ranking_herg_ap.csv', [('SMILESGNN v3 best (Z1_sg_d01)', .813), ('SMILESGNN original paper model', .762)]),
                      ('Tox21 (783 test molecules, macro over 12 tasks)', 'ranking_tox21.csv', 'ranking_tox21_ap.csv', [('SMILESGNN v3 best (Z1_sg_d01)', .744), ('SMILESGNN original paper model', .711)])):
    m = merge(rd(a), rd(b))
    out += [f'## {ds}', '', table(m), '',
            'Earlier SMILESGNN versions (AUROC only, no predictions kept): ' + '; '.join(f'{n} {v:.3f}' for n, v in ref) + '.', '']
    best = m[m.kind == 'SMILESGNN network'].iloc[0]
    out += [f'Best single SMILESGNN network: **{best.model}**, rank {best["rank"]} of {len(m)}.', '']
# ClinTox
out += ['## ClinTox (five versions; AUROC unless stated)', '',
        'ClinTox labels are confounded with how molecules are written in the paper split (0 of 148 test strings are in standardised form), so the same models are scored on '
        'five different footings. Only the last (cts5 CV, strings already standardised, 59 positives) is both format-clean and large enough to separate models at all.', '']
paper = rd('ranking_clintox_paper.csv')
tp = rd('ranking_clintox_toxpred.csv')
cv = pd.read_csv(O / 'clintox_cv_scores.csv')
cv['regime'] = cv.key.str.split('|').str[0]; cv['model'] = cv.key.str.split('|', n=1).str[1]


def md(df, cols, heads, top=10):
    s = ['| # | ' + ' | '.join(heads) + ' |', '|---|' + '---|' * len(heads)]
    for i, (_, r) in enumerate(df.head(top).iterrows(), 1):
        s.append(f'| {i} | ' + ' | '.join(str(r[c]) if not isinstance(r[c], float) else f'{r[c]:.3f}' for c in cols) + ' |')
    return '\n'.join(s)


pr = paper.sort_values('raw_raw', ascending=False)
out += ['### V1. Paper split, raw strings (148 test, 10 positives; what the original paper measures)', '',
        '| # | model | AUROC |', '|---|---|---|', '| 1 | restored ClinTox SMILESGNN checkpoint (original authors) | 0.999 |']
for i, (_, r) in enumerate(pr.iterrows(), 2):
    out.append(f'| {i} | {r.model} | {r.raw_raw:.3f} {r.raw_raw_ci} |')
out += ['', 'Not comparable to anything below: this footing rewards memorising string format.', '']
ps = paper.sort_values('std_std', ascending=False)
out += ['### V2. Paper split, standardised strings (std->std; 10 positives, CIs about ±0.2, nothing separable)', '',
        md(ps, ['model', 'std_std', 'std_std_ci'], ['model', 'AUROC', 'CI']), '', 'The restored SMILESGNN checkpoint scores 0.404 on canonical standardised strings.', '']
tr = tp.sort_values('raw', ascending=False)
out += ['### V3. Tox_pred split, raw (canonical) strings (146 test, 12 positives; the only footing shared with the Tox_pred checkpoints)', '',
        md(tr, ['model', 'raw', 'raw_ci', 'how'], ['model', 'AUROC', 'CI', 'source'], top=14), '',
        'Full table (38 rows): RANKINGS.md. Rows marked "recorded" are Tox_pred\'s own test_metrics.json (best-fold model), not re-scored here.', '']
ts = tp[tp['std'].notna()].sort_values('std', ascending=False)
out += ['### V4. Tox_pred split, standardised strings (models that could be re-scored; 12 positives)', '',
        md(ts, ['model', 'std', 'std_ci', 'how'], ['model', 'AUROC', 'CI', 'source'], top=12), '']
c = cv[cv.regime.isin(['std', 'aug'])].copy()
rawcv = cv[cv.regime == 'raw']
c = c.sort_values('auroc', ascending=False)
out += ['### V5. cts5 five-fold CV, strings already standardised (1,380 held-out, 59 positives; mean over folds)', '',
        '| # | model | training | AUROC | AUPRC |', '|---|---|---|---|---|']
for i, (_, r) in enumerate(c.iterrows(), 1):
    out.append(f'| {i} | {r.model} | {"standardised + random-SMILES augmentation" if r.regime == "aug" else "standardised"} | {r.auroc:.3f} | {r.auprc:.3f} |')
out += ['', 'CIs and paired differences: FINAL_CLINTOX_CV.md. Tox_pred checkpoints cannot be scored here (their training folds contain these molecules).', '']
(O / 'LEADERBOARD.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
