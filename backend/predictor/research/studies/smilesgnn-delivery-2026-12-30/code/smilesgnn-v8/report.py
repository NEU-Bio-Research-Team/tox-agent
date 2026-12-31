"""Tables and paired scaffold-bootstrap comparisons for v8 runs. Needs only numpy, pandas, scikit-learn, scipy.

    python report.py reproduce            # recompute the p2 numbers quoted from the Perplexity review (acceptance test)
    python report.py schedule  --partition p2
    python report.py distill   --partition p2
    python report.py masking   --partition p2
    python report.py compare   --partition p2 --dataset herg --contrast "RF+dist_C_ens - RF+dist_C_hard"

Prediction specs. An arm name is the file stem used by the drivers (dist_C_ens, sched_P1d_e16_T16, ft_joint_P1d ...),
`RF`, or `orig_A` / `orig_C` (the rescue session's saved predictions on p2, shipped in inputs/). Neural arms are
averaged over the seeds present. Combine arms with +, optionally weighted (0.5*RF+0.25*orig_A+0.25*orig_C; without
weights the parts are averaged equally). Prefix a part with `fix:` to undo the Tox21 pos_weight odds shift; it is applied
to the seed-averaged probability (the form the review used), not to each seed before averaging, and the inversion is nonlinear.
A contrast is a signed sum of specs: "RF+orig_C - RF".

Resampling: whole scaffold groups of the holdout are resampled with replacement (multinomial counts), the same draw
for every arm in a fold and every task of a molecule; the statistic is the mean over tasks, then over folds. Draws in
which some task of some fold has a single class are dropped, as in the review. The interval is a percentile interval
over fixed predictions; it does not include retraining noise or the choice among configurations.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'inputs'
META = None
ALIAS = {('herg', 'orig_A'): 'P1b', ('herg', 'orig_C'): 'P1d', ('herg', 'RF'): 'RF',
         ('tox21', 'orig_A'): 'Task_readout_atoms', ('tox21', 'orig_C'): 'Task_readout_CNN', ('tox21', 'RF'): 'RF'}
NFOLDS = {'herg': 5, 'tox21': 3}


def meta():
    global META
    if META is None:
        META = dict(np.load(INPUTS / 'analysis_meta.npz'))
    return META


# ---------------------------------------------------------------- predictions

def read_prediction(path):
    with np.load(path) as z:
        p = z['p']
        return z['row'], (p[-1] if p.ndim == 3 else p)


def arm_files(pred_dir, ds, arm, fold, part='p2'):
    found = sorted(Path(pred_dir).glob(f'{ds}_{arm}_f{fold}_s*.npz'))
    # The rescue session's saved predictions are on p2 only; never offer them for another partition.
    if not found and part == 'p2' and (ds, arm) in ALIAS:
        found = sorted((INPUTS / 'partition2_predictions').glob(f'{ds}_{ALIAS[(ds, arm)]}_f{fold}_s*.npz'))
    return found


def load_arm(pred_dir, ds, arm, fold, seed=None, part='p2'):
    files = arm_files(pred_dir, ds, arm, fold, part)
    if not files:
        raise FileNotFoundError(f'{ds} {arm} fold {fold} in {pred_dir}')
    if seed is not None:  # one seed; an arm with a single fit (the RF) is used for every seed
        chosen = [f for f in files if f.name.endswith(f'_s{seed}.npz')]
        if not chosen and len(files) > 1:
            raise FileNotFoundError(f'{ds} {arm} fold {fold} seed {seed} in {pred_dir}')
        files = chosen or files
    rows, probs = zip(*(read_prediction(f) for f in files))
    for r in rows[1:]:
        np.testing.assert_array_equal(r, rows[0])
    return rows[0], np.mean(probs, axis=0), len(files)


def parse_spec(spec):
    parts = [s.strip() for s in spec.split('+')]
    parsed = []
    for part in parts:
        m = re.fullmatch(r'(?:([0-9.]+)\*)?(fix:)?([A-Za-z0-9_]+)', part)
        if not m:
            raise ValueError(f'bad spec part {part!r}')
        parsed.append((float(m.group(1)) if m.group(1) else None, bool(m.group(2)), m.group(3)))
    weights = [w for w, _, _ in parsed]
    if all(w is None for w in weights):
        weights = [1 / len(parsed)] * len(parsed)
    elif any(w is None for w in weights) or abs(sum(weights) - 1) > 1e-9:
        raise ValueError(f'weights in {spec!r} must be given for every part and sum to 1')
    return [(w, fix, name) for w, (_, fix, name) in zip(weights, parsed)]


def pos_weight(ds, part, fold):
    y = meta()[f'{ds}_y']
    train = meta()[f'{ds}_{part}'] != fold
    pos, neg = (y[train] == 1).sum(0), (y[train] == 0).sum(0)
    return np.sqrt(neg / pos)


def undo_pos_weight(p, w):
    return p / (p + w * (1 - p))


class Cache:
    def __init__(self, pred_dir, part, seed=None):
        self.pred_dir, self.part, self.seed, self.store = Path(pred_dir), part, seed, {}

    def with_seed(self, seed):
        return Cache(self.pred_dir, self.part, seed)

    def arm(self, ds, name, fold):
        key = (ds, name, fold)
        if key not in self.store:
            rows, p, n = load_arm(self.pred_dir, ds, name, fold, self.seed, self.part)
            want = np.flatnonzero(meta()[f'{ds}_{self.part}'] == fold)
            if not np.array_equal(rows, want):
                raise ValueError(f'{ds} {name} fold {fold}: the saved rows are not the holdout of partition {self.part}')
            self.store[key] = (rows, p, n)
        return self.store[key]

    def seed_list(self, ds, terms):
        """Seeds present, in every fold, for every neural arm in the contrast (the RF has a single fit and is ignored)."""
        sets = []
        for spec, _ in terms:
            for _, _, name in parse_spec(spec):
                if name != 'RF':
                    for f in range(NFOLDS[ds]):
                        files = arm_files(self.pred_dir, ds, name, f, self.part)
                        sets.append({int(re.search(r'_s(\d+)\.npz$', x.name).group(1)) for x in files})
        return sorted(set.intersection(*sets)) if sets else []

    def spec(self, ds, spec, fold):
        total, rows = 0, None
        for w, fix, name in parse_spec(spec):
            r, p, _ = self.arm(ds, name, fold)
            if rows is None:
                rows = r
            np.testing.assert_array_equal(rows, r)
            if fix:
                p = undo_pos_weight(p, pos_weight(ds, self.part, fold))
            total = total + w * p
        return rows, total

    def seeds(self, ds, spec):
        return min(self.arm(ds, name, 0)[2] for _, _, name in parse_spec(spec))


# ---------------------------------------------------------------- metrics

def task_metrics(y, p):
    out = []
    for a, b in zip(y.T, p.T):
        keep = np.isfinite(a)
        a, b = a[keep], b[keep]
        out.append([roc_auc_score(a, b), average_precision_score(a, b), np.mean((a - b) ** 2)])
    return np.array(out)  # tasks x (auroc, ap, brier)


def fold_table(cache, ds, spec):
    rows = []
    for f in range(NFOLDS[ds]):
        r, p = cache.spec(ds, spec, f)
        rows.append(task_metrics(meta()[f'{ds}_y'][r], p))
    return np.array(rows)  # folds x tasks x 3


def weighted_auc(y, p, W):
    """Per-task weighted AUROC for each bootstrap weight vector. y, p: (n, tasks); W: (draws, n). -> (tasks, draws)."""
    out = []
    for a, b in zip(y.T, p.T):
        keep = np.isfinite(a)
        a, b, w_all = a[keep], b[keep], W[:, keep]
        pos, neg = np.flatnonzero(a == 1), np.flatnonzero(a == 0)
        neg = neg[np.argsort(b[neg])]
        low = np.searchsorted(b[neg], b[pos], side='left')
        high = np.searchsorted(b[neg], b[pos], side='right')
        chunks = []
        for i in range(0, len(w_all), 400):
            w = w_all[i:i + 400].T
            c = np.zeros((len(neg) + 1, w.shape[1]))
            np.cumsum(w[neg], axis=0, dtype=float, out=c[1:])
            den = c[-1] * w[pos].sum(0)
            u = 0.5 * (w[pos] * (c[low] + c[high])).sum(0)
            chunks.append(np.divide(u, den, out=np.full_like(u, np.nan), where=den > 0))
        out.append(np.concatenate(chunks))
    return np.array(out)


def scaffold_weights(groups, draws, seed):
    ids = np.unique(groups, return_inverse=True)[1]
    k = ids.max() + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(k, np.full(k, 1 / k), size=draws)[:, ids].astype(np.int32)


def contrast_draws(cache, ds, terms, draws):
    """Bootstrap distribution of sum(coef * mean-over-folds-and-tasks AUROC(spec))."""
    total = 0
    weights = {}
    for f in range(NFOLDS[ds]):
        rows, _ = cache.spec(ds, terms[0][0], f)
        weights[f] = scaffold_weights(meta()[f'{ds}_group'][rows], draws, 2718 + f)
    for spec, coef in terms:
        per_fold = []
        for f in range(NFOLDS[ds]):
            r, p = cache.spec(ds, spec, f)
            per_fold.append(weighted_auc(meta()[f'{ds}_y'][r], p, weights[f]).mean(0))
        total = total + coef * np.mean(per_fold, axis=0)
    return total


def parse_contrast(text):
    """"A - B + C": signed specs separated by spaces; a spec itself contains no spaces."""
    pieces = re.split(r'\s+([+-])\s+', text.strip())
    return [(pieces[0], 1.0)] + [(spec, 1.0 if sign == '+' else -1.0) for sign, spec in zip(pieces[1::2], pieces[2::2])]


def point_estimate(cache, ds, terms):
    table = {s: fold_table(cache, ds, s) for s, _ in terms}
    auroc = sum(c * table[s][:, :, 0] for s, c in terms)  # folds x tasks
    return float(auroc.mean()), auroc.mean(1), auroc.mean(0)


def describe(cache, ds, terms, draws):
    est, by_fold, by_task = point_estimate(cache, ds, terms)
    label = terms[0][0] + ''.join(f" {'+' if c > 0 else '-'} {s}" for s, c in terms[1:])
    row = {'contrast': label,
           'delta_auroc': est, 'fold_wins': f'{int((by_fold > 0).sum())}/{len(by_fold)}',
           'task_wins': f'{int((by_task > 0).sum())}/{len(by_task)}'}
    seeds = cache.seed_list(ds, terms)
    if len(seeds) > 1:
        # Retraining noise: the same contrast computed from each seed's predictions alone.
        per_seed = [point_estimate(cache.with_seed(s), ds, terms)[0] for s in seeds]
        row['seed_deltas'] = '/'.join(f'{v:+.4f}' for v in per_seed)
        row['seeds_pos'] = f'{sum(v > 0 for v in per_seed)}/{len(per_seed)}'
    if draws:
        d = contrast_draws(cache, ds, terms, draws)
        valid = d[np.isfinite(d)]
        lo, hi = np.quantile(valid, [.025, .975])
        row.update(ci_low=lo, ci_high=hi, valid_draws=len(valid))
    return row


def arm_summary(cache, ds, specs):
    rows = []
    for spec in specs:
        t = fold_table(cache, ds, spec)
        rows.append({'spec': spec, 'seeds': cache.seeds(ds, spec), 'auroc': t[:, :, 0].mean(),
                     'ap': t[:, :, 1].mean(), 'brier': t[:, :, 2].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- rendering

def md(frame, floats=4):
    if frame.empty:
        return '(none)\n'
    out = frame.copy()
    for col in out.columns:
        if out[col].dtype.kind == 'f':
            out[col] = out[col].map(lambda v: f'{v:+.{floats}f}' if col in ('delta_auroc', 'ci_low', 'ci_high') else f'{v:.{floats}f}')
    head = '| ' + ' | '.join(out.columns) + ' |\n|' + '|'.join('---' for _ in out.columns) + '|\n'
    return head + ''.join('| ' + ' | '.join(str(v) for v in row) + ' |\n' for row in out.itertuples(index=False))


class Report:
    def __init__(self, a):
        self.a = a
        self.cache = Cache(Path(a.root) / a.partition / 'pred', a.partition)
        self.text = [f'# v8 {a.command} report, partition {a.partition}\n']
        self.draws = a.boot

    def section(self, title):
        self.text.append(f'\n## {title}\n')
        print(f'\n## {title}')

    def table(self, frame, name=None):
        s = md(frame)
        print(s)
        self.text.append(s + '\n')
        if name:
            out = Path(self.a.root) / self.a.partition / 'report'
            out.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out / f'{name}.csv', index=False)

    def save(self):
        out = Path(self.a.root) / self.a.partition / 'report'
        out.mkdir(parents=True, exist_ok=True)
        (out / f'{self.a.command}.md').write_text(''.join(self.text))
        print('written', out / f'{self.a.command}.md')

    def block(self, ds, specs, contrasts, name):
        self.section(f'{ds}: arms')
        self.table(arm_summary(self.cache, ds, specs), f'{ds}_{name}_arms')
        rows = []
        for text in contrasts:
            try:
                rows.append(describe(self.cache, ds, parse_contrast(text), self.draws))
            except FileNotFoundError as error:
                rows.append({'contrast': text, 'delta_auroc': float('nan'), 'note': f'missing {error}'})
        self.section(f'{ds}: paired contrasts (mean AUROC difference, scaffold bootstrap)')
        self.table(pd.DataFrame(rows), f'{ds}_{name}_contrasts')


# ---------------------------------------------------------------- commands

def has_arms(a, pattern):
    return any((Path(a.root) / a.partition / 'pred').glob(pattern))


def cmd_reproduce(a):
    ref = json.loads((INPUTS / 'reference_numbers.json').read_text())
    r = Report(a)
    bad = []
    for ds in a.datasets:
        specs = list(ref[ds]['auroc'])
        r.section(f'{ds}: p2 arms')
        table = arm_summary(r.cache, ds, specs)
        r.table(table)
        for spec, want in ref[ds]['auroc'].items():
            got = float(table.loc[table.spec == spec, 'auroc'].iloc[0])
            if abs(got - want) > 5e-6:
                bad.append(f'{ds} {spec}: {got:.6f} != {want:.6f}')
        for spec, want in ref[ds].get('brier', {}).items():
            got = float(table.loc[table.spec == spec, 'brier'].iloc[0])
            if abs(got - want) > 5e-6:
                bad.append(f'{ds} {spec} Brier: {got:.6f} != {want:.6f}')
        if a.boot:
            row = describe(r.cache, ds, parse_contrast('RF+orig_C - RF'), a.boot)
            r.table(pd.DataFrame([row]))
            want = ref[ds]['ci']
            if abs(row['delta_auroc'] - want['delta']) > 5e-5 or abs(row['ci_low'] - want['low']) > 5e-4 \
                    or abs(row['ci_high'] - want['high']) > 5e-4:
                bad.append(f'{ds} CI: {row} vs {want}')
    r.save()
    if bad:
        print('MISMATCH\n  ' + '\n  '.join(bad))
        sys.exit(1)
    print('reproduced the reviewed p2 numbers')


def cmd_schedule(a):
    if not has_arms(a, '*_sched_*'):
        print('no schedule results under', Path(a.root) / a.partition / 'pred')
        return
    r = Report(a)
    for ds in a.datasets:
        models = sorted({m.group(1) for f in (Path(a.root) / a.partition / 'pred').glob(f'{ds}_sched_*_f0_s0.npz')
                         for m in [re.match(rf'{ds}_sched_(.+)_e\d+_T\d+_f0_s0', f.name)] if m})
        for model in models:
            grid = sorted({(int(m.group(1)), int(m.group(2))) for f in (Path(a.root) / a.partition / 'pred').glob(f'{ds}_sched_{model}_e*_f0_s0.npz')
                           for m in [re.search(r'_e(\d+)_T(\d+)_f0', f.name)] if m})
            specs = [f'sched_{model}_e{e}_T{t}' for e, t in grid]
            have = set(grid)
            epochs = sorted({e for e, _ in grid})
            contrasts = [f'sched_{model}_e{e}_T{e} - sched_{model}_e{e}_T32' for e in epochs if e != 32 and (e, e) in have and (e, 32) in have]
            for e1, e2 in zip(epochs, epochs[1:]):
                t2 = e2 if (e2, e2) in have else 32
                if (e1, e1) in have and (e2, t2) in have:
                    contrasts.append(f'sched_{model}_e{e2}_T{t2} - sched_{model}_e{e1}_T{e1}')
                if (e1, 32) in have and (e2, 32) in have:
                    contrasts.append(f'sched_{model}_e{e2}_T32 - sched_{model}_e{e1}_T32')
            r.block(ds, specs, contrasts, f'sched_{model}')
    r.save()


def cmd_distill(a):
    if not has_arms(a, '*_dist_*'):
        print('no distillation results under', Path(a.root) / a.partition / 'pred')
        return
    r = Report(a)
    s = '_Tep' if a.tmax_suffix else ''
    A_h, A_r, A_e, C_h, C_r, C_e = (f'dist_{x}_{y}{s}' for x in 'AC' for y in ('hard', 'rf', 'ens'))
    for ds in a.datasets:
        specs = ['RF', A_h, A_r, A_e, C_h, C_r, C_e, f'RF+{A_h}', f'RF+{C_h}', f'RF+{C_e}', f'0.5*RF+0.25*{A_h}+0.25*{C_h}']
        contrasts = [f'{C_e} - {C_h}', f'{C_r} - {C_h}', f'{A_e} - {A_h}', f'{C_e} - {C_h} - {A_e} + {A_h}',
                     f'{C_e} - RF', f'{C_e} - {A_e}', f'RF+{A_h} - {C_h}', f'RF+{A_h} - {C_e}']
        r.block(ds, specs, contrasts, 'distill')
        try:
            arms = arm_summary(r.cache, ds, [C_h, C_e, f'RF+{A_h}']).set_index('spec').auroc
            gain = (arms[C_e] - arms[C_h]) / (arms[f'RF+{A_h}'] - arms[C_h])
            line = (f'{ds}: share of the teacher-ensemble gain (RF+A over C) kept by the distilled C student: {gain:.2f} '
                    '(point estimate; unstable when the denominator is small)')
            print(line)
            r.text.append(line + '\n')
        except FileNotFoundError:
            pass
    r.save()


def cmd_masking(a):
    if not has_arms(a, '*_ft_*'):
        print('no fine-tuning results under', Path(a.root) / a.partition / 'pred')
        return
    r = Report(a)
    inits = ['random', 'graph', 'sequence', 'independent', 'joint', 'joint_half', 'joint_comp']
    models = {'herg': ['P1b', 'P1d'], 'tox21': ['TRatoms', 'TRcnn']}
    for ds in a.datasets:
        for model in models[ds]:
            suffix = '_Tep' if a.tmax_suffix else ''
            have = [i for i in inits if arm_files(Path(a.root) / a.partition / 'pred', ds, f'ft_{i}_{model}{suffix}', 0, a.partition)]
            specs = [f'ft_{i}_{model}{suffix}' for i in have]
            contrasts = []
            for i in have:
                if i != 'random':
                    contrasts.append(f'ft_{i}_{model}{suffix} - ft_random_{model}{suffix}')
                if i not in ('joint', 'random') and 'joint' in have:
                    contrasts.append(f'ft_{i}_{model}{suffix} - ft_joint_{model}{suffix}')
            r.block(ds, specs, contrasts, f'ft_{model}')
    hist = []
    for path in sorted((Path(a.pre_root) / 'full').glob('*/history.json')):
        last = json.loads(path.read_text())[-1]
        hist.append({'mode': path.parent.name, **{k: round(v, 4) for k, v in last.items()
                                                  if k.startswith(('env', 'distance', 'consistency', 'epoch'))}})
    if hist:
        r.section('final pretraining losses (a single-branch region near zero beside a flat shared region suggests copying)')
        r.table(pd.DataFrame(hist))
    r.save()


def cmd_compare(a):
    r = Report(a)
    ds = a.dataset
    specs = sorted({s for text in a.contrast for s, _ in parse_contrast(text)})
    r.block(ds, specs, a.contrast, 'compare')
    r.save()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['reproduce', 'schedule', 'distill', 'masking', 'compare'])
    p.add_argument('--root', type=Path, default=HERE / 'runs')
    p.add_argument('--partition', choices=['p1', 'p2', 'p3'], default='p2')
    p.add_argument('--datasets', nargs='+', choices=list(NFOLDS), default=list(NFOLDS))
    p.add_argument('--dataset', choices=list(NFOLDS), default='herg')
    p.add_argument('--contrast', nargs='+', default=[])
    p.add_argument('--boot', type=int, default=4000, help='bootstrap draws, 0 to skip intervals')
    p.add_argument('--n-folds', type=int, help='use only the first N outer folds of each dataset (smoke runs)')
    p.add_argument('--pre-root', type=Path, default=HERE / 'runs/pre')
    p.add_argument('--tmax-suffix', action='store_true', help='read the _Tep arms (runs made with --tmax epochs) of the distillation and fine-tuning stages')
    a = p.parse_args()
    if a.n_folds:
        for ds in NFOLDS:
            NFOLDS[ds] = min(NFOLDS[ds], a.n_folds)
    if a.command == 'reproduce':
        a.partition = 'p2'
        a.root = HERE / 'runs_reproduce'
        # the baseline predictions live in inputs/, so an empty prediction directory is fine
    command = {'reproduce': cmd_reproduce, 'schedule': cmd_schedule, 'distill': cmd_distill,
               'masking': cmd_masking, 'compare': cmd_compare}[a.command]
    try:
        command(a)
    except FileNotFoundError as error:
        sys.exit(f'Incomplete results: {error}\nFinish the stage (it resumes), or use --n-folds N to read only the first N folds.')


if __name__ == '__main__':
    main()
