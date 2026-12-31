"""Validation comparisons on identical rows, with paired resampling and Tox21 masks."""
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata

from model import CASES
from prepare import BUNDLE, signature
from screen import SEEDS, OUT, task_auc, version

BASES = {
    'base': ('z', 'base'),
    'Z1_S': ('z', 'Z1_s_d01'),
    'Z1_G': ('z', 'Z1_g_d01'),
    'Z1': ('z', 'Z1_sg_d01'),
    'G2_q': ('v4g', 'G2_q'),
    'e': ('afd', 'e'),
    'F_b': ('afd', 'F_b'),
    'S_b1': ('v4s', 'S_b1'),
    'v5_stack': ('v5', 'S_b1'),
}


def old_predictions(ds, y):
    cols = [0] if ds == 'herg' else np.arange(1, 13)
    values = {}
    for name, (stage, case) in BASES.items():
        runs = []
        for seed in (range(30, 35) if stage == 'v5' else SEEDS):
            f = BUNDLE / f'results/preds/{stage}_{ds}/{case}_s{seed}.npz'
            with np.load(f) as z:
                np.testing.assert_equal(y, z['Yv'][:, cols])
                runs.append(z['Pv'][:, cols])
        values[name] = np.stack(runs)
    # Raw validation probabilities from the same fixed RF bank, without logit clipping.
    with np.load(BUNDLE / 'analysis/v5_base_preds.npz') as z:
        label = 'hERG' if ds == 'herg' else 'Tox21'

        def pred(fs, kind):
            return z[f'{fs}|{kind}|{label}|val'].reshape(y.shape)

        values['RF'] = pred('F0', 'RF')[None]
        combos = ([('F0', 'RF'), ('F1', 'RF'), ('F0', 'HGB'), ('F1', 'HGB')]
                  if ds == 'herg' else [('F1', 'RF3'), ('F1', 'ET')])
        values['v5_rank'] = np.mean([rankdata(pred(*c), axis=0)/len(y) for c in combos], axis=0)[None]
    assert abs(task_auc(y, values['RF'][0]).mean() - (0.8402 if ds == 'herg' else 0.8092)) < 0.0001
    return values


def predictions(ds, y, folder=OUT):
    values = old_predictions(ds, y)
    rewrites, params = {}, {}
    sig, ver = signature(ds), version()
    for case in CASES:
        runs = []
        for s in SEEDS:
            f = folder / f'{ds}_{case}_{s}.json'
            meta = json.loads(f.read_text())
            assert (meta['case'], meta['seed'], meta['data'], meta['version'], meta['dead']) == (case, s, sig, ver, [])
            with np.load(f.with_suffix('.npz')) as z:
                p = z['p']
            np.testing.assert_allclose(task_auc(y, p[0]).mean(), meta['val'], atol=1e-6)
            runs.append(p)
            params[case] = meta['trainable']
        values[case] = np.stack(runs)[:, 0]
        if runs[0].shape[0] > 1:
            rewrites[case] = np.stack(runs).mean(0)[1:]
    return values, rewrites, params


def chemistry(tr, va):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(parents):
        return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in parents]).astype('float32')

    a, b = fp(tr.parent.dropna().unique()), fp(va.parent)
    common = b @ a.T
    similarity = common / (a.sum(1)[None, :] + b.sum(1)[:, None] - common).clip(min=1)
    return similarity.max(1), ~va.parent.isin(tr.parent).values


def sample_weights(groups, repeats=2000, seed=2718):
    labels, which = np.unique(groups, return_inverse=True)
    k = len(labels)
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1/k), size=repeats)
    return counts[:, which].astype(np.float64)


def bootstrap_auc(y, pred, weights):
    """Weighted Mann-Whitney, with tied scores receiving half credit in each resample."""
    out = []
    for label, p in zip(y.T, pred.T):
        idx = np.flatnonzero(np.isfinite(label))
        ix = idx[np.argsort(p[idx])]
        starts = np.flatnonzero(np.r_[True, np.diff(p[ix]) != 0])
        values = label[ix]
        chunk = []
        for i in range(0, len(weights), 250):
            w = weights[i:i+250, ix]
            pos = np.add.reduceat(w * values, starts, axis=1)
            neg = np.add.reduceat(w * (1-values), starts, axis=1)
            u = (pos * (neg.cumsum(1) - neg/2)).sum(1)
            den = pos.sum(1) * neg.sum(1)
            chunk.append(np.divide(u, den, where=den>0, out=np.full_like(u, np.nan)))
        out.append(np.concatenate(chunk))
    # Keep the same complete set of tasks in every reported resample.
    return np.mean(out, axis=0)
