"""Train-only grouped stress test, with no epoch selection on the held-out folds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer

from model import Model
from prepare import BUNDLE, DATASETS, DEV, HERE, N_REWRITES, load, signature, split_path
from screen import Inputs, BATCH, EPOCHS, SEEDS, loss, predict, version

FOLDS = {'herg': 5, 'tox21': 3}
NEURAL = ('Pair', 'PairG', 'WideG', 'NoCtx', 'Aug', 'Late', 'G', 'S')
CV = HERE / 'cv'
FIXED_EPOCHS = 8


def frame(ds, split):
    # Use only unlabelled structural metadata and check row alignment.
    table = pd.read_csv(BUNDLE/'analysis/mols.csv', usecols=[
        'dataset', 'split', 'smiles', 'parent', 'scaffold_generic', 'heavy'])
    sub = table[(table.dataset == ds) & (table.split == split)]
    assert sub.smiles.tolist() == pd.read_csv(split_path(ds, split), usecols=['smiles']).smiles.tolist()
    return sub


def folds(ds, meta):
    group = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
    parent = meta.parent.fillna(meta.smiles).to_numpy()
    ids = np.full(len(meta), -1, dtype=int)
    for f, (tr, hold) in enumerate(GroupKFold(n_splits=FOLDS[ds]).split(meta, groups=group)):
        assert set(group[tr]).isdisjoint(group[hold])
        assert set(parent[tr]).isdisjoint(parent[hold])
        ids[hold] = f
    assert (ids >= 0).all()
    return ids


def inputs_for_fold(data, tr, hold):
    order = np.r_[tr, hold]
    assert len(order) == data['train_n'] and max(order) < data['train_n']
    x = {k: data[k][order] for k in ['counts', 'tokens', 'pos', 'bins', 'shuffle', 'y']}
    x['train_n'], x['signature'] = len(tr), data['signature']
    # Rebuild the vocabulary based only on this fold's training rows.
    seen = torch.unique(x['tokens'][:len(tr)]).long()
    seen = seen[seen > 1]
    remap = torch.ones(len(data['vocab'])+2, dtype=torch.int16)
    remap[0] = 0
    remap[seen] = torch.arange(2, 2+len(seen), dtype=remap.dtype)
    x['tokens'] = remap[x['tokens'].long()]
    x['vocab'] = seen
    offsets = data['counts'].cumsum(0) - data['counts']
    take = torch.repeat_interleave(offsets[order] - (x['counts'].cumsum(0) - x['counts']), x['counts'])
    x['nodes'] = data['nodes'][torch.arange(len(take)) + take]
    return Inputs(x)


class NoContext(nn.Module):
    """Same atom lexemes as Pair, no neighbouring tokens, position or punctuation."""
    def __init__(self, vocab):
        super().__init__()
        self.atom = nn.Sequential(nn.Embedding(vocab, 64, padding_idx=0),
                                  nn.Linear(64, 480), nn.GELU(), nn.Linear(480, 64), nn.LayerNorm(64))

    def forward(self, tokens, pos):
        return self.atom(tokens.gather(1, pos))


def build(case, vocab, tasks):
    if case == 'WideG':
        return Model('PairG', vocab, tasks, d=96)
    if case == 'NoCtx':
        model = Model('Pair', vocab, tasks)
        model.seq = NoContext(vocab)
        return model
    return Model(case, vocab, tasks)


def fixed_fit(data, case, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(case, data.vocab, data.y.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.005, fused=DEV=='cuda')
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    for epoch in range(FIXED_EPOCHS):
        model.train()
        for step, rows in enumerate(np.array_split(rng.permutation(data.cut), int(np.ceil(data.cut/BATCH)))):
            view = torch.randint(N_REWRITES+1, (len(rows),), device=DEV) if case == 'Aug' else 0
            opt.zero_grad(set_to_none=True)
            z = model(*data.batch(rows, view))
            loss(z, data.y[torch.as_tensor(rows, device=DEV)]).backward()
            if epoch == 0 and step == 0:
                assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        lr.step()
    return predict(model, data), sum(p.numel() for p in model.parameters())


def rf_features(meta):
    with np.load(BUNDLE/'analysis/features_cache.npz') as z:
        ids = pd.Index(z['idx']).get_indexer(meta.index)
        good = ids >= 0
        assert np.array_equal(good, meta.parent.notna().values)
        # v4 stores zeros for the single unstandardizable Tox21 training parent.
        fp = np.concatenate([z[k][ids] for k in ('ecfp', 'ap', 'maccs')], 1)
        fp[~good] = 0
        desc = z['desc'][ids].astype(float)
        desc[~good] = np.nan
        desc[~np.isfinite(desc)] = np.nan
        return fp, desc


def rf_fold(ds, bank, y, tr, hold, jobs):
    fp, desc = bank
    med = np.nanmedian(desc[tr], 0)
    values = np.where(np.isfinite(desc), desc, med)
    values = values[:, values[tr].std(0) > 0]
    norm = QuantileTransformer(n_quantiles=200, output_distribution='normal', random_state=0).fit(values[tr])
    x = np.concatenate([fp, norm.transform(values).astype(np.float32)], 1)
    result = []
    for label in y.T:
        ix = tr[np.isfinite(label[tr])]
        forest = RandomForestClassifier(n_estimators=500 if ds == 'herg' else 300, n_jobs=jobs,
                                        random_state=0, class_weight='balanced_subsample')
        forest.fit(x[ix], label[ix].astype(int))
        result.append(forest.predict_proba(x[hold])[:, 1])
    return np.column_stack(result)


def tag(ds):
    return hashlib.sha256(Path(__file__).read_bytes() + (version()+signature(ds)).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=['rf', 'models'])
    parser.add_argument('--jobs', type=int, default=10)
    parser.add_argument('--out', type=Path, default=CV)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(exist_ok=True, parents=True)
    for ds in DATASETS:
        meta = frame(ds, 'train')
        fold = folds(ds, meta)
        y = pd.read_csv(split_path(ds, 'train')).iloc[:, 1:].values
        if args.lane == 'rf':
            cases, bank = ('RF',), rf_features(meta)
        else:
            cases, data = NEURAL, load(ds)
        run_id = tag(ds)
        for f in range(FOLDS[ds]):
            tr, hold = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            assert np.all((np.nansum(y[hold], 0) > 0) &
                          (np.nansum(y[hold], 0) < np.isfinite(y[hold]).sum(0)))
            if args.lane == 'models':
                inputs = inputs_for_fold(data, tr, hold)
                np.testing.assert_equal(inputs.yv, y[hold])
            for case in cases:
                path = args.out / f'{ds}_{case}_fold{f}.npz'
                if path.exists():
                    with np.load(path) as z:
                        assert z['tag'].item() == run_id, 'Incompatible CV files, choose another --out'
                    continue
                if case == 'RF':
                    p, count = rf_fold(ds, bank, y, tr, hold, args.jobs)[None], 0
                else:
                    runs = [fixed_fit(inputs, case, s) for s in SEEDS]
                    p, count = np.stack([r[0] for r in runs]), runs[0][1]
                assert np.isfinite(p).all()
                np.savez_compressed(path, row=hold, p=p, trainable=count, tag=run_id)
                print(ds, 'fold', f, case, p.shape, flush=True)


if __name__ == '__main__':
    main()
