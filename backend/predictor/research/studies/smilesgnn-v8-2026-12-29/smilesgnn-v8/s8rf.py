"""Random-forest teacher and comparator, using the v6 forest unchanged (crossval.rf_features / rf_fold)."""
import os

import numpy as np

import s8paths  # noqa: F401
from crossval import rf_features, rf_fold
from s8parts import labels, meta

_BANKS = {}


def jobs():
    return max(1, min(8, os.cpu_count() or 1))


def bank(ds):
    if ds not in _BANKS:
        _BANKS[ds] = rf_features(meta(ds))
    return _BANKS[ds]


def forest(ds, train_rows, hold_rows):
    """RF probabilities for `hold_rows` from a forest fitted on `train_rows` (indices into the train table)."""
    return rf_fold(ds, bank(ds), labels(ds), np.asarray(train_rows), np.asarray(hold_rows), jobs())


def cached(path, ds, train_rows, hold_rows):
    """Fit once and cache. The cache stores the row indices so a stale file is caught."""
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z['row'], hold_rows)
            np.testing.assert_array_equal(z['train'], train_rows)
            return z['p']
    p = forest(ds, train_rows, hold_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending.npz')
    np.savez_compressed(tmp, row=hold_rows, train=train_rows, p=p.astype(np.float32))
    tmp.replace(path)
    return p
