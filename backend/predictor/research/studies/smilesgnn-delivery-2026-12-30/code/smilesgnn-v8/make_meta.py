"""Freeze what report.py needs (labels, scaffold groups, the three outer partitions) into inputs/analysis_meta.npz,
so the analysis runs anywhere with numpy, pandas, scikit-learn and scipy, without the v6/v7 code.
Run once at bundle build time, in the workspace that has v6 and v3-cases-run."""
import numpy as np

import s8paths as P
from s8parts import FOLDS, groups_of, labels, meta, outer_folds

if __name__ == '__main__':
    out = {}
    for ds in FOLDS:
        table = meta(ds)
        out[f'{ds}_y'] = labels(ds).astype(np.float32)
        out[f'{ds}_group'] = groups_of(table).astype(str)
        for part in ('p1', 'p2', 'p3'):
            out[f'{ds}_{part}'] = outer_folds(ds, part).astype(np.int16)
    np.savez_compressed(P.INPUTS / 'analysis_meta.npz', **out)
    print({k: v.shape for k, v in out.items()})
