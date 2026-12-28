"""Sensitivity to dropping scaffold resamples with undefined rare-task AUROC."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from repartition_cv import (FOLDS, SEEDS, bootstrap_auc, partition, path_for, protocol,
                            read_prediction)

root = Path(sys.argv[1])
manifest, table = protocol(root)
meta, labels, folds = partition(manifest, table, 'tox21')
y = labels.to_numpy()
groups = meta.scaffold_generic.fillna('__acyclic__').to_numpy()
boot = defaultdict(list)
for f in range(FOLDS['tox21']):
    rows = np.flatnonzero(folds == f)
    _, idx = np.unique(groups[rows], return_inverse=True)
    w = np.random.default_rng(52021+f).exponential(size=(2000, int(idx.max())+1))[:, idx]
    assert (w > 0).all()
    for name in ('P1b', 'RF', 'Task readout atoms', 'Task readout CNN', 'Shared pooling query'):
        folder = root / 'exploratory_shared_query' if name == 'Shared pooling query' else root
        seeds = (0,) if name == 'RF' else SEEDS
        pred = np.mean([read_prediction(path_for(folder, 'tox21', name, f, s), rows, y.shape[1]) for s in seeds], axis=0)
        value = bootstrap_auc(y[rows], pred, w)
        assert np.isfinite(value).all()
        boot[name].append(value)
pairs = [('Task readout atoms', 'P1b'), ('Task readout atoms', 'RF'),
         ('Task readout CNN', 'Task readout atoms'), ('Shared pooling query', 'P1b'),
         ('Shared pooling query', 'RF'), ('Shared pooling query', 'Task readout atoms')]
output = []
for a, b in pairs:
    delta = (np.stack(boot[a])-boot[b]).mean(0)
    lo, hi = np.quantile(delta, [.025,.975])
    output.append((a, b, lo, hi, len(delta)))
df = pd.DataFrame(output, columns=['a', 'b', 'lo', 'hi', 'draws'])
df.to_csv(root / 'tox21_positive_weight_bootstrap.csv', index=False, float_format='%.8f')
print(df.round(5).to_string(index=False))
