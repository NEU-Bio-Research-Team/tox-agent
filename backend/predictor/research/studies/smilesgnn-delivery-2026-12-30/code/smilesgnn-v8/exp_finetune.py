"""E3b. Fine-tune every pretraining init with the rescue recipes and score on the outer folds.

hERG: P1b and P1d, plain BCE, 16 epochs.  Tox21: task-readout atoms and CNN, balanced BCE, 8 epochs.
Inits: random (no pretraining), the v7 joint checkpoint, and every checkpoint produced by exp_pretrain.py.
This replaces v7's run.sh `comparisons`, which fine-tunes P1d only, for 8 epochs, with the plain loss.
Use --tmax epochs to apply the schedule that E1 favoured. With --pre-seed N (N > 0) the arms are named ft_<init>P<N>_<model>.
Every prediction stores the sha256 of the pretraining checkpoint it started from; resuming against a different checkpoint stops.
"""
from pathlib import Path

import numpy as np

import s8paths  # noqa: F401  (must come first: wires sys.path)
import s8pre
import s8run
from batches import Pool
from s8models import MODELS
from s8parts import labels, outer_folds
from s8recipe import fit_net, save_prediction, to_rows

FT_MODELS = {'herg': ['P1b', 'P1d'], 'tox21': ['TRatoms', 'TRcnn']}
DEFAULT_INITS = ['random', 'graph', 'sequence', 'independent', 'joint', 'joint_half', 'joint_comp']


def main():
    p = s8run.parser(__doc__)
    p.add_argument('--inits', nargs='+', choices=['random', *s8pre.ALL_MODES], default=DEFAULT_INITS)
    p.add_argument('--pre-root', type=Path, default=s8run.HERE / 'runs/pre')
    p.add_argument('--pre-seed', type=int, default=0)
    p.add_argument('--models', nargs='+', help='override the default models of each dataset')
    a = p.parse_args()
    s8run.setup(a)
    suffix = '' if a.tmax == 'fixed32' else '_Tep'
    for init in a.inits:
        src, digest = s8pre.load_source(init, a.pre_root, a.pre_seed, a.smoke)
        digest = digest or ''
        init_tag = init if a.pre_seed == 0 or init == 'random' else f'{init}P{a.pre_seed}'
        for ds in a.datasets:
            pool = Pool(ds + '_train')
            fold, y = outer_folds(ds, a.partition), labels(ds)
            epochs = s8run.epochs_for(a, ds)
            for f in s8run.folds_to_run(a, ds)[:1 if a.smoke else None]:
                train_rows, hold_rows = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                if a.smoke:
                    train_rows = s8run.smoke_subset(y, train_rows, 400)
                tr, ev = to_rows(train_rows), to_rows(hold_rows)
                for model in a.models or FT_MODELS[ds]:
                    case, build = MODELS[ds][model]
                    arm = f'ft_{init_tag}_{model}{suffix}'
                    for seed in a.seeds[:1 if a.smoke else None]:
                        path = s8run.pred_path(a, ds, arm, f, seed)
                        if path.exists():
                            with np.load(path) as old:
                                if str(old['pre_sha']) != digest:
                                    raise FileExistsError(f'{path} was fitted from a different pretraining checkpoint; '
                                                          'use another --root or remove it')
                            continue
                        tick = s8run.clock()
                        out, losses = fit_net(pool, tr, ev, src=src, case=case, build=build, seed=seed,
                                              kind=s8run.kind_for(ds), epochs=epochs,
                                              tmax=s8run.tmax_for(a, epochs))
                        save_prediction(path, hold_rows, out, loss=losses, pre_sha=digest)
                        print(ds, arm, 'fold', f, 'seed', seed, 'final loss', f'{losses[-1]:.4f}', tick(), flush=True)


if __name__ == '__main__':
    main()
