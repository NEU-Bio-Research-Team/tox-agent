"""E1. Epoch count and cosine length, separated.

The rescue recipes call CosineAnnealingLR(T_max=32) but train 8 or 16 epochs, so the learning rate never
finishes its decay. This grid trains each model for E in {8, 16, 32} epochs with T_max = 32 (as before) and
with T_max = E (full decay), same seeds, same folds. E = 32 appears once (the two schedules coincide).
"""
import numpy as np

import s8paths  # noqa: F401  (must come first: wires sys.path)
import s8run
from batches import Pool
from s8models import MODELS
from s8parts import labels, outer_folds
from s8recipe import fit_net, save_prediction, to_rows


def main():
    p = s8run.parser(__doc__)
    p.add_argument('--epochs-grid', nargs='+', type=int, default=[8, 16, 32])
    p.add_argument('--models', nargs='+', help='default: every model of the dataset')
    a = p.parse_args()
    s8run.setup(a)
    grid = [1, 2] if a.smoke else a.epochs_grid
    src, _ = s8run.joint_source()
    for ds in a.datasets:
        pool = Pool(ds + '_train')
        fold, y = outer_folds(ds, a.partition), labels(ds)
        for f in s8run.folds_to_run(a, ds)[:1 if a.smoke else None]:
            train_rows, hold_rows = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            if a.smoke:
                train_rows = s8run.smoke_subset(y, train_rows, 400)
            tr, ev = to_rows(train_rows), to_rows(hold_rows)
            for model in a.models or MODELS[ds]:
                case, build = MODELS[ds][model]
                for epochs in grid:
                    for tmax in sorted({32, epochs}):
                        arm = f'sched_{model}_e{epochs}_T{tmax}'
                        for seed in a.seeds[:1 if a.smoke else None]:
                            path = s8run.pred_path(a, ds, arm, f, seed)
                            if path.exists():
                                continue
                            tick = s8run.clock()
                            out, losses = fit_net(pool, tr, ev, src=src, case=case, build=build, seed=seed,
                                                  kind=s8run.kind_for(ds), epochs=epochs, tmax=tmax)
                            save_prediction(path, hold_rows, out, loss=losses)
                            print(ds, arm, 'fold', f, 'seed', seed, 'final loss', f'{losses[-1]:.4f}', tick(), flush=True)


if __name__ == '__main__':
    main()
