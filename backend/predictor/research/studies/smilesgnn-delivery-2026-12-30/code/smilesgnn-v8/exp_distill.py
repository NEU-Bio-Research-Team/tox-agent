"""E2. Cross-fitted distillation of RF + atom-only network into one SMILESGNN student.

For each outer fold, the outer-train rows are split into inner scaffold folds. A teacher is fitted on the inner
train part and predicts the inner holdout, so every outer-train row gets a soft label from a teacher that never
saw it, and no teacher ever saw the outer holdout. Students are then trained on the outer-train rows with the
hard label plus (for the distilled arms) the soft label, and scored on the outer holdout.

  teachers   RF (v6 forest, unchanged)  and  A = the atom-only network (hERG P1b, Tox21 task-readout atoms)
  soft label rf = calibrated RF,  ens = mean of calibrated RF and calibrated A   (Platt maps cross-fitted over the inner folds)
  students   A and C (C = the context model: hERG P1d, Tox21 task-readout CNN)
  arms       dist_{A|C}_{hard|rf|ens}   hard is the same recipe without the soft term (paired control)

The soft term is cross-entropy to the teacher probability on observed labels, at weight lambda (default 0.5);
under the balanced Tox21 loss the student logit is moved back by log(pos_weight) first so the weight is not applied twice.
"""
import numpy as np

import s8paths  # noqa: F401  (must come first: wires sys.path)
import s8run
from batches import Pool
from s8calib import crossfit
from s8models import MODELS, STUDENTS
from s8parts import INNER_FOLDS, inner_folds, labels, outer_folds
from s8recipe import fit_net, save_prediction, soft_table, to_rows
import s8rf

TARGETS = ('hard', 'rf', 'ens')


def lam_tag(lam):
    return '' if lam == 0.5 else f'_l{int(round(lam * 100))}'


def teacher_a(a, ds, pool, src, f, rows, inner, seed, epochs, tmax, limit):
    """Out-of-fold predictions of the atom-only network for the outer-train rows."""
    case, build = MODELS[ds][STUDENTS[ds]['A']]
    out = np.full((len(rows), len(pool.tasks)), np.nan)
    for k in range(INNER_FOLDS):
        train, hold = rows[inner != k], rows[inner == k]
        path = a.root / a.partition / 'teachers' / f'A_{ds}_f{f}_k{k}_s{seed}{"_Tep" if a.tmax == "epochs" else ""}.npz'
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z['row'], hold)
                out[inner == k] = z['p']
            continue
        tick = s8run.clock()
        fit_train = limit(train)
        p, _ = fit_net(pool, to_rows(fit_train), to_rows(hold), src=src, case=case, build=build, seed=seed,
                       kind=s8run.kind_for(ds), epochs=epochs, tmax=tmax)
        save_prediction(path, hold, p)
        out[inner == k] = p
        print(ds, 'teacher A fold', f, 'inner', k, 'seed', seed, tick(), flush=True)
    return out


def teacher_rf(a, ds, f, rows, inner, limit):
    out = np.full((len(rows), len(labels(ds)[0])), np.nan)
    for k in range(INNER_FOLDS):
        train, hold = rows[inner != k], rows[inner == k]
        path = a.root / a.partition / 'teachers' / f'rf_{ds}_f{f}_k{k}.npz'
        out[inner == k] = s8rf.cached(path, ds, limit(train), hold)
    return out


def main():
    p = s8run.parser(__doc__)
    p.add_argument('--lam', type=float, default=0.5, help='weight of the soft term')
    p.add_argument('--targets', nargs='+', choices=TARGETS, default=list(TARGETS))
    a = p.parse_args()
    s8run.setup(a)
    src, _ = s8run.joint_source()
    tmax_tag = '' if a.tmax == 'fixed32' else '_Tep'
    for ds in a.datasets:
        pool = Pool(ds + '_train')
        fold, y = outer_folds(ds, a.partition), labels(ds)
        epochs = s8run.epochs_for(a, ds)
        tmax = s8run.tmax_for(a, epochs)
        for f in s8run.folds_to_run(a, ds)[:1 if a.smoke else None]:
            outer_train, outer_hold = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            keep = (lambda rows: s8run.smoke_subset(y, rows, 400)) if a.smoke else (lambda rows: rows)
            rows, inner = inner_folds(ds, a.partition, f)
            # RF comparator on the outer holdout, and RF out-of-fold labels.
            rf_outer = s8rf.cached(a.root / a.partition / 'teachers' / f'rf_{ds}_f{f}_outer.npz', ds,
                                   keep(outer_train), outer_hold)
            save_prediction(s8run.pred_path(a, ds, 'RF', f, 0), outer_hold, rf_outer)
            rf_oof = teacher_rf(a, ds, f, rows, inner, keep)
            for seed in a.seeds[:1 if a.smoke else None]:
                a_oof = teacher_a(a, ds, pool, src, f, rows, inner, seed, epochs, tmax, keep)
                t_rf = crossfit(rf_oof, y[rows], inner, INNER_FOLDS)
                t_a = crossfit(a_oof, y[rows], inner, INNER_FOLDS)
                soft = {'rf': t_rf, 'ens': (t_rf + t_a) / 2}
                np.savez_compressed(a.root / a.partition / 'teachers' / f'soft_{ds}_f{f}_s{seed}{tmax_tag}.npz', row=rows,
                                    rf_oof=rf_oof, a_oof=a_oof, rf_cal=t_rf, a_cal=t_a, ens=soft['ens'])
                for student, model in STUDENTS[ds].items():
                    case, build = MODELS[ds][model]
                    for target in a.targets:
                        arm = f'dist_{student}_{target}{tmax_tag}' + ('' if target == 'hard' else lam_tag(a.lam))
                        path = s8run.pred_path(a, ds, arm, f, seed)
                        if path.exists():
                            continue
                        tick = s8run.clock()
                        table = None if target == 'hard' else soft_table(pool, rows, soft[target])
                        out, losses = fit_net(pool, to_rows(keep(outer_train)), to_rows(outer_hold), src=src, case=case,
                                              build=build, seed=seed, kind=s8run.kind_for(ds), epochs=epochs,
                                              tmax=tmax, soft=table, lam=a.lam)
                        save_prediction(path, outer_hold, out, loss=losses)
                        print(ds, arm, 'fold', f, 'seed', seed, 'final loss', f'{losses[-1]:.4f}', tick(), flush=True)


if __name__ == '__main__':
    main()
