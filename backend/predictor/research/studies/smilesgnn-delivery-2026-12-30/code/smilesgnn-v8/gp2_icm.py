"""Tox21 GP2 multi-task (ICM) versus independent tasks (ST), CV on p2/p3 train rows only.

Same kernel (v10 G + P graph kernel), same observed-label mask, same class weights (n_obs/2 per class per task) and
same centred targets; ST = independent tasks, ICM = Omega-coupled solve (v10 mechanism.solve_observed, Omega = (I + max(C,0))/2
from outer-train labels). Mixes with the network use per-task rank normalisation within the holdout fold (the network and the
ridge scores live on different scales), seed-averaged network ranks. Arms saved as runs/<part>/pred/tox21_<arm>_f<f>_s0.npz:
gp2st_rk, gp2icm_rk, mix_comp_gp2st, mix_comp_gp2icm  (comp = ft_joint_comp_TRcnn, 3 seeds averaged first).
"""
import argparse
import sys

import numpy as np
from scipy.stats import rankdata

import s8paths as P
from s8paths import HERE
sys.path.insert(0, str(HERE.parent / 'smilesgnn-v10-study'))
from mechanism import solve_observed, task_cov  # noqa: E402
from v10_memory import encode, kernel  # noqa: E402
from batches import Pool  # noqa: E402
from s8parts import labels, outer_folds  # noqa: E402
from s8recipe import save_prediction  # noqa: E402

rk = lambda a: np.column_stack([rankdata(c) / len(c) for c in a.T])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--partition', default='p2')
    a = ap.parse_args()
    P.verify_environment()
    pool = Pool('tox21_train')
    nodes, edges, n = (pool.x[k].cpu().numpy() for k in ('nodes', 'edges', 'n'))
    _, blk = encode(((nodes[i], edges[i], n[i]) for i in range(pool.n)))
    K = kernel(blk, blk)
    y, fold = labels('tox21'), outer_folds('tox21', a.partition)
    root = HERE / 'runs' / a.partition / 'pred'
    for f in range(3):
        tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        om = task_cov(y[tr])
        st, icm, info = solve_observed(K[np.ix_(tr, tr)], K[np.ix_(ev, tr)], y[tr], om)
        comp = np.mean([np.load(root / f'tox21_ft_joint_comp_TRcnn_f{f}_s{s}.npz')['p'] for s in range(3)], axis=0)
        out = {'gp2st_rk': rk(st), 'gp2icm_rk': rk(icm), 'mix_comp_gp2st': (rk(comp) + rk(st)) / 2,
               'mix_comp_gp2icm': (rk(comp) + rk(icm)) / 2}
        for name, p in out.items():
            save_prediction(root / f'tox21_{name}_f{f}_s0.npz', ev, p)
        print(a.partition, 'fold', f, 'cg iters', info['iters'], 'rel err', f"{info['relative_error']:.1e}", flush=True)


if __name__ == '__main__':
    main()
