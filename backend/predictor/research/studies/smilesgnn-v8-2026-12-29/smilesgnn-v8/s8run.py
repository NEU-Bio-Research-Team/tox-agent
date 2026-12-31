"""Argument parsing, resume bookkeeping and smoke-test helpers shared by the experiment drivers."""
import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import s8paths as P
from s8paths import EPOCHS, HERE, LOSS_KIND, SEEDS
from batches import DEVICE
from corpus import verify
from finetune import pretrained as v7_pretrained
from pretrain import RUNS as V7_RUNS
import s8parts
from s8parts import FOLDS


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--partition', choices=['p1', 'p2', 'p3'], default='p2',
                   help='outer scaffold partition (p2 is the screening partition, p3 the confirmation one)')
    p.add_argument('--datasets', nargs='+', choices=list(FOLDS), default=list(FOLDS))
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--folds', nargs='+', type=int, help='outer folds to run (default: all)')
    p.add_argument('--root', type=Path, default=HERE / 'runs')
    p.add_argument('--tmax', choices=['fixed32', 'epochs'], default='fixed32',
                   help="cosine length: 32 as in the rescue recipes, or equal to the epoch count")
    p.add_argument('--smoke', action='store_true', help='tiny end-to-end run in runs_smoke/, results are meaningless')
    return p


def setup(a):
    P.verify_environment()
    try:
        verify()
    except Exception as error:  # the laptop mirror has no ZINC source; the server must pass this
        if not a.smoke:
            raise
        print('corpus.verify skipped in smoke mode:', error)
    torch.set_float32_matmul_precision('high')
    if a.smoke:
        a.root = a.root.parent / (a.root.name + '_smoke')
    print('device', DEVICE, 'partition', a.partition, 'root', a.root, flush=True)


def pred_dir(a):
    return a.root / a.partition / 'pred'


def pred_path(a, ds, arm, fold, seed):
    return pred_dir(a) / f'{ds}_{arm}_f{fold}_s{seed}.npz'


def joint_source():
    """The v7 joint-pretrained checkpoint (graph + sequence), as the rescue recipes used."""
    src, digest = v7_pretrained(SimpleNamespace(root=V7_RUNS, init='joint', pre_seed=0, smoke=False))
    return src, digest


def folds_to_run(a, ds):
    return a.folds if a.folds is not None else list(range(FOLDS[ds]))


def tmax_for(a, epochs):
    return 32 if a.tmax == 'fixed32' else epochs


def epochs_for(a, ds):
    return 1 if a.smoke else EPOCHS[ds]


def kind_for(ds):
    return LOSS_KIND[ds]


def smoke_subset(y, rows, n, seed=0):
    """A random subset of `rows` of about n rows in which every task keeps both classes."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.asarray(rows))
    size = min(n, len(order))
    while size < len(order) and not s8parts.label_complete(y, order[:size]):
        size = min(len(order), size + 200)
    return np.sort(order[:size])


def clock():
    start = time.monotonic()
    return lambda: f'{time.monotonic() - start:.1f}s'
