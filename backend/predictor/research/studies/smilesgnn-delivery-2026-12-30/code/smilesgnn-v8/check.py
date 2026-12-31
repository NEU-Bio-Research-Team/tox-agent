"""Preflight for the 3090 workspace. Trains nothing. Run before any long job:  bash run.sh check

Fails loudly if v6/v7 differ from the snapshot v8 was built against, if a cache or checkpoint is missing, or if the
RF pipeline does not reproduce the predictions the rescue session saved (which also proves features_cache.npz is the
same one it used).
"""
import argparse
import platform
import sys

import numpy as np

import s8paths as P


def step(name, fn):
    try:
        out = fn()
        print(f'[ok]   {name}' + (f': {out}' if out else ''), flush=True)
        return True
    except Exception as error:  # noqa: BLE001 - report everything, then fail at the end
        print(f'[FAIL] {name}: {type(error).__name__}: {error}', flush=True)
        return False


def versions():
    import sklearn
    import torch
    return f'python {platform.python_version()}, torch {torch.__version__}, sklearn {sklearn.__version__}, numpy {np.__version__}'


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('no CUDA device visible (set CUDA_VISIBLE_DEVICES correctly, or this is a CPU-only shell)')
    props = torch.cuda.get_device_properties(0)
    return f'{props.name}, {props.total_memory / 2**30:.1f} GiB'


def hashes():
    bad = P.verify_environment(strict=False)
    if bad:
        raise RuntimeError('; '.join(bad))
    return f'{len(P.expected_hashes()["files"])} files match'


def corpus_audit():
    import corpus
    corpus.verify()
    return 'filtered ZINC corpus and split inputs match the audit'


def caches():
    from batches import Pool
    sizes = {name: Pool(name).n for name in ('herg_train', 'tox21_train')}
    return str(sizes)


def checkpoint():
    import s8pre
    _, digest = s8pre.load_source('joint', P.HERE / 'runs/pre')
    return digest[:16]


def partitions():
    import s8parts
    return ', '.join(f'{ds}:{part}' for ds in s8parts.FOLDS for part in ('p1', 'p2', 'p3')
                     if len(s8parts.outer_folds(ds, part)) > 0)


def rf_fidelity(full):
    import s8parts
    import s8rf
    results = []
    for ds in ('herg', 'tox21') if full else ('herg',):
        fold = s8parts.outer_folds(ds, 'p2')
        train, hold = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
        got = s8rf.forest(ds, train, hold)
        with np.load(P.INPUTS / f'partition2_predictions/{ds}_RF_f0_s0.npz') as z:
            np.testing.assert_array_equal(z['row'], hold)
            diff = float(np.abs(z['p'] - got).max())
        if diff > 1e-6:
            raise RuntimeError(f'{ds} RF fold 0 differs from the saved predictions by {diff:.2e}')
        results.append(f'{ds} fold0 max diff {diff:.1e}')
    return ', '.join(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', action='store_true', help='also refit the Tox21 forest (about a minute more)')
    p.add_argument('--no-rf', action='store_true')
    a = p.parse_args()
    steps = [('versions', versions), ('gpu', gpu), ('v6/v7 snapshot hashes', hashes), ('corpus audit', corpus_audit), ('feature caches load', caches),
             ('joint checkpoint loads', checkpoint), ('partitions p1/p2/p3', partitions)]
    if not a.no_rf:
        steps.append(('RF reproduces saved p2 predictions', lambda: rf_fidelity(a.full)))
    ok = [step(name, fn) for name, fn in steps]
    if not all(ok):
        sys.exit(1)
    print('preflight passed')


if __name__ == '__main__':
    main()
