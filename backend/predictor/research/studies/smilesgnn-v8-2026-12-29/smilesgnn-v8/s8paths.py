"""Paths and import wiring shared by every v8 script. Import this module first.

v8 sits next to smilesgnn-v6, smilesgnn-v7 and v3-cases-run in the workspace root and
reuses their code without editing it, so the v7 pretraining checkpoint stays valid.
"""
import os

# Must be set before the first CUDA call so deterministic prediction works (v7 does the same).
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Workspace root: the directory that holds smilesgnn-v6, smilesgnn-v7 and v3-cases-run.
WS = Path(os.environ.get('SMILESGNN_WS') or HERE.parent)
V6 = WS / 'smilesgnn-v6'
V7 = WS / 'smilesgnn-v7'
V3 = WS / 'v3-cases-run' / 'smilesgnn-v3-cases'
INPUTS = HERE / 'inputs'
RESCUE = V7 / 'runs/rescue_cv_2026-12-29'

for path in (V6, V7):  # v7 wins on a name clash
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SEEDS = (0, 1, 2)
# Epoch budget of the rescue recipes: hERG 'longer', Tox21 'balanced'.
EPOCHS = {'herg': 16, 'tox21': 8}
LOSS_KIND = {'herg': 'plain', 'tox21': 'balanced'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def expected_hashes():
    return json.loads((INPUTS / 'expected_hashes.json').read_text())


def verify_environment(strict=True):
    """Compare the v6/v7/vendor files on disk with the snapshot this bundle was built against."""
    want = expected_hashes()
    bad = []
    for rel, digest in want['files'].items():
        path = WS / rel
        if not path.exists():
            bad.append(f'missing {rel}')
        elif sha(path) != digest:
            bad.append(f'changed {rel}')
    if bad and strict:
        raise RuntimeError('The v6/v7 code differs from the snapshot v8 was built against:\n  ' + '\n  '.join(bad))
    return bad
