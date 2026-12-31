"""Pretraining checkpoints for v8: paths, signature, builder and loader.

Any mode, v7's (graph, sequence, independent, no_distance, no_consistency, joint) or v8's (joint_same, joint_half,
joint_comp), is trained by exp_pretrain.py with the loop copied from v7's pretrain.py and saved under runs/pre/.
The existing v7 `joint` checkpoint is used as is, through v7's own loader.
"""
from pathlib import Path
from types import SimpleNamespace

import torch

import s8paths as P
from batches import vocabulary
from corpus import V3
from features import check
from finetune import pretrained as v7_pretrained
from network import PRE, Pretrain
from pretrain import RUNS as V7_RUNS, signature as v7_signature
from s8masking import MODES, Pretrain8

ALL_MODES = tuple(dict.fromkeys((*PRE, *MODES)))
V7_ONLY_JOINT = 'joint'


def signature():
    sig = dict(v7_signature())
    sig['s8masking.py'] = P.sha(P.HERE / 's8masking.py')
    return sig


def checkpoint_path(root, name, seed, smoke):
    return Path(root) / ('smoke' if smoke else 'full') / f'{name}_s{seed}' / 'last.pt'


def build(vocab, name):
    return Pretrain8(vocab, name) if name in MODES else Pretrain(vocab, name)


def load_source(name, root, pre_seed=0, smoke=False):
    """Return (module with .graph/.seq, sha) for a pretraining mode, or (None, None) for random initialisation."""
    if name == 'random':
        return None, None
    if name == V7_ONLY_JOINT and not smoke and pre_seed == 0:  # seed 0 is v7's checkpoint; other seeds are trained by exp_pretrain
        return v7_pretrained(SimpleNamespace(root=V7_RUNS, init='joint', pre_seed=pre_seed, smoke=False))
    path = checkpoint_path(root, name, pre_seed, smoke)
    state = torch.load(path, map_location='cpu', weights_only=True)
    cfg = state['cfg']
    if (cfg['mode'] != name or cfg['smoke'] != smoke or cfg['seed'] != pre_seed or cfg['code'] != signature()
            or cfg['cache'] != check('zinc') or cfg['vocab'] != vocabulary() or len(state['history']) != cfg['epochs']):
        raise RuntimeError(f'{path} is incomplete or was built with different code')
    source = build(len(cfg['vocab']), name)
    source.load_state_dict(state['model'], strict=True)
    return source, P.sha(path)
