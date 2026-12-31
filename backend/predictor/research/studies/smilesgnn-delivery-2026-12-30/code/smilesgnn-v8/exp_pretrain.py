"""E3a. Pretrain the comparison and mask-overlap modes on the filtered ZINC corpus (v7 recipe, copied).

20 epochs, batch 256, AdamW lr 1e-3 cosine to 1e-4, seed 0, same row order for every mode. The v7 `joint` checkpoint
already exists and is not retrained. Resumable: call again with --resume.
--smoke trains 2 epochs of 3 batches on hERG molecules (no ZINC cache needed) into runs_smoke/.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

import s8paths  # noqa: F401  (must come first: wires sys.path)
import s8pre
from batches import DEVICE, Pool, vocabulary
from corpus import verify
from features import check
from pretrain import backward, save

from s8paths import HERE

DEFAULT_MODES = ['joint_half', 'joint_comp', 'graph', 'sequence', 'independent']


def run(a, pool, name):
    path = s8pre.checkpoint_path(a.root, name, a.seed, a.smoke)
    cfg = dict(mode=name, seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr, smoke=a.smoke,
               code=s8pre.signature(), vocab=vocabulary(), cache=check('zinc'),
               torch=str(torch.__version__), device=DEVICE.type)
    torch.manual_seed(a.seed)
    model = s8pre.build(len(cfg['vocab']), name).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.005, fused=DEVICE.type == 'cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr / 10)
    history = []
    if path.exists():
        if not a.resume:
            raise FileExistsError(f'{path} exists, use --resume or a new --root')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        if cfg != saved['cfg']:
            raise RuntimeError('Incompatible pretraining setup. Use a different --root.')
        model.load_state_dict(saved['model'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['cpu_rng'])
        if DEVICE.type == 'cuda':
            torch.cuda.set_rng_state(saved['gpu_rng'])
        history = saved['history']
        print('Resuming', name, 'after epoch', len(history), flush=True)
    count = min(pool.n, 3 * a.batch) if a.smoke else pool.n
    for ep in range(len(history) + 1, a.epochs + 1):
        start = time.perf_counter()
        totals = {}
        rng = torch.Generator(device=DEVICE).manual_seed(a.seed + ep)
        rows = torch.randperm(pool.n, device=DEVICE, generator=rng)[:count]
        model.train()
        for j, ix in enumerate(rows.tensor_split(math.ceil(count / a.batch))):
            b = pool.batch(ix)
            opt.zero_grad(set_to_none=True)
            loss, terms = model(b)
            backward(loss, model, j == 0 and ep == 1)
            opt.step()
            for k, v in dict(terms, loss=loss).items():
                totals[k] = totals.get(k, 0) + v.detach() * len(ix)
        record = {k: float(v / count) for k, v in totals.items()}
        if not all(math.isfinite(v) for v in record.values()):
            raise ValueError('Nonfinite objective')
        record.update(epoch=ep, rows=count, lr=opt.param_groups[0]['lr'], seconds=round(time.perf_counter() - start, 2))
        schedule.step()
        history.append(record)
        save(dict(cfg=cfg, model=model.state_dict(), history=history, optimizer=opt.state_dict(),
                  scheduler=schedule.state_dict(), cpu_rng=torch.get_rng_state(),
                  gpu_rng=torch.cuda.get_rng_state() if DEVICE.type == 'cuda' else None), path)
        path.with_name('history.json').write_text(json.dumps(history, indent=1) + '\n')
        print(name, record, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes', nargs='+', choices=s8pre.ALL_MODES, default=DEFAULT_MODES)
    p.add_argument('--root', type=Path, default=HERE / 'runs/pre')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.epochs is None:
        a.epochs = 2 if a.smoke else 20
    if a.epochs < 1 or a.batch < 2 or a.lr <= 0:
        p.error('Invalid training budget')
    s8paths.verify_environment()
    try:
        verify()
    except Exception as error:
        if not a.smoke:
            raise
        print('corpus.verify skipped in smoke mode:', error)
    torch.set_float32_matmul_precision('high')
    pool = Pool('herg_train' if a.smoke else 'zinc')
    print('pretraining on', 'hERG molecules (smoke)' if a.smoke else 'ZINC', pool.n, 'device', DEVICE, flush=True)
    for name in a.modes:
        run(a, pool, name)


if __name__ == '__main__':
    main()
