"""Run named SMILESGNN v2 configurations over seeds on one or several datasets.

    python3 run.py --stage s1_clintox --datasets clintox --configs base,s,g,e --seeds 0,1,2,3,4 --clintox_norm 1

Results are appended to results/<stage>.jsonl (one line per config x seed; finished lines are skipped on
restart) and test predictions are written to results/preds/<stage>/ for offline bootstrap / ensembling.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2lib as L  # noqa: E402
from v2lib import Cfg  # noqa: E402

PRESETS = {c.name: c for c in [
    Cfg("base"),                                              # v1-like: sequence + graph, concatenated
    Cfg("s", views="s"), Cfg("g", views="g"), Cfg("e", views="e"),
    Cfg("aug", aug=True, tta=4),                              # base + random-SMILES augmentation + TTA
    Cfg("s_aug", views="s", aug=True, tta=4),
    Cfg("sge", views="sge"),                                  # + ECFP view
    Cfg("sge_aug", views="sge", aug=True, tta=4),
    Cfg("sge_aug_xattn", views="sge", fusion="xattn", aug=True, tta=4),
    Cfg("base_posw", posw=True), Cfg("sge_aug_posw", views="sge", aug=True, tta=4, posw=True),
    Cfg("e_posw", views="e", posw=True), Cfg("s_posw", views="s", posw=True), Cfg("g_posw", views="g", posw=True),
]}

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True)
ap.add_argument("--datasets", required=True, help="comma list of herg,tox21,clintox (several = joint training)")
ap.add_argument("--configs", required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--clintox_norm", type=int, default=0)
ap.add_argument("--clintox_fold", type=int, default=-1, help=">=0: standardised 5-fold scaffold CV, this fold is the test fold")
ap.add_argument("--guard_against", default="", help="control: remove training rows found in val/test of these datasets even in a single-dataset run")
ap.add_argument("--max_epochs", type=int, default=None)
ap.add_argument("--check_dead", type=int, default=1)
args = ap.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(f"{OUT}/preds/{args.stage}", exist_ok=True)
jl = f"{OUT}/{args.stage}.jsonl"
done = set()
if os.path.exists(jl):
    for line in open(jl):
        r = json.loads(line)
        done.add((r["cfg"]["name"], r["seed"]))

names = args.datasets.split(",")
log = lambda *a: print(*a, flush=True)
t0 = time.time()
data = L.load_all(bool(args.clintox_norm), log, args.clintox_fold)
tok = L.setup(data, log)
against = args.guard_against.split(',') if args.guard_against else None
blocked = L.leakage_guard(data, names, against) if (len(names) > 1 or against) else None
tr_items, removed = L.make_items(data, "train", names, blocked)
va_items, _ = L.make_items(data, "val", names)
te_items, _ = L.make_items(data, "test", names)
train, val, test = L.Pool(tr_items, tok), L.Pool(va_items, tok), L.Pool(te_items, tok)
log(f"[pools] train={train.n} (removed by leakage guard: {removed}) val={val.n} test={test.n} "
    f"| per dataset test: " + ", ".join(f"{n}={int((test.ds == n).sum())}" for n in names)
    + f" | built in {time.time() - t0:.0f}s | clintox_norm={args.clintox_norm}")

for cname in args.configs.split(","):
    cfg = PRESETS[cname]
    first = True  # dead-parameter check on the first seed of every config
    for seed in map(int, args.seeds.split(",")):
        if (cname, seed) in done:
            continue
        model, info = L.train_one(cfg, train, val, names, seed, log, args.max_epochs, check_dead=bool(args.check_dead) and first)
        first = False
        P = L.predict(model, test, cfg.tta if cfg.aug else 0)
        Y = test.Y.cpu().numpy()
        te = L.pool_scores(test, P, names)
        extra = {}
        for n in names:
            sel = test.ds == n
            if n in ("herg", "clintox"):
                c = L.COLS[n][0]
                ok = ~np.isnan(Y[sel, c])
                extra[f"{n}_auprc"] = float(L.average_precision_score(Y[sel, c][ok], P[sel, c][ok]))
        rec = dict(stage=args.stage, fold=args.clintox_fold, cfg=L.asdict(cfg), datasets=names, seed=seed, clintox_norm=args.clintox_norm,
                   test=te, **extra, **info, train_n=train.n, removed_by_guard=removed)
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.savez_compressed(f"{OUT}/preds/{args.stage}/{cname}_s{seed}.npz", P=P, Y=Y, ds=test.ds)
        log(f"{cname:16s} seed={seed} ep={info['best_epoch']:2d}/{info['epochs_run']:2d} val={info['val']:.3f} "
            f"test={ {k: round(v, 3) for k, v in te.items()} } params={info['params']} {info['seconds']}s"
            + (f" DEAD={info['dead']}" if info["dead"] else ""))
        del model
        L.torch.cuda.empty_cache()
log(f"[done] {args.stage} in {time.time() - t0:.0f}s")
