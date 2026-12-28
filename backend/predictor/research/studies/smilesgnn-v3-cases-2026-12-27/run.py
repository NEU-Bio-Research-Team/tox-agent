"""Run named cases over seeds. Example:

  python run.py --stage z_herg --datasets herg --cases e,base,Z1_s_d01 --seeds 0,1,2
  python run.py --stage a_cts5_f0 --datasets clintox --clintox_fold 0 --cases A_n,A_m,e --seeds 0,1,2
  python run.py --stage j_f0 --datasets herg,tox21,clintox --clintox_fold 0 --cases e,J_e_pcgrad --seeds 0,1,2

Appends one JSON line per (case, seed) to results/<stage>.jsonl (finished pairs are skipped on restart) and writes
validation and test probabilities to results/preds/<stage>/ (used by blend.py and analyze.py).
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from sgnn3 import core as C  # noqa: E402
from sgnn3.cases import CASES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True)
ap.add_argument("--datasets", required=True, help="herg | tox21 | clintox, comma separated (several = joint training with leakage guard)")
ap.add_argument("--cases", required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--clintox_fold", type=int, default=0, help="CTS5 test fold 0-4, or -1 for the paper's raw scaffold split")
ap.add_argument("--guard_against", default="", help="control: filter training rows against val/test of these datasets even for one dataset")
ap.add_argument("--max_epochs", type=int, default=None)
ap.add_argument("--debug_n", type=int, default=0, help="smoke tests only: keep the first N rows of every split")
ap.add_argument("--check_dead", type=int, default=1)
ap.add_argument("--ext_csv", default="", help="optional external test set with columns smiles,y (scored after removing molecules found in any train/val/test)")
ap.add_argument("--ext_col", type=int, default=0, help="target column of the external set: 0 hERG, 1-12 Tox21 task, 13 ClinTox")
args = ap.parse_args()

OUT = os.path.join(HERE, "results"); os.makedirs(f"{OUT}/preds/{args.stage}", exist_ok=True)
jl = f"{OUT}/{args.stage}.jsonl"
done = {(json.loads(l)["cfg"]["name"], json.loads(l)["seed"]) for l in open(jl)} if os.path.exists(jl) else set()
names = args.datasets.split(",")
cfgs = [CASES[c] for c in args.cases.split(",")]
need = "".join(sorted({ch for c in cfgs for ch in c.views if ch in "bc"}))
log = lambda *a: print(*a, flush=True)
t0 = time.time()
data = C.load_data(args.clintox_fold, tuple(set(names) | set(args.guard_against.split(",") if args.guard_against else [])))
if args.debug_n:
    data = {n: {sp: (v[0][: args.debug_n], v[1][: args.debug_n]) for sp, v in d.items()} for n, d in data.items()}
tok = C.build_tokenizer(); vocab = len(tok.token_to_id)
ext = C.load_ext(os.path.join(HERE, "embeddings", f"{cfgs[[('c' in c.views) for c in cfgs].index(True)].ext_name}.npz")) if "c" in need else None
against = args.guard_against.split(",") if args.guard_against else None
train, val, test, removed = C.setup_pools(data, names, tok, need, guard_against=against, ext=ext)
bank_dim = (C.BANK_FP_DIM + train.DESC.size(1)) if train.DESC is not None else 0
ext_dim = train.EXT.size(1) if train.EXT is not None else 0
log(f"[pools] train={train.n} (guard removed {removed}) val={val.n} test={test.n} vocab={vocab} need='{need}' | "
    + ", ".join(f"{n}: test {int((test.ds == n).sum())}" for n in names) + f" | {time.time() - t0:.0f}s | device {C.DEV}")

ext_pool = None
if args.ext_csv:
    import pandas as pd
    df = pd.read_csv(args.ext_csv)
    seen = {C.standardise(s) for n in data for sp in data[n] for s in data[n][sp][0]}
    keep = [i for i, s in enumerate(df.smiles) if C.standardise(s) not in seen]
    log(f"[ext] {len(df)} rows, {len(df) - len(keep)} removed because their standardised parent is in train/val/test")
    Y = np.full((len(keep), C.T_ALL), np.nan, np.float32); Y[:, args.ext_col] = df.y.values[keep]
    ext_pool = C.Pool([(df.smiles[i], Y[j], names[0]) for j, i in enumerate(keep)], tok, need, ext)
    if "b" in need:
        C.fit_desc_transform(train, ext_pool)

for cfg in cfgs:
    if cfg.pt_path:
        cfg = C.Cfg(**{**C.asdict(cfg), "pt_path": os.path.join(HERE, cfg.pt_path)})
    first = True
    for seed in map(int, args.seeds.split(",")):
        if (cfg.name, seed) in done:
            continue
        model, info = C.train_one(cfg, train, val, names, seed, vocab, bank_dim, ext_dim, args.max_epochs, check_dead=bool(args.check_dead) and first)
        first = False
        tta = cfg.tta if cfg.aug else 0
        Pv, Pt = C.predict(model, val, tta), C.predict(model, test, tta)
        te = C.pool_scores(test, Pt, names)
        rec = dict(stage=args.stage, fold=args.clintox_fold, cfg=C.asdict(cfg), datasets=names, seed=seed, test=te, val_scores=C.pool_scores(val, Pv, names),
                   train_n=train.n, removed_by_guard=removed, **info)
        if ext_pool is not None:
            rec["ext_auroc"] = C.auroc(ext_pool.Y.cpu().numpy()[:, args.ext_col], C.predict(model, ext_pool, tta)[:, args.ext_col])
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.savez_compressed(f"{OUT}/preds/{args.stage}/{cfg.name}_s{seed}.npz", Pv=Pv, Yv=val.Y.cpu().numpy(), dsv=val.ds, Pt=Pt, Yt=test.Y.cpu().numpy(), dst=test.ds)
        log(f"{cfg.name:14s} seed={seed} ep={info['best_epoch']:2d}/{info['epochs_run']:2d} val={info['val']:.3f} test={ {k: round(v, 3) for k, v in te.items()} } "
            f"params={info['params']} {info['seconds']}s" + (f" DEAD={info['dead']}" if info["dead"] else ""))
        del model
        C.torch.cuda.empty_cache()
log(f"[done] {args.stage} in {time.time() - t0:.0f}s")
