import json, sys, numpy as np, collections
r = json.load(open(sys.argv[1])); g = collections.defaultdict(list)
for x in r: g[x["variant"]].append(x)
print(f"{'variant':12s} seeds params   test AUROC mean±sd   per-seed AUROC                 test AUPRC mean   val AUROC  best_ep  s/run")
for v, xs in g.items():
    a = np.array([x["test_auroc"] for x in xs]); p = np.array([x["test_auprc"] for x in xs])
    print(f"{v:12s} {len(xs):3d}  {xs[0]['params']:7d}  {a.mean():.3f} ± {a.std(ddof=1) if len(a)>1 else 0:.3f}     {' '.join(f'{t:.3f}' for t in a):28s} {p.mean():.3f}           {np.mean([x['val_auroc'] for x in xs]):.3f}     {np.mean([x['best_epoch'] for x in xs]):.0f}      {np.mean([x['seconds'] for x in xs]):.0f}")
print("test n =", r[0]["test_n"], "positives =", r[0]["test_pos"])
