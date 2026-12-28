"""Write the frozen splits used by the v2 study to plain CSV so the bundle needs neither TDC nor DeepChem.

Run from this folder on the machine that has the repository:  python3 export_splits.py <out_dir>
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/minhquang/tox-agent/backend/predictor/research/studies/smilesgnn-v2-2026-12-27")
import v2lib as L

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def dump(name, split, smiles, Y, cols):
    df = pd.DataFrame({"smiles": smiles}); 
    for c, j in cols.items(): df[c] = Y[:, j]
    df.to_csv(f"{out}/{name}_{split}.csv", index=False)
    return len(df)
n = {}
h = L.load_herg()
for s in ("train", "val", "test"): n[f"herg_{s}"] = dump("herg", s, h[s][0], h[s][1], {"y": 0})
t = L.load_tox21()
for s in ("train", "val", "test"): n[f"tox21_{s}"] = dump("tox21", s, t[s][0], t[s][1], {k: 1 + i for i, k in enumerate(L.TOX21)})
c = L.load_clintox(False, lambda *a: None)
for s in ("train", "val", "test"): n[f"clintox_paper_{s}"] = dump("clintox_paper", s, c[s][0], c[s][1], {"y": 13})
for f in range(5):
    d = L.load_clintox_cv(f, 5, lambda *a: None)
    for s in ("train", "val", "test"): n[f"clintox_cts5_f{f}_{s}"] = dump(f"clintox_cts5_f{f}", s, d[s][0], d[s][1], {"y": 13})
json.dump(n, open(f"{out}/_row_counts.json", "w"), indent=1)
print(json.dumps(n))
