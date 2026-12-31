# Build and cache features on the frozen splits (CPU, 2 worker processes).
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator as G
RDLogger.DisableLog("rdApp.*")
SPL = "/home/mluser/BRT-FDA/MinhQuang/smilesgnn/explainer-run/explainer-handoff-2026-12-28/backend/predictor/research/studies/smilesgnn-v3-cases-2026-12-27/data/splits/"
names = [n for n, _ in Descriptors.descList]
def feat(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    gen = G.GetMorganGenerator(radius=2, fpSize=2048)
    cnt = gen.GetCountFingerprintAsNumPy(m).astype(np.float32)
    bits = (cnt > 0)
    maccs = np.zeros(167, dtype=np.float32); DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), maccs)
    d = np.array([f(m) if True else 0 for _, f in Descriptors.descList], dtype=np.float64)
    can = Chem.MolToSmiles(m)
    return can, cnt, bits, maccs, d
if __name__ == "__main__":
    out = {}
    with Pool(6) as pool:
        for ep in ["herg", "tox21"]:
            for sp in ["train", "val", "test"]:
                df = pd.read_csv(f"{SPL}{ep}_{sp}.csv")
                res = pool.map(feat, df["smiles"].tolist(), chunksize=64)
                ok = [r is not None for r in res]
                print(ep, sp, len(df), "unparseable", ok.count(False), flush=True)
                keep = [r for r in res if r is not None]
                out[f"{ep}_{sp}_can"] = np.array([r[0] for r in keep])
                out[f"{ep}_{sp}_cnt"] = np.stack([r[1] for r in keep])
                out[f"{ep}_{sp}_maccs"] = np.stack([r[3] for r in keep])
                d = np.stack([r[4] for r in keep]); d[~np.isfinite(d)] = np.nan
                out[f"{ep}_{sp}_desc"] = d.astype(np.float32)
                out[f"{ep}_{sp}_ok"] = np.array(ok)
    np.savez_compressed("/home/mluser/BRT-FDA/MinhQuang/smilesgnn/checkpoint-eval-2026-12-28/out/feats.npz", **out)
    print("saved", flush=True)
