"""Train-only, CPU-only audit of additive graph/descriptor kernels after v9.

Run from the workspace parent: see README.md. All output CSVs are aggregates.
The only input to a kernel fit that depends on evaluation labels is the fixed
historical fold allocation. Neither a hyperparameter nor a blend is optimized.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from scipy.sparse.csgraph import shortest_path
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WS = HERE.parent
V3 = WS / "v3-cases-run/smilesgnn-v3-cases"
V8 = WS / "smilesgnn-v8"
V9 = WS / "smilesgnn-v9-study"
sys.path[:0] = [str(V8), str(V9)]
import report as v8
from structure_probe import graph_arrays, encode, signature

PILOTS = {"L9": ("ae1f437dd65f8207", "v9_L"),
          "MC9": ("f5cc202abce64832", "v9_M_C")}
ARMS = {"A8": "dist_A_hard", "C8": "dist_C_hard", "KD8": "dist_C_ens", "RF": "RF"}
PAIRS = [
    ("GPD", "GP2"), ("GPD", "GP3"), ("GPD_raw", "GP3"), ("GPD", "GPD_raw"),
    ("GPD", "KD8"), ("GPD", "L9"), ("GPD", "MC9"),
    ("KD8_delta", "KD8"), ("KD8_delta", "KD8_GPD"), ("KD8_GPD", "KD8"),
    ("KD8_GPD", "KD8_RF"), ("KD8_GPD", "RF_AC"), ("GPD_C_RF", "RF_AC"),
    ("GPD_Nctx", "GPD4"), ("GPD_Nctx", "GPD_Natom"), ("GPD_Nctx", "GPD"),
    ("A8_resid", "A8"), ("A8_resid", "A8_GPD"), ("A8_resid", "RF_AC"),
    ("GPD", "C8"), ("wGPD_C", "RF_C"), ("wGPD_C", "RF_comp"),
]


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def inputs(ds):
    """Check row identity and keep labels only from the specified train CSV."""
    meta = v8.meta()
    path = V3 / "data/splits" / f"{ds}_train.csv"
    df = pd.read_csv(path)
    y = df.iloc[:, 1:].to_numpy(float)
    np.testing.assert_array_equal(y, meta[ds + "_y"])
    for part in ("p2", "p3"):
        base = V8 / "inputs"
        s = json.loads((base / f"partition{part[1]}_protocol.json").read_text())
        fpath = base / f"partition{part[1]}_folds.csv"
        assert sha(path) == s["datasets"][ds]["train_sha"] and sha(fpath) == s["folds_sha"]
        splits = pd.read_csv(fpath)
        splits = splits[splits.dataset == ds]
        np.testing.assert_array_equal(splits.row, np.arange(len(df)))
        np.testing.assert_array_equal(splits.fold, meta[ds + "_" + part])
    loc = V3 / "analysis"
    tags = pd.read_csv(loc / "mols.csv", usecols=["dataset", "split"])
    rows = tags.index[(tags.dataset == ds) & (tags.split == "train")].to_numpy()
    keep = set(rows + 1)
    smiles = pd.read_csv(loc / "mols.csv", usecols=["smiles", "parent", "scaffold_generic"],
                         skiprows=lambda i: i != 0 and i not in keep)
    np.testing.assert_array_equal(df.smiles, smiles.smiles)
    groups = smiles.scaffold_generic.fillna("__acyclic__").to_numpy()
    parents = smiles.parent.fillna(smiles.smiles).to_numpy()
    np.testing.assert_array_equal(groups, meta[ds + "_group"])
    with np.load(loc / "features_cache.npz", allow_pickle=False) as z:
        idx = pd.Index(z["idx"]).get_indexer(rows)
        ok = idx >= 0
        np.testing.assert_array_equal(ok, smiles.parent.notna())
        desc = np.full((len(df), 217), np.nan)
        desc[ok] = z["desc"][idx[ok]]
    raw = None
    if ds == "herg":
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.warning")
        with np.load(WS / "checkpoint-eval-2026-12-28/out/feats.npz", allow_pickle=False) as z:
            assert z["herg_train_ok"].all()
            canon = [Chem.MolToSmiles(Chem.MolFromSmiles(x)) for x in df.smiles]
            np.testing.assert_array_equal(canon, z["herg_train_can"])
            raw = z["herg_train_desc"].astype(float)
        assert raw.shape == desc.shape
    assert set(y[np.isfinite(y)]) == {0, 1}
    print(ds, "n", len(y), "positive", int(np.nansum(y)), "groups", len(np.unique(groups)),
          "missing descriptor rows", (~ok).sum(), flush=True)
    return y, groups, parents, desc, raw


def counts(row, col, n):
    # Coordinates encode exact tuple equality, not a vocabulary fit on labels.
    # Retain self-norms of features novel to a held-out graph.
    col = np.asarray(col, dtype=np.int32)
    x = sparse.csr_matrix((np.ones(len(col)), (row, col)), shape=(n, col.max(initial=0) + 1))
    x.sum_duplicates()
    x.data = np.log1p(x.data)
    return x


def tanimoto(x, block=384):
    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    out = np.empty((x.shape[0], x.shape[0]), dtype=np.float64)
    xt = x.T.tocsr()
    for i in range(0, len(out), block):
        sl = slice(i, i + block)
        dot = (x[sl] @ xt).toarray()
        den = norm[sl, None] + norm[None, :] - dot
        out[sl] = np.divide(dot, den, out=np.zeros_like(dot), where=den > 0)
    np.testing.assert_allclose(np.diag(out), (norm > 0).astype(float), atol=1e-9)
    return out


def graph_kernels(ds):
    n, x, adj, _ = graph_arrays(ds)
    row = np.repeat(np.arange(len(n)), n)
    colors = encode(map(tuple, x.tolist()))
    blocks = [counts(row, colors, len(n))]
    for _depth in (1, 2):
        colors = encode(signature(i, nb, colors, "paired") for i, nb in enumerate(adj))
        blocks.append(counts(row, colors, len(n)))
    g = tanimoto(sparse.hstack(blocks, format="csr"))
    atom = np.asarray(encode(map(tuple, x[:, [0, 2, 3, 4, 5, 6, 7]].tolist())), dtype=np.int64)
    base = atom.max() + 1
    pieces, sizes, start = [], [], 0
    for m in n:
        end = start + m
        edges = np.zeros((m, m), dtype=np.float64)
        for i, nb in enumerate(adj[start:end]):
            for j, _ in nb:
                assert start <= j < end
                edges[i, j-start] = 1.0
        d = shortest_path(edges, method="FW", directed=False, unweighted=True)
        i, j = np.where(np.triu(np.isfinite(d), k=1))
        a, b = atom[start+i], atom[start+j]
        key = (np.minimum(a, b) * base + np.maximum(a, b)) * 21 + np.minimum(20, d[i, j]).astype(np.int64)
        pieces.append(key)
        sizes.append(len(i))
        start = end
    _, pairs = np.unique(np.concatenate(pieces), return_inverse=True)
    p = tanimoto(counts(np.repeat(np.arange(len(n)), sizes), pairs, len(n)))
    return g + p


def midrank(x, train):
    """Mid empirical CDF including tied values, using only train."""
    out = np.full(x.shape, 0.5, dtype=float)
    for j, column in enumerate(x.T):
        ref = column[train]
        ref = np.sort(ref[np.isfinite(ref)])
        if not len(ref):
            continue
        ok = np.isfinite(column)
        test = column[ok]
        out[ok, j] = (np.searchsorted(ref, test, side="left") +
                      np.searchsorted(ref, test, side="right")) / (2 * len(ref))
    return out


def rbf(x, train):
    r = midrank(x, train)
    den = 2 * r[train].var(0).sum()
    if den <= 0:
        raise ValueError("Degenerate descriptor channel")
    sq = np.einsum("ij,ij->i", r, r)
    k = r @ r.T
    k *= -2
    k += sq[:, None]
    k += sq[None, :]
    np.maximum(k, 0, out=k)
    k /= -den
    return np.exp(k, out=k)


def ridge(k, train, hold, y, reg, *, offset=None, balanced=False):
    """Dual solve for the SUM of kernels, diagonal reg instead of lambda on the mean.

    Optional second RHS uses an OOF estimate of the mean on train, an outer
    prediction on hold. Mask missing targets per task before forming the fit.
    """
    if offset is not None:
        assert not balanced and np.isfinite(offset).all() and offset.shape == y.shape
    out = np.empty((len(hold), y.shape[1], 1 + int(offset is not None)))
    for j, lab in enumerate(y.T):
        rows = train[np.isfinite(lab[train])]
        target = lab[rows]
        assert np.unique(target).size == 2
        w = np.ones(len(rows))
        if balanced:
            w[target == 1] = np.sqrt((target == 0).sum() / (target == 1).sum())
            w /= w.mean()
        mu = np.average(target, weights=w)
        rhs = (target - mu)[:, None]
        if offset is not None:
            rhs = np.column_stack((rhs, target - offset[rows, j]))
        gram = k[np.ix_(rows, rows)].T
        gram[np.diag_indices_from(gram)] += reg / w
        cf = linalg.cho_factor(gram, lower=True, check_finite=False, overwrite_a=True)
        coef = linalg.cho_solve(cf, rhs, check_finite=False)
        out[:, j] = k[np.ix_(hold, rows)] @ coef
        out[:, j, 0] += mu
        if offset is not None:
            out[:, j, 1] += offset[hold, j]
        del gram, cf
    assert np.isfinite(out).all()
    return out[:, :, 0] if offset is None else (out[:, :, 0], out[:, :, 1])


def frozen(ds, y):
    """One canonical view of the same frozen network for both channels."""
    from frozen_probe import encoder, Pool, readout, tokens_for
    import torch
    net = encoder()
    pool = Pool(ds + "_train")
    np.testing.assert_array_equal(y, pool.y.numpy())
    parts = {"Nctx": [], "Natom": []}
    with torch.inference_mode():
        for rows in torch.arange(len(y)).split(128):
            b = pool.batch(rows)
            g = net.graph(b)
            ids, pos, ring = tokens_for(b, torch.zeros_like(rows))
            c = net.seq(ids, pos, ring)[0]
            a = net.seq.emb(ids.gather(1, pos))
            for name, s in (("Natom", a), ("Nctx", c)):
                parts[name].append(readout(torch.cat([g, s, g*s], -1), b["valid"]).numpy())
    ans = {k: np.vstack(v).astype(float) for k, v in parts.items()}
    assert all(mat.shape == (len(y), 576) and np.isfinite(mat).all() for mat in ans.values())
    return ans


def mean_oof(part, fold, tr, ev, group, parent, a8):
    """Use only A8 teachers trained within this very outer train."""
    root = V8 / "runs" / part / "teachers"
    base = np.full((len(group), 1), np.nan)
    used = []
    for k in range(4):
        with np.load(root / f"rf_herg_f{fold}_k{k}.npz") as z:
            row, fit = z["row"], z["train"]
        np.testing.assert_array_equal(np.sort(np.r_[row, fit]), tr)
        assert not set(group[row]) & set(group[fit])
        assert not set(parent[row]) & set(parent[fit])
        preds = []
        for seed in range(3):
            with np.load(root / f"A_herg_f{fold}_k{k}_s{seed}.npz") as z:
                np.testing.assert_array_equal(z["row"], row)
                preds.append(z["p"])
        base[row] = np.mean(preds, 0)
        used.extend(row)
    np.testing.assert_array_equal(np.sort(used), tr)
    assert np.isnan(base[ev]).all()
    base[ev] = a8
    assert np.isfinite(base).all()
    return base


def models(ds, part, f, cache, tr, ev, y, group, parent, gp, d, raw, reps):
    out = {}
    for alias, arm in ARMS.items():
        rows, pred, seeds = cache.arm(ds, arm, f)
        np.testing.assert_array_equal(rows, ev)
        assert seeds == (1 if arm == "RF" else 3)
        out[alias] = pred
    if part == "p2":
        for alias, (folder, arm) in PILOTS.items():
            rows, pred, seeds = v8.load_arm(V9 / "pilot" / folder, ds, arm, f)
            np.testing.assert_array_equal(rows, ev)
            assert seeds == 3
            out[alias] = pred
    a, c, kd, rf = (out[key] for key in ("A8", "C8", "KD8", "RF"))
    out["RF_C"] = (rf + c)/2
    full = rbf(d, tr)
    full += gp
    if ds == "herg":
        base = mean_oof(part, f, tr, ev, group, parent, a)
        fullpred, offset = ridge(full, tr, ev, y, 3, offset=base)
        out["GPD"], out["A8_resid"] = fullpred, offset
        out["GP2"] = ridge(gp, tr, ev, y, 2)
        out["GP3"] = ridge(gp, tr, ev, y, 3)
        out["GPD_raw"] = ridge(gp + rbf(raw, tr), tr, ev, y, 3)
        out["KD8_delta"] = kd + (fullpred - out["GP3"])
        out["KD8_GPD"] = (kd + fullpred)/2
        out["A8_GPD"] = (a + fullpred)/2
        out["KD8_RF"] = (kd + rf)/2
        out["RF_AC"] = 0.5*rf + 0.25*a + 0.25*c
        out["GPD_C_RF"] = (fullpred + c + rf)/3
        if reps:
            out["GPD4"] = ridge(full, tr, ev, y, 4)
            for key, x in reps.items():
                out["GPD_" + key] = ridge(full + rbf(x, tr), tr, ev, y, 4)
    else:
        out["GPD"] = ridge(full, tr, ev, y, 3)
        out["wGPD"] = ridge(full, tr, ev, y, 3, balanced=True)
        out["wGPD_C"] = (out["wGPD"] + c)/2
        for alias, arm in (("comp", "ft_joint_comp_TRcnn"), ("half", "ft_joint_half_TRcnn")):
            rows, pred, seeds = cache.arm(ds, arm, f)
            assert seeds == 3
            np.testing.assert_array_equal(rows, ev)
            out[alias] = pred
            out["RF_" + alias] = (rf + pred)/2
    assert all(z.shape == y[ev].shape and np.isfinite(z).all() for z in out.values())
    return out


def run(ds, args):
    t = time.monotonic()
    y, group, parent, d, raw = inputs(ds)
    gp = graph_kernels(ds)
    assert len(gp) == len(y)
    print(ds, "graph kernels ready", round(time.monotonic()-t, 1), flush=True)
    reps = {} if args.skip_frozen or ds != "herg" else frozen(ds, y)
    audit, summary, comparisons, seeds = [], [], [], []
    for part in ("p2", "p3"):
        cache = v8.Cache(V8 / "runs" / part / "pred", part)
        fold = v8.meta()[ds + "_" + part]
        stats, bootstrap = {}, {}
        for f in range(v8.NFOLDS[ds]):
            tr, ev = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            assert not set(group[tr]) & set(group[ev]) and not set(parent[tr]) & set(parent[ev])
            pred = models(ds, part, f, cache, tr, ev, y, group, parent, gp, d, raw, reps)
            if ds == "herg":
                for seed in range(3):
                    _, kd = cache.with_seed(seed).spec(ds, "dist_C_ens", f)
                    for name, z in {"KD8": kd, "KD8_delta": kd+(pred["GPD"]-pred["GP3"]),
                                    "KD8_GPD": (kd+pred["GPD"])/2, "KD8_RF": (kd+pred["RF"])/2}.items():
                        m = v8.task_metrics(y[ev], z).mean(0)
                        seeds.append(dict(part=part, fold=f, seed=seed, model=name, auroc=m[0], ap=m[1]))
            boot_names = {m for a, b in PAIRS if a in pred and b in pred for m in (a, b)}
            weights = v8.scaffold_weights(group[ev], args.draws, 2718+f)
            for name, p in pred.items():
                m = v8.task_metrics(y[ev], p).mean(0)
                stats.setdefault(name, []).append(m[:2])
                audit.append(dict(dataset=ds, part=part, fold=f, n_train=len(tr), n_hold=len(ev),
                                  groups_hold=len(np.unique(group[ev])), model=name, auroc=m[0],
                                  ap=m[1], outside_01=int(((p < 0) | (p > 1)).sum())))
                if name in boot_names:
                    b = v8.weighted_auc(y[ev], p, weights).mean(0)
                    bootstrap.setdefault(name, []).append(b)
            print(ds, part, f, "GPD", round(stats["GPD"][-1][0], 6), "KD8", round(stats["KD8"][-1][0], 6),
                  "s", round(time.monotonic()-t, 1), flush=True)
        for name, values in stats.items():
            auc, ap = np.mean(values, 0)
            summary.append(dict(dataset=ds, part=part, model=name, auroc=auc, ap=ap))
        for a, b in PAIRS:
            if a not in stats or b not in stats:
                continue
            delta = np.subtract(stats[a], stats[b])
            diffs = np.subtract(bootstrap[a], bootstrap[b]).mean(0)
            good = diffs[np.isfinite(diffs)]
            low, high = np.quantile(good, [0.025, 0.975])
            comparisons.append(dict(dataset=ds, part=part, contrast=a+" - "+b,
                                    delta_auroc=delta[:, 0].mean(), delta_ap=delta[:, 1].mean(),
                                    fold_wins=int((delta[:, 0] > 0).sum()), folds=len(delta),
                                    ci_low=low, ci_high=high, valid_draws=len(good), draws=args.draws))
        print(pd.DataFrame(comparisons).query("part == @part").round(6).to_string(index=False), flush=True)
    for label, values in (("folds", audit), ("scores", summary), ("contrasts", comparisons), ("seeds", seeds)):
        if values:
            pd.DataFrame(values).to_csv(args.out / f"{ds}_{label}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks with -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", nargs="+", choices=["herg", "tox21"], default=["herg"])
    p.add_argument("--draws", type=int, default=4000)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--skip-frozen", action="store_true")
    p.add_argument("--out", type=Path, default=HERE / "tables")
    args = p.parse_args()
    if args.draws < 100 or not (1 <= args.threads <= 8):
        p.error("Use at least 100 draws, 1-8 CPU threads")
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=args.threads):
        for ds in args.dataset:
            run(ds, args)
