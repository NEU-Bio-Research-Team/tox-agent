"""Compare methods across rows files, molecule by molecule, under the rules of the loop plan.

The rows files come from ``explainer_search.py run``. A method may sit in a different file from the
one it is compared with (for example Integrated Gradients in round 1 and Expected Gradients in round
2); the molecules are matched by SMILES. Two things are handled so the reading cannot be done wrongly
by eye:

* **Circular columns are not read.** ``rho_mask`` is the agreement with mask occlusion, so it says
  nothing about a method that is, or contains, mask occlusion, window occlusion or KernelSHAP (all
  replace tokens by ``<mask>``); likewise ``rho_attn`` for attention-drop occlusion. Such cells print
  as ``circular``.
* **D across files is not paired.** D uses random-token draws; before the ``--stable-draws`` flag the
  draws changed with the method list, so D from two different runs is not comparable. D is shown only
  for two methods taken from the same file, or from files that both used stable draws on the same sample
  (same n, seed and split). ``D_mask``
  uses no draws and is comparable across files. ``D`` is also marked ``aligned`` when one side is an
  Expected Gradients variant (random-token baselines, the same perturbation D uses) and the other is
  not: that margin must be confirmed on a column that is not aligned (rule of 2026-12-28).

Usage::

    python evals/xai/read_rounds.py --target herg \\
        --rows token-results/dev-round1-herg.rows.jsonl token-results/dev-round2-herg.rows.jsonl \\
        --pairs eg256:ig32 eg128:ig32 occ_avg:occ_mask occ_eg:occ_mask
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def uses(name: str) -> set[str]:
    """Which occlusion references the method is built from: a subset of {'mask', 'attn'}."""
    es = _load("explainer_search")
    if name in es.BLENDS:
        out: set[str] = set()
        for part in es.BLENDS[name]:
            out |= uses(part)
        return out
    if name == "occ_mask" or name == "kshap_mask" or es.window_size(name) is not None:
        return {"mask"}
    parsed = es.parse_parametric(name)
    if parsed is not None and parsed[0] == "kshap":
        return {"mask"}
    if name == "occ_attn":
        return {"attn"}
    return set()


def d_aligned(name: str) -> bool:
    """True for Expected Gradients variants (token-swap baselines, as D uses) and blends that contain one.

    ``eg_perm`` swaps in the molecule's own tokens rather than the pool D draws from, but it is still a
    token swap, so it is treated the same way (it only asks for confirmation on another column).
    """
    es = _load("explainer_search")
    if name in es.BLENDS:
        return any(d_aligned(p) for p in es.BLENDS[name])
    parsed = es.parse_parametric(name)
    return bool(parsed and parsed[0] in ("eg", "eg_perm"))


def load_index(paths: Sequence[str], target: str) -> dict[str, dict[str, tuple[Mapping[str, float], int]]]:
    """smiles -> method -> (metrics, file index); the first file that has a method wins."""
    index: dict[str, dict[str, tuple[Mapping[str, float], int]]] = {}
    for fi, path in enumerate(paths):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["target"] != target:
                continue
            slot = index.setdefault(row["smiles"], {})
            for m, metrics in row["methods"].items():
                slot.setdefault(m, (metrics, fi))
    return index


def _stable_key(path: str):
    """(n, seed, split) of a run that used stable draws, else None. Draws are comparable only for the same sample."""
    meta = Path(path).with_suffix(".meta.json")
    try:
        m = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    return (m.get("n"), m.get("seed"), m.get("split_csv")) if m.get("stable_draws") else None


def compare(index, a: str, b: str, *, paths: Sequence[str] = (), n_boot: int = 3000) -> dict[str, Any]:
    """Paired differences a minus b over the molecules that have both, column by column."""
    tf = _load("token_faithfulness")
    mols = [s for s, ms in index.items() if a in ms and b in ms]
    out: dict[str, Any] = {"a": a, "b": b, "n": len(mols), "columns": {}}
    if len(mols) < 5:
        return out
    same_file = {s: index[s][a][1] == index[s][b][1] for s in mols}
    keys = [_stable_key(paths[index[mols[0]][m][1]]) for m in (a, b)] if paths else [None, None]
    stable_both = keys[0] is not None and keys[0] == keys[1]
    for col in ("D", "D_mask", "rho_mask", "rho_attn"):
        have = [s for s in mols if col in index[s][a][0] and col in index[s][b][0]]
        if len(have) < 5:
            continue
        note = ""
        if col == "rho_mask" and ("mask" in uses(a) or "mask" in uses(b)):
            out["columns"][col] = {"circular": True}
            continue
        if col == "rho_attn" and ("attn" in uses(a) or "attn" in uses(b)):
            out["columns"][col] = {"circular": True}
            continue
        if col == "D" and not (all(same_file[s] for s in have) or stable_both):
            out["columns"][col] = {"unpaired": True}
            continue
        if col == "D" and d_aligned(a) != d_aligned(b):
            note = "aligned"
        diff = tf.paired_bootstrap_diff([index[s][a][0][col] for s in have], [index[s][b][0][col] for s in have],
                                        n_boot=n_boot)
        out["columns"][col] = {"diff": diff, "n": len(have), "note": note}
    return out


def format_comparison(c: Mapping[str, Any]) -> str:
    lines = [f"{c['a']} minus {c['b']}  (n = {c['n']})"]
    if not c["columns"]:
        lines.append("   too few shared molecules")
    for col, v in c["columns"].items():
        if v.get("circular"):
            cell = "circular (not read)"
        elif v.get("unpaired"):
            cell = "not paired on the random-token draws (not read)"
        else:
            d = v["diff"]
            cell = f"{d['mean']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f})" + (
                "  [aligned with D: confirm on a column that is not]" if v["note"] else "")
        lines.append(f"   {col:9s} {cell}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--target", required=True, help="herg or tox21:NR-AR etc.")
    ap.add_argument("--pairs", nargs="+", required=True, help="a:b, meaning a minus b")
    ap.add_argument("--boot", type=int, default=3000)
    args = ap.parse_args(argv)
    index = load_index(args.rows, args.target)
    print(f"target {args.target}: {len(index)} molecules in {len(args.rows)} file(s)")
    for pair in args.pairs:
        a, b = pair.split(":")
        print(format_comparison(compare(index, a, b, paths=args.rows, n_boot=args.boot)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
