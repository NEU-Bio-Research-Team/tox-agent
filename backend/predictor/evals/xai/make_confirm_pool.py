"""Test molecules that were in no earlier explainer sample: the pool a confirmation run may draw from.

Loop rule 1 (docs/plans/explainer-agents-loop-2026-12-28.md): development and confirmation never
share molecules, and the confirmation set is touched once per frozen method. This script builds the
pool by taking the frozen test split of an endpoint and removing

  * molecules with more than one component (salts),
  * the golden panel and the 150 exploratory molecules that chose the method (the same
    exclusion the 2026-12-27/28 confirmations used), and
  * every molecule that appears as a row in any ``*.rows.jsonl`` under ``--results-dir``
    (the confirmation samples already drawn, and any development rows).

Usage::

    python evals/xai/make_confirm_pool.py --endpoint herg  --results-dir evals/xai/token-results --out confirm_pool_herg.csv
    python evals/xai/make_confirm_pool.py --endpoint tox21 --results-dir evals/xai/token-results --out confirm_pool_tox21.csv

The output has one column, ``smiles``, in manifest order. Run the confirmation with
``explainer_search.py run --split-csv <that file> --n <its size>``; the run draws a seeded
shuffle of that pool, so with ``--n`` equal to the pool size every molecule is used once.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

HERE = Path(__file__).resolve().parent


def _load_tf():
    name = "token_faithfulness"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "token_faithfulness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def used_smiles(results_dir: Path) -> set[str]:
    """Every molecule that appears in a rows file under ``results_dir``."""
    used: set[str] = set()
    for path in sorted(results_dir.glob("*.rows.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                used.add(json.loads(line)["smiles"])
    return used


def pool_after_exclusions(test_smiles: Sequence[str], banned: Iterable[str], used: Iterable[str]) -> list[str]:
    """Single-component test molecules in manifest order, minus ``banned`` and ``used``; duplicates dropped."""
    drop = set(banned) | set(used)
    seen: set[str] = set()
    out = []
    for s in test_smiles:
        if "." in s or s in drop or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", choices=("herg", "tox21"), required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    tf = _load_tf()
    manifest = json.loads(tf.MANIFEST.read_text())
    panel = [e["canonical_smiles"] for e in json.loads(tf.GOLDEN_PANEL.read_text())["valid"]]
    herg_test = [e["canonical_smiles"] for e in manifest["datasets"]["herg"]["test"]]
    test = [e["canonical_smiles"] for e in manifest["datasets"][args.endpoint]["test"]]
    banned = set(tf.exploratory_sample(herg_test, panel)) | set(panel)
    used = used_smiles(Path(args.results_dir))
    pool = pool_after_exclusions(test, banned, used)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("smiles\n" + "".join(s + "\n" for s in pool))
    print(f"{args.endpoint}: test split {len(test)}, banned {len(banned)}, already used {len(used)}, "
          f"pool {len(pool)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
