"""How much of a molecule the token-level explainer can address, and what the old benchmark could see.

Two facts the explainer write-up depends on, measured rather than remembered:

* A character-level SMILES token owns an atom, not a bond. A bond between two
  neighbouring atoms in a chain has no symbol, so it has no token; only an
  explicit bond symbol (``= # : - / \\ $``) or a ring-closure digit does. The
  share of bonds with no token of their own is therefore a property of SMILES,
  and a bond-level score for those bonds can only be derived from the atoms on
  either side. This script counts them on the golden panel.
* The deletion benchmark (``benchmark.py``) can only delete atoms whose removal
  leaves one sanitisable molecule. This script counts how much of the panel
  that covers (atoms, aromatic atoms, ring atoms).

It also holds the two small statistics used to read the benchmark's published
15/34 and 14/35 faithfulness result: a Wilson interval, and the smallest true win
rate 34 molecules could detect.

Usage (from backend/predictor)::

    PYTHONPATH=src MODELS_ROOT=<weights> python evals/xai/token_coverage.py \\
        --out evals/xai/token-results/token-coverage-20261227.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
GOLDEN_PANEL = HERE.parents[0] / "benchmark" / "fixtures" / "golden_panel.json"


def coverage_counts(smiles: str, spans: Sequence[tuple[int, int]]) -> dict[str, int]:
    """Atoms, bonds, and how many bonds have a token of their own, for one SMILES.

    ``spans`` are the character spans of the real (non-special) tokens.
    """
    from rdkit import Chem

    from toxpred.scientific.featurization.token_structure_align import align_tokens_to_structure

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    alignment = align_tokens_to_structure(smiles, list(spans))
    return {
        "atoms": mol.GetNumAtoms(),
        "bonds": mol.GetNumBonds(),
        "tokens": len(spans),
        "multichar_tokens": sum(1 for s, e in spans if e - s > 1),
        "tokens_over_several_atoms": sum(1 for owned in alignment.atoms.token_atoms if len(owned) > 1),
        "bonds_with_own_token": sum(1 for b in alignment.bonds if b.spans),
        "aromatic_atoms": sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()),
        "ring_atoms": sum(1 for a in mol.GetAtoms() if a.IsInRing()),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - radius) / denom, (centre + radius) / denom


def detectable_win_rate(n: int, z_alpha: float = 1.645, z_beta: float = 0.84) -> float:
    """Smallest true win rate a one-sided sign test on n molecules separates from 0.5.

    Normal approximation, alpha = 0.05 one-sided, power 80%. Anything lower
    would usually read as "no better than random" whether or not it is real.
    """
    return 0.5 + (z_alpha * 0.5 + z_beta * 0.5) / math.sqrt(n)


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("xai_benchmark", HERE / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["xai_benchmark"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="write the numbers as JSON")
    args = parser.parse_args(argv)

    from rdkit import Chem

    from toxpred.scientific.bootstrap import build_registry

    registry = build_registry(device="cpu")
    tokenizer = registry.resolve(capability="herg")._tokenizer
    benchmark = _load_benchmark()
    panel = json.loads(GOLDEN_PANEL.read_text())["valid"]

    totals = {k: 0 for k in ("atoms", "bonds", "tokens", "multichar_tokens", "tokens_over_several_atoms",
                             "bonds_with_own_token", "aromatic_atoms", "ring_atoms",
                             "deletable", "deletable_aromatic", "deletable_ring")}
    fractions = []
    for entry in panel:
        smiles = entry["canonical_smiles"]
        enc = tokenizer([smiles], return_offsets_mapping=True)
        spans = [tuple(o) for o in enc["offset_mapping"][0] if o[1] > o[0]]
        counts = coverage_counts(smiles, spans)
        mol = Chem.MolFromSmiles(smiles)
        deletable = benchmark._deletable(smiles)
        for key, value in counts.items():
            totals[key] += value
        totals["deletable"] += len(deletable)
        totals["deletable_aromatic"] += sum(1 for i in deletable if mol.GetAtomWithIdx(i).GetIsAromatic())
        totals["deletable_ring"] += sum(1 for i in deletable if mol.GetAtomWithIdx(i).IsInRing())
        fractions.append(len(deletable) / counts["atoms"])

    t = totals
    pct = lambda a, b: 100.0 * a / b  # noqa: E731
    report = {
        "molecules": len(panel),
        "totals": totals,
        "bonds_without_own_token": t["bonds"] - t["bonds_with_own_token"],
        "bonds_without_own_token_pct": round(pct(t["bonds"] - t["bonds_with_own_token"], t["bonds"]), 1),
        "deletable_atoms_pct": round(pct(t["deletable"], t["atoms"]), 1),
        "aromatic_atoms_pct": round(pct(t["aromatic_atoms"], t["atoms"]), 1),
        "deletable_fraction_per_molecule": {
            "median": statistics.median(fractions), "min": min(fractions), "max": max(fractions)},
        "published_faithfulness": {},
        "detectable_win_rate_n34": round(detectable_win_rate(34), 3),
    }
    for name, k, n in (("hERG", 15, 34), ("Tox21 NR-AR", 14, 35)):
        lo, hi = wilson_interval(k, n)
        report["published_faithfulness"][name] = {"wins": k, "n": n, "win_rate": round(k / n, 3),
                                                  "wilson95": [round(lo, 3), round(hi, 3)]}
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
