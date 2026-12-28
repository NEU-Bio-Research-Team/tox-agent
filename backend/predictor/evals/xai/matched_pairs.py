"""A chemistry check for attributions that does not use the model: matched molecular pairs with opposite labels.

Two molecules that share everything except one small substituent, and have opposite
experimental labels, say something about where the activity difference lives: it lives in the
substituent that changed. If the active member of the pair is explained, the atoms of its
changed substituent should carry more of the *positive* evidence than the rest of the
molecule, and in the inactive member they should carry more of the *negative* evidence.

This is a weak and one-sided ground truth, and it is stated that way on purpose:

* only substituents attached by an acyclic single bond are considered (the classical
  single-cut pair); ring changes are not;
* a model can be right about the label for the wrong reason, or wrong about it. Scores are
  therefore reported for all pairs and for pairs the model ranked in the right order;
* the label difference is experimental, but nothing proves the changed substituent is the
  only cause (activity cliffs have context effects).

Per molecule the score is ``sign * (mean attribution on the changed atoms - mean on the rest) / sd``
with ``sign = +1`` for the active member and ``-1`` for the inactive one, and the sd taken over all
atoms of the molecule, so that molecules and methods are comparable. Zero means no localisation.
It also reports the probability that a changed atom outranks an unchanged one (an AUC, 0.5 = chance,
flipped for the inactive member).

Atom scores are made from token scores exactly as ``application/explain.py`` does it for the product:
a token's signed contribution is shared equally among the atoms and bonds it touches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

MAX_VARIABLE_ATOMS = 8
MIN_CONTEXT_ATOMS = 10


@dataclass(frozen=True)
class Cut:
    context_key: str
    variable_smiles: str
    variable_atoms: frozenset[int]
    context_atoms: frozenset[int]


def single_cuts(mol, *, max_variable: int = MAX_VARIABLE_ATOMS, min_context: int = MIN_CONTEXT_ATOMS) -> list[Cut]:
    """Every acyclic single bond whose smaller side is a small substituent, as a (context, variable) split.

    Atom indices are those of ``mol``. The variable side is the smaller one; ties are skipped.
    """
    from rdkit import Chem

    n = mol.GetNumAtoms()
    cuts: list[Cut] = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        frag = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(0, 0)])
        pieces = Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False)
        if len(pieces) != 2:
            continue
        real = [frozenset(i for i in piece if i < n) for piece in pieces]
        if len(real[0]) == len(real[1]):
            continue
        v, c = (0, 1) if len(real[0]) < len(real[1]) else (1, 0)
        if len(real[v]) > max_variable or len(real[c]) < min_context:
            continue
        cuts.append(Cut(
            context_key=Chem.MolFragmentToSmiles(frag, atomsToUse=list(pieces[c]), canonical=True),
            variable_smiles=Chem.MolFragmentToSmiles(frag, atomsToUse=list(pieces[v]), canonical=True),
            variable_atoms=real[v], context_atoms=real[c],
        ))
    return cuts


@dataclass(frozen=True)
class Pair:
    first: str                      # canonical SMILES of the first molecule
    second: str
    context_key: str
    first_variable: frozenset[int]
    first_context: frozenset[int]
    second_variable: frozenset[int]
    second_context: frozenset[int]
    first_variable_smiles: str
    second_variable_smiles: str


def mine_pairs(canonical_smiles: Iterable[str], *, max_variable: int = MAX_VARIABLE_ATOMS,
               min_context: int = MIN_CONTEXT_ATOMS) -> list[Pair]:
    """Matched pairs among the molecules: same context, different substituent, different molecule.

    Each molecule is parsed from its canonical SMILES, so atom indices match the indices the
    explainer's atom alignment uses. A molecule pair found through several cuts keeps the one with
    the fewest changed atoms.
    """
    from rdkit import Chem

    by_key: dict[str, list[tuple[str, Cut]]] = {}
    for smi in dict.fromkeys(canonical_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or "." in smi:
            continue
        for cut in single_cuts(mol, max_variable=max_variable, min_context=min_context):
            by_key.setdefault(cut.context_key, []).append((smi, cut))
    best: dict[tuple[str, str], Pair] = {}
    for key, members in by_key.items():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                (sa, ca), (sb, cb) = members[i], members[j]
                if sa == sb or ca.variable_smiles == cb.variable_smiles:
                    continue
                a, b = sorted((sa, sb))
                first, second = ((sa, ca), (sb, cb)) if sa == a else ((sb, cb), (sa, ca))
                pair = Pair(a, b, key, first[1].variable_atoms, first[1].context_atoms,
                            second[1].variable_atoms, second[1].context_atoms,
                            first[1].variable_smiles, second[1].variable_smiles)
                size = len(pair.first_variable) + len(pair.second_variable)
                old = best.get((a, b))
                if old is None or size < len(old.first_variable) + len(old.second_variable):
                    best[(a, b)] = pair
    return list(best.values())


def opposite_label_pairs(pairs: Iterable[Pair], labels: Mapping[str, float]) -> list[tuple[Pair, str, str]]:
    """Pairs whose two labels are both known and different, as (pair, active_smiles, inactive_smiles)."""
    out = []
    for p in pairs:
        la, lb = labels.get(p.first), labels.get(p.second)
        if la is None or lb is None or np.isnan(la) or np.isnan(lb) or la == lb:
            continue
        out.append((p, p.first, p.second) if la > lb else (p, p.second, p.first))
    return out


def atom_scores(n_atoms: int, token_atoms: Sequence[Sequence[int]], token_bonds: Sequence[Sequence[int]],
                token_signed: Sequence[float]) -> np.ndarray:
    """Signed score per atom, using the product's rule: a token is shared equally among the atoms and bonds it touches."""
    scores = np.zeros(n_atoms)
    for atoms, bonds, value in zip(token_atoms, token_bonds, token_signed):
        targets = len(atoms) + len(bonds)
        if not targets:
            continue
        for a in atoms:
            scores[a] += value / targets
    return scores


def localisation(scores: np.ndarray, variable: Iterable[int], context: Iterable[int], sign: int) -> dict[str, float]:
    """Standardised difference and AUC of the changed atoms against the rest, oriented by ``sign``."""
    v, c = sorted(variable), sorted(context)
    sd = float(np.std(scores))
    if not v or not c or sd == 0:
        return {"z": float("nan"), "auc": float("nan")}
    z = sign * (float(scores[v].mean()) - float(scores[c].mean())) / sd
    wins = sum((x > y) + 0.5 * (x == y) for x in scores[v] for y in scores[c]) / (len(v) * len(c))
    return {"z": z, "auc": float(wins if sign > 0 else 1.0 - wins)}
