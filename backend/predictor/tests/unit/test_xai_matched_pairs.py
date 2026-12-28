"""Matched molecular pairs and the localisation score. Needs RDKit, not the model."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rdkit")

MODULE = Path(__file__).resolve().parents[2] / "evals" / "xai" / "matched_pairs.py"

TOLYL = "Cc1ccc(-c2ccccc2)cc1"
CHLORO = "Clc1ccc(-c2ccccc2)cc1"
METHOXY = "COc1ccc(-c2ccccc2)cc1"


@pytest.fixture(scope="module")
def mp():
    spec = importlib.util.spec_from_file_location("matched_pairs_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_a_substituent_on_a_biphenyl_is_a_single_cut_and_a_ring_bond_is_not(mp):
    from rdkit import Chem
    cuts = mp.single_cuts(Chem.MolFromSmiles(TOLYL))
    variable_sizes = sorted(len(c.variable_atoms) for c in cuts)
    assert variable_sizes == [1]                     # the methyl; the ring bonds and the biaryl cut do not qualify
    assert next(iter(cuts[0].variable_atoms)) == 0   # atom 0 is the methyl carbon
    assert len(cuts[0].context_atoms) == 12


def test_a_molecule_too_small_to_have_a_context_has_no_cuts(mp):
    from rdkit import Chem
    assert mp.single_cuts(Chem.MolFromSmiles("CCO")) == []
    assert mp.single_cuts(Chem.MolFromSmiles("c1ccccc1")) == []


def test_two_molecules_that_differ_only_in_one_substituent_form_one_pair(mp):
    pairs = mp.mine_pairs([TOLYL, CHLORO])
    assert len(pairs) == 1
    p = pairs[0]
    assert {p.first, p.second} == {TOLYL, CHLORO}
    assert p.first_variable == frozenset({0}) and p.second_variable == frozenset({0})
    assert len(p.first_context) == len(p.second_context) == 12
    assert p.first_variable_smiles != p.second_variable_smiles


def test_three_substituents_make_three_pairs_and_the_same_molecule_twice_makes_none(mp):
    assert len(mp.mine_pairs([TOLYL, CHLORO, METHOXY])) == 3
    assert mp.mine_pairs([TOLYL, TOLYL]) == []


def test_salts_and_unparseable_strings_are_ignored(mp):
    assert mp.mine_pairs([TOLYL, CHLORO + ".[Na+]", "not a smiles"]) == []


def test_only_pairs_with_known_and_opposite_labels_are_kept_and_oriented_active_first(mp):
    pairs = mp.mine_pairs([TOLYL, CHLORO, METHOXY])
    labels = {TOLYL: 0.0, CHLORO: 1.0, METHOXY: float("nan")}
    kept = mp.opposite_label_pairs(pairs, labels)
    assert len(kept) == 1
    _, active, inactive = kept[0]
    assert (active, inactive) == (CHLORO, TOLYL)
    assert mp.opposite_label_pairs(pairs, {TOLYL: 1.0, CHLORO: 1.0, METHOXY: 1.0}) == []


def test_atom_scores_share_a_token_among_the_atoms_and_bonds_it_touches(mp):
    scores = mp.atom_scores(
        3,
        token_atoms=[(0,), (1,), ()],
        token_bonds=[(), (0,), (0,)],
        token_signed=[1.0, 2.0, 5.0],
    )
    # token 0 -> atom 0 whole; token 1 shares with a bond, so atom 1 gets half; token 2 touches no atom
    assert scores.tolist() == [1.0, 1.0, 0.0]


def test_localisation_is_positive_for_the_active_member_when_the_changed_atoms_carry_the_evidence(mp):
    scores = np.array([2.0, 0.0, 0.0, 0.0])
    # mean changed 2, mean rest 0, sd of the scores sqrt(0.75) = 0.866
    active = mp.localisation(scores, variable=[0], context=[1, 2, 3], sign=+1)
    assert active["z"] == pytest.approx(2.0 / math.sqrt(0.75))
    assert active["auc"] == pytest.approx(1.0)


def test_localisation_flips_for_the_inactive_member(mp):
    scores = np.array([2.0, 0.0, 0.0, 0.0])
    inactive = mp.localisation(scores, variable=[0], context=[1, 2, 3], sign=-1)
    assert inactive["z"] == pytest.approx(-2.0 / math.sqrt(0.75))
    assert inactive["auc"] == pytest.approx(0.0)
    # the same attribution with the evidence on the changed atom pointing the right way for an inactive member
    right = mp.localisation(-scores, variable=[0], context=[1, 2, 3], sign=-1)
    assert right["z"] > 0 and right["auc"] == pytest.approx(1.0)


def test_localisation_is_chance_when_every_atom_scores_the_same_or_a_side_is_empty(mp):
    flat = mp.localisation(np.ones(4), variable=[0], context=[1, 2, 3], sign=1)
    assert math.isnan(flat["z"]) and math.isnan(flat["auc"])
    assert math.isnan(mp.localisation(np.array([1.0, 2.0]), variable=[], context=[0, 1], sign=1)["z"])


def test_ties_count_half_in_the_auc(mp):
    out = mp.localisation(np.array([1.0, 1.0, 0.0]), variable=[0], context=[1, 2], sign=1)
    assert out["auc"] == pytest.approx((0.5 + 1.0) / 2)
