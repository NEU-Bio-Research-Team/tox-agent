"""Token coverage counts and the two statistics used to read the old benchmark.

Character-level spans are supplied by hand, so the test needs RDKit but no model.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

MODULE = Path(__file__).resolve().parents[2] / "evals" / "xai" / "token_coverage.py"


@pytest.fixture(scope="module")
def cov():
    spec = importlib.util.spec_from_file_location("token_coverage_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chars(smiles: str) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(len(smiles))]


def test_a_chain_bond_has_no_token_of_its_own_but_an_explicit_double_bond_does(cov):
    # C=CO: three atoms, two bonds, and only "=" is a bond symbol
    c = cov.coverage_counts("C=CO", chars("C=CO"))
    assert (c["atoms"], c["bonds"], c["bonds_with_own_token"]) == (3, 2, 1)


def test_a_branch_does_not_give_its_single_bonds_a_token(cov):
    # CC(=O)O: four atoms, three bonds; only the C=O bond is written
    c = cov.coverage_counts("CC(=O)O", chars("CC(=O)O"))
    assert (c["atoms"], c["bonds"], c["bonds_with_own_token"]) == (4, 3, 1)


def test_a_ring_closure_digit_is_the_only_token_of_the_closing_bond(cov):
    # cyclohexane: six bonds, one of them (the closing one) carries the digit
    c = cov.coverage_counts("C1CCCCC1", chars("C1CCCCC1"))
    assert (c["atoms"], c["bonds"], c["bonds_with_own_token"]) == (6, 6, 1)
    assert c["ring_atoms"] == 6 and c["aromatic_atoms"] == 0


def test_aromatic_atoms_are_counted_from_the_molecule_not_the_tokens(cov):
    c = cov.coverage_counts("c1ccccc1", chars("c1ccccc1"))
    assert c["aromatic_atoms"] == 6 and c["ring_atoms"] == 6


def test_multicharacter_tokens_are_counted(cov):
    # "Cl" as one token of two characters
    spans = [(0, 1), (1, 3)]
    c = cov.coverage_counts("CCl", spans)
    assert c["tokens"] == 2 and c["multichar_tokens"] == 1


def test_an_unparseable_smiles_is_refused(cov):
    with pytest.raises(ValueError):
        cov.coverage_counts("C(C", chars("C(C"))


def test_wilson_interval_for_the_published_hERG_result(cov):
    # 15 wins of 34, worked by hand: [0.289, 0.605]
    lo, hi = cov.wilson_interval(15, 34)
    assert lo == pytest.approx(0.289, abs=0.002) and hi == pytest.approx(0.605, abs=0.002)


def test_wilson_interval_stays_inside_zero_and_one_at_the_edges(cov):
    lo, hi = cov.wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.0 < hi < 1.0
    lo, hi = cov.wilson_interval(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.0 < lo < 1.0


def test_wilson_interval_needs_a_positive_n(cov):
    with pytest.raises(ValueError):
        cov.wilson_interval(0, 0)


def test_thirty_four_molecules_only_see_a_win_rate_near_seventy_one_percent(cov):
    # 0.5 + (1.645*0.5 + 0.84*0.5) / sqrt(34) = 0.713; more molecules lower the bar
    assert cov.detectable_win_rate(34) == pytest.approx(0.713, abs=0.001)
    assert cov.detectable_win_rate(500) < cov.detectable_win_rate(34)
