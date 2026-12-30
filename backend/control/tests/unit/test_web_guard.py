"""A web query may ask about an assay or a method; it may not name the compound (M2)."""
from __future__ import annotations

import pytest

from toxagent.research.web_guard import looks_like_a_structure, names_the_subject

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
TYPED = "O=C(C)Oc1ccccc1C(=O)O"          # the same molecule as the user typed it


# --- what must be refused -----------------------------------------------------------------------

@pytest.mark.parametrize("query", [
    f"hERG liability of {ASPIRIN}",
    f"hERG liability of {ASPIRIN.lower()}",
    f"safety of {TYPED} in cardiac assays",
])
def test_a_structure_the_server_holds_is_refused_in_either_form(query):
    # A full SMILES is caught by its shape first; what the server holds is the second line.
    assert names_the_subject(query, structures=[ASPIRIN, TYPED]) in ("carries_smiles", "holds_the_structure")
    assert names_the_subject(query, structures=[ASPIRIN, TYPED]) is not None


@pytest.mark.parametrize("query", ["X-17 hERG", "x 17 hERG data", "what is known about X17", "(X-17) assay"])
def test_one_name_written_four_ways_is_one_name(query):
    assert names_the_subject(query, names=["X-17"]) == "holds_a_name"


@pytest.mark.parametrize("query", [
    "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
    "BSYNRYMUTXBXSQ-UHFFFAOYSA-N hERG",
    f"lookup {ASPIRIN} please",
    "C1CCCCC1C(=O)N",
])
def test_a_structure_shaped_string_is_refused_even_when_no_compound_is_bound(query):
    assert names_the_subject(query) is not None


# --- what must not be refused -------------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "Tox21 assay interference guidance",
    "hERG patch-clamp versus thallium flux assay",
    "PCB-153 hepatotoxicity in rodents",
    "CYP3A4 inhibition assays and false positives in NR-AR-LBD screens",
    "OECD guideline 455 transactivation 2012",
    "N-methyl-D-aspartate receptor excitotoxicity",
])
def test_method_and_assay_questions_pass(query):
    assert names_the_subject(query, structures=[ASPIRIN], names=["X-17"]) is None
    assert looks_like_a_structure(query) is None


def test_a_name_inside_another_word_is_not_the_name():
    # "X-21" must not stop a Tox21 query; the old substring rule did not see words, this one does.
    assert names_the_subject("Tox21 library overview", names=["X-21"]) is None
    assert names_the_subject("what is a decco index", structures=["CCO"]) is None


def test_a_short_structure_is_refused_only_as_a_whole_word():
    assert names_the_subject("solubility of CCO in water", structures=["CCO"]) == "holds_the_structure"
    assert names_the_subject("pharmacology of ethanol", structures=["CCO"]) is None


def test_the_reason_never_repeats_the_compound():
    why = names_the_subject("X-17 hERG", names=["X-17"])
    assert why == "holds_a_name" and "17" not in why
