"""The literature query the server builds from names it holds.

Live 2026-12-28 (sotalol, Europe PMC): the model's own query read 10 papers and none could be cited,
because none named the compound in its title or abstract. A query that asks for the name in the
title or abstract, the endpoint's vocabulary and a value-bearing method reads papers that do.
"""
from __future__ import annotations

import pytest

from toxagent.research.query_plan import MAX_NAMES, fielded_query


def test_the_query_asks_for_the_name_in_the_title_or_abstract_the_endpoint_and_a_method():
    query = fielded_query(["Sotalol", "DL-Sotalol"], "herg")
    assert query == (
        '(TITLE_ABS:"Sotalol" OR TITLE_ABS:"DL-Sotalol") AND (hERG OR KCNH2 OR "Kv11.1" OR IKr) '
        'AND (IC50 OR "patch clamp" OR "patch-clamp")')


def test_an_endpoint_without_a_vocabulary_gets_no_plan():
    assert fielded_query(["Sotalol"], "tox21") is None
    assert fielded_query(["Sotalol"], None) is None


@pytest.mark.parametrize("bad", [
    "CC(C)NCC(O)c1ccc(NS(C)(=O)=O)cc1",      # a SMILES string is not a name
    'sotalol" OR 1=1',                        # query syntax in a name
    "TITLE:sotalol",                          # a field operator
    "abc",                                    # too short to mean anything
    "x" * 61,                                 # too long to be a name
    "1234-5678",                              # no letters
    "   ",
])
def test_a_string_that_is_not_a_name_never_reaches_the_query(bad):
    assert fielded_query([bad], "herg") is None
    assert fielded_query([bad, "Sotalol"], "herg") == fielded_query(["Sotalol"], "herg")


def test_names_are_deduplicated_ignoring_case_and_capped():
    assert fielded_query(["Sotalol", "sotalol", " SOTALOL "], "herg").count("TITLE_ABS") == 1
    many = [f"Compoundname{i}" for i in range(20)]
    assert fielded_query(many, "herg").count("TITLE_ABS") == MAX_NAMES
