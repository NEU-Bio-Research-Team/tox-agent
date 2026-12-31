"""Two passages, side by side, and what differs in their numbers (M3, U23)."""
from __future__ import annotations

from decimal import Decimal

from toxagent.domain.passage_compare import compare, numbers_in


def test_numbers_are_read_with_their_unit_and_relation_and_a_year_is_not_one():
    found = numbers_in("IC50 was > 30 µM in 2016; 45 uM; 0,5 %; 3.1e-1 nM.")
    assert [(q.relation, q.value, q.unit) for q in found] == [
        (">", Decimal("30"), "µM"), ("=", Decimal("45"), "µM"), ("=", Decimal("0.5"), "%"),
        ("=", Decimal("0.31"), "nM")]


def test_the_same_value_written_in_two_units_is_the_same_value_not_a_difference():
    result = compare("The IC50 was 45 µM in the summary.", "Table 2: IC50 45000 nM.")
    assert result["agree"] is True and result["only_in_a"] == result["only_in_b"] == []
    (pair,) = result["same_value_written_differently"]
    assert pair["a"]["unit"] == "µM" and pair["b"]["unit"] == "nM"
    assert pair["a"]["nano_molar"] == pair["b"]["nano_molar"] == "45000"


def test_a_different_value_is_marked_in_the_passage_that_states_it_and_not_resolved():
    result = compare("The summary reports an IC50 of 4.5 µM.", "Table 2 gives 45 µM for the same assay.")
    assert result["agree"] is False
    assert [q["text"] for q in result["only_in_a"]] == ["4.5 µM"]
    assert [q["text"] for q in result["only_in_b"]] == ["45 µM"]
    assert result["same_value_written_differently"] == []
    assert "right" not in repr(result).lower()        # it decides nothing


def test_a_number_without_a_unit_is_compared_as_the_number_it_is():
    result = compare("n = 12 animals", "12 animals were used")
    assert result["agree"] is True


def test_two_passages_with_no_numbers_do_not_agree_by_having_nothing_to_say():
    assert compare("no numbers here", "none here either")["agree"] is False
