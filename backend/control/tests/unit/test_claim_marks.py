"""Where each claim stands in the answer (audit 2026-12-29, P0 / M0).

Two fields can render to the same text; a reader that searches the prose for a
claim's value links whichever it meets first. The resolver knows which claim a
placeholder stood for when it fills it, so it records the span.
"""
from __future__ import annotations

from toxagent.validation.answer.claim_resolver import _fill_placeholders, _utf16_length


def _slice_utf16(text: str, start: int, end: int) -> str:
    return text.encode("utf-16-le")[start * 2:end * 2].decode("utf-16-le")


def test_two_claims_with_the_same_value_get_their_own_spans():
    markdown, violations, marks = _fill_placeholders(
        "Measured here {{here}} and nearby {{near}}; again {{here}}.",
        {"here": "unavailable", "near": "unavailable"}, {"here": "t1", "near": "t2"})
    assert not violations
    assert markdown == "Measured here unavailable and nearby unavailable; again unavailable."
    assert [_slice_utf16(markdown, *s) for s in marks["here"]] == ["unavailable", "unavailable"]
    assert marks["here"][0][0] < marks["near"][0][0] < marks["here"][1][0]


def test_a_claim_without_a_value_is_marked_by_its_text():
    markdown, _, marks = _fill_placeholders("See {{lit}}.", {"lit": None}, {"lit": "A study found it"})
    assert markdown == "See A study found it."
    assert _slice_utf16(markdown, *marks["lit"][0]) == "A study found it"


def test_spans_count_utf16_units_so_a_browser_slices_the_same_text():
    # Vietnamese is one unit per letter; an astral character (here an emoji in
    # the prose before the value) is two in JavaScript and one in Python.
    markdown, _, marks = _fill_placeholders(
        "Điểm 😀 là {{p}} đó.", {"p": "0,73"}, {"p": "t"})
    start, end = marks["p"][0]
    assert _slice_utf16(markdown, start, end) == "0,73"
    assert start == _utf16_length("Điểm 😀 là ")
    assert start != len("Điểm 😀 là ")


def test_an_unknown_placeholder_is_a_violation_and_has_no_span():
    markdown, violations, marks = _fill_placeholders("x {{ghost}}", {}, {})
    assert [v.code for v in violations] == ["answer_placeholder_unknown"]
    assert marks == {}
    assert markdown == "x {{ghost}}"


def test_template_syntax_that_is_not_a_placeholder_is_a_violation():
    # Live, 2027-01-01: the model wrote Jinja-style markers that nothing fills in, and
    # they were published as literal text inside the answer.
    from toxagent.validation.answer.claim_resolver import _stray_marker_violations

    violations = _stray_marker_violations(
        'Recorded "{% recorded_here_state %}" and {{ rungs.measured_here.state }} and {{ok}} and {{ ok }}.'
    )
    assert [v.code for v in violations] == ["answer_placeholder_malformed"] * 2
    assert [v.actual for v in violations] == ["{% recorded_here_state %}", "{{ rungs.measured_here.state }}"]
    assert _stray_marker_violations("Plain prose with {{claim_1}} and a {braced} word.") == []
