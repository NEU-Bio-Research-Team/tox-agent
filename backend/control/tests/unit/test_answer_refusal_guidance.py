"""The refusals the answer contract issued most often are written so that the correction
can act on them (nine live runs, 2026-12-24: 26 refusals, 7 of them "no basis", and a
correction that repeated the mistake).

A message that says what is missing and not what to do is how a correction attempt
fails twice. These tests pin that each frequent refusal names its remedy, and that the
system prompt carries the checklist the model reads before it drafts.
"""
from __future__ import annotations

from toxagent.domain.answer import LimitationCode
from toxagent.harness.context import ANSWER_FORMAT
from toxagent.validation.answer.candidate_wire import ClaimCandidate
from toxagent.validation.answer.citations import validate_basis


def claim(kind):
    return ClaimCandidate(claim_id="clm_" + "a" * 32, kind=kind, text="x", observation_id=None,
                          field_path=None, transform="identity", citation_ids=(),
                          input_claim_ids=())


def test_a_comparison_claim_with_no_basis_is_told_what_a_comparison_is():
    message = validate_basis(claim("comparison"), has_observation_basis=False)[0].message
    assert "transform" in message and "input_local_refs" in message
    assert "answer_markdown" in message


def test_a_scientific_claim_with_no_basis_is_told_to_cite_or_write_it_as_prose():
    message = validate_basis(claim("scientific"), has_observation_basis=False)[0].message
    assert "citation_ids" in message and "answer_markdown" in message


def test_the_checklist_in_the_prompt_covers_every_refusal_that_recurred():
    for fragment in ("comparison", "numeric claim", "placeholder", "recommended_next_steps",
                     "Limitation codes are a closed list", "claim_recipes", "one correction"):
        assert fragment in ANSWER_FORMAT, fragment


def test_the_unknown_limitation_message_lists_every_valid_code():
    from toxagent.validation.answer import validator

    codes = {c.value for c in LimitationCode}
    assert codes == set(validator._KNOWN_LIMITATION_CODES)


def test_the_checklist_keeps_a_claims_text_to_its_record_and_puts_the_gloss_in_prose():
    """The ladder benchmark (2026-12-24): the reviewer held back 3 of 16 narratives, each for a claim that
    said more than its source (an identity link, "in vitro", "weak", what a drug should be used as)."""
    assert "in the record's own terms" in ANSWER_FORMAT
    for gloss in ("in vitro", "weak", "link between records", "what the server did or filtered"):
        assert gloss in ANSWER_FORMAT, gloss
    assert "write them in answer_markdown, not in a claim" in ANSWER_FORMAT

