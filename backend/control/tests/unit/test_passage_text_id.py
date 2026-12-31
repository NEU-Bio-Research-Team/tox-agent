"""A regulator passage's text id must fit the column that stores it.

Found live on Postgres, 2026-12-28: ``assess_prediction_standing`` failed with
``value too long for type character varying(64)`` on sotalol, whose openFDA label
has a boxed warning, and so did every call after it in the run. The id was
``openfda:fda-label-<uuid>-boxed_warning-0``, 70 characters. The suite runs on
SQLite, which does not enforce a length, so the limit is read from the schema here.
"""
from __future__ import annotations

import uuid

import pytest
from toxagent.persistence.schema import metadata
from toxagent.application.investigation.standing_assessment import PASSAGE_TEXT_ID_LIMIT, _passage_text_id

#: openFDA label sections, the longest names first.
SECTIONS = (
    "drug_and_or_laboratory_test_interactions", "information_for_patients",
    "spl_unclassified_section", "boxed_warning", "clinical_pharmacology", "warnings_and_cautions",
)


def column_limit() -> int:
    return metadata.tables["evidence_full_texts"].c.full_text_id.type.length


def test_the_limit_this_code_assumes_is_the_one_the_schema_declares():
    assert PASSAGE_TEXT_ID_LIMIT == column_limit()


@pytest.mark.parametrize("section", SECTIONS)
def test_a_label_passage_id_always_fits(section):
    record_id = f"fda-label-{uuid.uuid4()}-{section}-12"
    assert len(_passage_text_id(record_id)) <= column_limit()


def test_a_short_id_is_kept_readable_and_a_long_one_is_stable():
    assert _passage_text_id("fda-label-x-boxed_warning-0") == "openfda:fda-label-x-boxed_warning-0"
    long_id = f"fda-label-{uuid.uuid4()}-boxed_warning-0"
    assert _passage_text_id(long_id) == _passage_text_id(long_id)
    assert _passage_text_id(long_id) != _passage_text_id(long_id.replace("boxed", "other"))
