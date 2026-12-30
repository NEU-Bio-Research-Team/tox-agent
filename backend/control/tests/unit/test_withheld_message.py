"""What a reader sees when the answer is withheld (audit 2026-12-29, PR 2).

The facts listed are the server's own wording of fields it read. A claim's
sentence is never copied: it is what a model said about the value, which may be
exactly what the reviewer refused.
"""
from __future__ import annotations

from types import SimpleNamespace

from toxagent.domain.answer import Claim, ClaimKind, GroundedAnswer
from toxagent.domain.ids import CLAIM, OBSERVATION, RUN, SESSION, new_id
from toxagent.harness.gateway.completion import incomplete_result_text
from toxagent.harness.gateway.release import confirmed_facts
from datetime import datetime, timezone

REFUSED = "The recorded field proves the compound has a clean cardiac profile."


def _answer():
    claim = Claim(
        claim_id=new_id(CLAIM), kind=ClaimKind.CLASSIFICATION, text=REFUSED,
        observation_id=new_id(OBSERVATION), field_path="rungs.recorded_here.state",
        source_value="unavailable", rendered_value="unavailable")
    return GroundedAnswer.create(
        session_id=new_id(SESSION), run_id=new_id(RUN), answer_markdown="x",
        claims=(claim,), now=datetime(2026, 12, 30, tzinfo=timezone.utc))


def test_a_confirmed_fact_carries_the_servers_label_and_not_the_claims_sentence():
    (fact,) = confirmed_facts(_answer())
    assert "text" not in fact and REFUSED not in repr(fact)
    assert fact["field_path"] == "rungs.recorded_here.state" and fact["value"] == "unavailable"


def test_the_message_never_repeats_a_refused_sentence_even_from_an_old_result():
    # A result stored before the change still carries the claim's text.
    legacy = SimpleNamespace(detail={
        "reason": "a claim was not supported",
        "confirmed_facts": [{"text": REFUSED, "value": "unavailable",
                             "field_path": "rungs.recorded_here.state", "observation_id": "o"}],
        "unresolved_claim_ids": ["c1"], "needed_inputs": []})
    for language in ("en", "vi"):
        text = incomplete_result_text(legacy, language)
        assert REFUSED not in text
        assert "unavailable" in text


def test_the_message_follows_the_sessions_language():
    result = SimpleNamespace(detail={"reason": "", "confirmed_facts": [], "unresolved_claim_ids": [],
                                     "needed_inputs": ["a free Cmax"]})
    assert incomplete_result_text(result, "vi").startswith("Câu trả lời chưa được công bố")
    assert "a free Cmax" in incomplete_result_text(result, "vi")
    assert incomplete_result_text(result, "en").startswith("The answer could not be released")
