"""The router asks in the language of the session (live, 2026-12-30).

A Vietnamese session that typed "thế phân tích xyanua phát" was answered with
the English sentence "Provide a SMILES string to analyse.". Every question the
router can ask must come in both supported languages, and an unknown language
must fall back to English rather than to nothing.
"""
from __future__ import annotations

import pytest
from toxagent.application.conversation import clarification_text
from toxagent.application.conversation.intent_router import (
    RouteRequest,
    clarify_subject,
    route,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
_VIETNAMESE_LETTERS = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def _is_vietnamese(text: str) -> bool:
    return any(ch in _VIETNAMESE_LETTERS for ch in text.lower())


#: One request per clarification the router can make, with the code it should carry.
_REQUESTS = {
    "molecule_missing": RouteRequest(text="thế phân tích xyanua phát"),
    "empty_request": RouteRequest(),
    "smiles_missing": RouteRequest(text="phân tích giúp tôi", intent_hint="analyze"),
    "report_subject_missing": RouteRequest(text="build me a report"),
    "attribution_target_missing": RouteRequest(text="which atoms drive this prediction"),
    "question_missing": RouteRequest(has_active_analysis=True),
}


@pytest.mark.parametrize("code", sorted(_REQUESTS))
def test_each_clarification_is_asked_in_the_session_language(code):
    from dataclasses import replace

    english = route(replace(_REQUESTS[code], language="en"))
    vietnamese = route(replace(_REQUESTS[code], language="vi"))

    assert english.clarification is not None and english.clarification.code == code
    assert vietnamese.clarification is not None and vietnamese.clarification.code == code
    assert not _is_vietnamese(english.clarification.question), english.clarification.question
    assert _is_vietnamese(vietnamese.clarification.question), vietnamese.clarification.question
    # Only the words change: the code and the actions the UI offers do not.
    assert english.clarification.options == vietnamese.clarification.options
    assert english.decision.required_context == vietnamese.decision.required_context


def test_the_ambiguous_subject_question_is_localised_too():
    english = clarify_subject(("analysis:a", "screening:s"), language="en")
    vietnamese = clarify_subject(("analysis:a", "screening:s"), language="vi")
    assert not _is_vietnamese(english.clarification.question)
    assert _is_vietnamese(vietnamese.clarification.question)
    assert english.clarification.options == vietnamese.clarification.options


def test_a_language_the_catalogue_does_not_know_is_asked_in_english():
    unknown = route(RouteRequest(text="thế phân tích xyanua phát", language="fr"))
    english = route(RouteRequest(text="thế phân tích xyanua phát", language="en"))
    assert unknown.clarification.question == english.clarification.question


def test_a_missing_structure_says_how_to_get_from_a_name_to_one():
    """The router cannot tell which structure a name means, so it says where the
    person gets it: a SMILES, or the name looked up on PubChem and checked first."""
    for language, words in (("vi", ("SMILES", "PubChem", "cấu trúc", "bằng chứng")),
                            ("en", ("SMILES", "PubChem", "structure", "evidence"))):
        question = route(RouteRequest(text="thế phân tích xyanua phát", language=language)).clarification.question
        for word in words:
            assert word in question, (language, word, question)


def test_the_catalogue_has_every_text_in_every_language():
    for key in clarification_text.KEYS:
        for language in clarification_text.LANGUAGES:
            assert clarification_text.say(key, language).strip(), (key, language)


def test_a_molecule_with_a_question_needs_no_clarification_in_either_language():
    for language in ("en", "vi"):
        decision = route(RouteRequest(text="why is this toxic?", molecule_smiles=ASPIRIN,
                                      language=language))
        assert decision.clarification is None
