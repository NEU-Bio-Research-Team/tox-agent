"""The title a session gets from its first message follows the session's language.

Live, 2027-01-01: every session opened from an English interface was titled in
Vietnamese ("Phân tích HERG + Tox21 · ..."), because the deterministic title was
a Vietnamese literal. Free text is the person's own words and is left alone.
"""
from __future__ import annotations

from toxagent.application.conversation.submit_message import MessageSubmission, _deterministic_title


def test_a_smiles_title_is_english_by_default() -> None:
    title = _deterministic_title(MessageSubmission(smiles="CC(=O)Oc1ccccc1C(=O)O"))
    assert title == "HERG + Tox21 analysis · CC(=O)Oc1ccccc1C(=O)O"


def test_a_smiles_title_follows_a_vietnamese_session() -> None:
    title = _deterministic_title(MessageSubmission(smiles="CCO", endpoints=("herg",)), "vi")
    assert title == "Phân tích HERG · CCO"


def test_a_batch_and_an_image_are_titled_in_the_session_language() -> None:
    batch = MessageSubmission(batch_smiles=("CCO", "CCN"))
    assert _deterministic_title(batch, "en") == "Batch analysis · 2 molecules"
    assert _deterministic_title(MessageSubmission(batch_smiles=("CCO",)), "en") == "Batch analysis · 1 molecule"
    assert _deterministic_title(batch, "vi") == "Phân tích batch · 2 phân tử"
    image = MessageSubmission(image_mime_type="image/png")
    assert _deterministic_title(image, "en") == "Analysis from image"
    assert _deterministic_title(image, "vi") == "Phân tích cấu trúc từ ảnh"


def test_free_text_is_the_title_in_either_language() -> None:
    submission = MessageSubmission(text="  Does sotalol   block hERG?  ")
    assert _deterministic_title(submission, "en") == "Does sotalol block hERG?"
    assert _deterministic_title(submission, "vi") == "Does sotalol block hERG?"
    assert _deterministic_title(MessageSubmission(text="   ")) is None
