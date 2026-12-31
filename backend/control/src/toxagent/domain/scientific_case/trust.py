"""Which conclusion of a case a reader may be told is the case's.

Under a declared release policy a run's conclusion is written ``proposed`` and
is promoted only when the run's answer is published. A reader of the chat, the
investigation board, the printed session or the next turn's checkpoint must all
get the same answer to "what can this case say?", and the answer must not be a
proposal nobody published. The audit of 2026-12-29 measured the failure of
having four selectors: 21 of 21 withheld D_on runs showed their proposal under
"can say" on the investigation board.

One function decides, over plain mappings so that it serves a stored dossier
(written before this rule), a case's own ``to_dict()`` and a live case alike.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from .model import CONCLUSION_PROPOSED

#: ``released``: the conclusion in force was published (or written before a
#: release policy existed). ``earlier_release``: the newest conclusion is only
#: proposed, so what is shown is the last one that was published.
#: ``none``: nothing was ever published; the reader is told so.
BASIS_RELEASED: Final = "released"
BASIS_EARLIER_RELEASE: Final = "earlier_release"
BASIS_NONE: Final = "none"


def _lines(raw: Any) -> list[dict[str, Any]]:
    out = []
    for line in raw or ():
        if not isinstance(line, Mapping) or not line.get("text"):
            continue
        item: dict[str, Any] = {"text": str(line["text"]),
                                "evidence_ids": list(line.get("evidence_ids") or ())}
        if line.get("sources") is not None:
            item["sources"] = list(line["sources"])
        out.append(item)
    return out


def _has_content(conclusion: Mapping[str, Any]) -> bool:
    return bool(conclusion.get("can_say") or conclusion.get("cannot_say")
                or conclusion.get("what_would_change"))


def trusted_conclusion(conclusion: Mapping[str, Any] | None,
                       released: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The conclusion a reader may be shown, and on what basis.

    ``unpublished_proposal_present`` is true when a newer proposal exists and
    was left out, so a place meant for assessment (the investigation board) can
    show it under its own label while every other place stays silent about it.
    """
    conclusion = conclusion or {}
    proposed = conclusion.get("status") == CONCLUSION_PROPOSED
    if not proposed:
        shown, basis = conclusion, BASIS_RELEASED if _has_content(conclusion) else BASIS_NONE
    elif released and _has_content(released):
        shown, basis = released, BASIS_EARLIER_RELEASE
    else:
        shown, basis = {}, BASIS_NONE
    return {
        "basis": basis,
        "can_say": _lines(shown.get("can_say")),
        "cannot_say": [str(item) for item in shown.get("cannot_say") or ()],
        "what_would_change": [str(item) for item in shown.get("what_would_change") or ()],
        "unpublished_proposal_present": proposed and _has_content(conclusion),
    }


def proposed_conclusion(conclusion: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The unpublished proposal, for the one place that labels it as such."""
    conclusion = conclusion or {}
    if conclusion.get("status") != CONCLUSION_PROPOSED or not _has_content(conclusion):
        return None
    return {
        "can_say": _lines(conclusion.get("can_say")),
        "cannot_say": [str(item) for item in conclusion.get("cannot_say") or ()],
        "what_would_change": [str(item) for item in conclusion.get("what_would_change") or ()],
    }
