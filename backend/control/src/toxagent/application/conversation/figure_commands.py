"""Changing the figures of the last answer by saying so (M3).

"Đổi sang dạng bảng." "Bỏ phần chất gần giống." "Hiện lại." These are requests
about how to *show* what the answer already rests on, so they are applied by the
server on the session's latest answer, with no model: what the figure says is
decided by the stored values, and the reader only chooses what to look at.

As with a stored-field lookup, precision comes first. A message is a figure
command only when every word of it is part of a plain request; anything else goes
to the investigator, which may read it as a question.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ...domain import figure_spec as fs
from ...domain.message import PartType
from .intent_matching import normalize

MAX_WORDS = 10
_WORDS = re.compile(r"[\w'-]+", re.UNICODE)

_TABLE = ("bảng", "table", "tabular")
_HIDE = ("bỏ", "ẩn", "hide", "remove", "drop", "omit")
_AGAIN = ("lại", "again", "back", "restore", "undo")
_SHOW = ("hiện", "show", "display", "xem")
_NEIGHBOUR = ("gần", "giống", "lân", "cận", "neighbour", "neighbours", "neighbor", "neighbors",
              "indirect", "gián", "tiếp")
_CHART = ("biểu", "đồ", "chart", "strip", "thang", "log")
_FRAME = frozenset((
    "cho", "tôi", "mình", "xem", "đổi", "sang", "dạng", "thành", "hãy", "giúp", "phần", "hình", "đi",
    "nhé", "với", "cái", "này", "các", "những", "và", "của", "please", "show", "give", "me", "the", "a",
    "as", "to", "change", "switch", "make", "this", "it", "one", "view", "form", "in", "of", "and", "that",
    "part", "parts", "figure", "figures", "from", "now", "instead", "chất",
))
_KNOWN = frozenset((*_TABLE, *_HIDE, *_AGAIN, *_SHOW, *_NEIGHBOUR, *_CHART))


@dataclass(frozen=True, slots=True)
class FigureCommand:
    #: ``add`` (a table), ``hide`` (leave one of the check's figures out) or ``show``
    #: (undo every earlier request to hide).
    action: str
    kind: str = ""
    spec: tuple[tuple[str, str], ...] = ()

    @property
    def spec_dict(self) -> dict[str, str]:
        return dict(self.spec)


def parse_figure_command(text: str) -> FigureCommand | None:
    words = [w.casefold() for w in _WORDS.findall(normalize(text or ""))]
    if not words or len(words) > MAX_WORDS or normalize(text or "").count("?") > 0:
        return None
    if any(w not in _FRAME and w not in _KNOWN for w in words):
        return None
    def has(group) -> bool:
        return any(w in group for w in words)

    if has(_AGAIN) and (has(_SHOW) or has(_HIDE) is False):
        return FigureCommand("show")
    if has(_HIDE) and has(_NEIGHBOUR):
        return FigureCommand("hide", fs.KIND_HIDE, (("target", "neighbour_panel"),))
    if has(_HIDE) and has(_CHART):
        return FigureCommand("hide", fs.KIND_HIDE, (("target", "standing_strip"),))
    if has(_TABLE) and not has(_HIDE):
        return FigureCommand("add", fs.KIND_EVIDENCE_TABLE, ())
    return None


async def latest_answer_id(uow, session_id: str) -> str | None:
    """The newest answer a message of the session points at."""
    latest: str | None = None
    after = 0
    while True:
        batch = await uow.messages.list_for_session(session_id, after_sequence=after, limit=100)
        if not batch:
            return latest
        for message in batch:
            for part in message.parts:
                if part.type is PartType.ANSWER_REF and part.content.get("answer_id"):
                    latest = str(part.content["answer_id"])
        after = batch[-1].sequence


_REPLY = {
    "en": {
        "add": "I added the table of the check's sources under the answer above.",
        "hide": "I left that figure out. It is not deleted: say \"show again\" to bring it back.",
        "show": "Every figure of the check is shown again.",
        "same": "That figure is already shown.",
        "nothing": "There was nothing hidden to show again.",
        "refused": "I cannot do that for the answer above: {reason}",
    },
    "vi": {
        "add": "Tôi đã thêm bảng các nguồn của lần kiểm tra dưới câu trả lời ở trên.",
        "hide": "Tôi đã bỏ hình đó khỏi màn hình. Hình không bị xóa: hãy nói \"hiện lại\" để đưa nó về.",
        "show": "Mọi hình của lần kiểm tra đã hiện lại.",
        "same": "Hình đó đang được hiển thị rồi.",
        "nothing": "Không có hình nào đang bị ẩn để hiện lại.",
        "refused": "Tôi chưa làm được việc đó cho câu trả lời ở trên: {reason}",
    },
}


def reply_text(language: str, key: str, **values: str) -> str:
    table = _REPLY.get(language, _REPLY["en"])
    return table[key].format(**values) if values else table[key]


def figure_edit_part(text: str, answer_id: str, figure_ids: Sequence[str]) -> tuple[PartType, dict]:
    """The assistant's reply: the sentence, and which answer's figures changed."""
    return PartType.TEXT, {"text": text, "figure_edit": {"answer_id": answer_id,
                                                         "figure_ids": list(figure_ids)}}
