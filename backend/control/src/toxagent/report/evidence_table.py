"""The independent-evidence check's sources as a table (M3, "đổi sang dạng bảng").

The same stored readings the strip draws, as rows: for a reader who wants to
check a value, not to see where it falls. Nothing is added: every cell is a field
of the stored check, and a row says what kind of source it is (a measurement of
this molecule, a record about it, a neighbour's measurement) so the table cannot
be read as a verdict by itself.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final

from ..domain.standing_scenario import sources_of
from .answer_visuals import AnswerVisual

KIND_EVIDENCE_TABLE: Final = "evidence_table"

_WORDS: Final = {
    "en": {
        "title": "Sources of the independent-evidence check",
        "caption": "One row per source the stored check stands on. A neighbour's value is a hint "
                   "about that molecule, never a measurement of this one.",
        "cols": ["Source", "Kind", "Value", "Side of the cut-off", "Molecule", "Document"],
        "rung": {"measured_here": "measurement of this molecule", "recorded_here": "record on this molecule",
                 "measured_nearby": "measurement of a close neighbour", "mechanism": "retrieved theory"},
        "side": {"active": "below the cut-off", "inactive": "at or above the cut-off",
                 "unsettled": "unsettled"},
        "alt": "Table of {n} source(s) of the independent-evidence check, with the verdict {verdict}.",
    },
    "vi": {
        "title": "Các nguồn của lần kiểm tra bằng chứng độc lập",
        "caption": "Mỗi dòng là một nguồn mà kết quả kiểm tra đã lưu dựa vào. Giá trị của chất gần giống "
                   "chỉ là gợi ý về chất đó, không phải phép đo của hợp chất này.",
        "cols": ["Nguồn", "Loại", "Giá trị", "Phía so với ngưỡng", "Phân tử", "Tài liệu"],
        "rung": {"measured_here": "phép đo của chính phân tử này", "recorded_here": "bản ghi về chính phân tử này",
                 "measured_nearby": "phép đo của chất gần giống", "mechanism": "lý thuyết truy xuất được"},
        "side": {"active": "dưới ngưỡng", "inactive": "từ ngưỡng trở lên", "unsettled": "chưa phân định"},
        "alt": "Bảng {n} nguồn của lần kiểm tra bằng chứng độc lập, kết luận {verdict}.",
    },
}


def render_evidence_table(payload: Mapping[str, Any], observation_id: str, language: str = "en"
                          ) -> AnswerVisual | None:
    words = _WORDS.get(language, _WORDS["en"])
    sources = sources_of(payload)
    if not sources:
        return None
    rows = []
    for source in sources:
        value = ("-" if source.kind != "measurement" else
                 f"{source.relation if source.relation and source.relation != '=' else ''}"
                 f"{source.written or '?'} {source.unit or ''}".strip())
        rows.append({
            "ref": source.ref,
            "cells": [source.ref, words["rung"].get(source.rung, source.rung), value,
                      words["side"].get(source.side or "", "-"), source.molecule or "-",
                      source.origin or "-"]})
    data = {"type": "evidence_table", "columns": words["cols"], "rows": rows,
            "verdict": payload.get("verdict")}
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return AnswerVisual(
        visual_id=f"vis_{digest[:16]}", kind=KIND_EVIDENCE_TABLE, title=words["title"],
        caption=words["caption"],
        alt_text=words["alt"].format(n=len(rows), verdict=payload.get("verdict")),
        svg="", observation_id=observation_id, content_sha256=digest,
        media_type="application/json", data=data)
