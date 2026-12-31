"""The diagram of a theory brief, drawn by the server (M2, Y-04).

Four kinds of node, told apart by more than colour so the figure survives
greyscale and colour-vision differences: a **fact** (a stored value, square
corners, blue outline), a **principle** (a reviewed source, rounded, tinted), a
**hypothesis** (heavy outline) and a **gap** (dashed outline). An edge the
server could ground in a source is solid; one that is an assumption, or points
at something unknown, is dashed. The diagram never shows a hypothesis as a
mechanism the compound has: that is what the dashed edges and the gap column
are for.
"""
from __future__ import annotations

import hashlib
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any, Final

from ..domain import theory_brief as tb
from .answer_visuals import (
    _BAND_LEFT,
    _BAND_RIGHT,
    _FAINT,
    _INK,
    _MUTED,
    _OTHER,
    _THIS,
    _WHITE,
    AnswerVisual,
    _esc,
    _finish,
    _text,
)

KIND_HYPOTHESIS_MAP: Final = "hypothesis_map"

_W, _COL_W, _GAP = 780, 175, 20
_X = {tb.NODE_FACT: 10, tb.NODE_PRINCIPLE: 205, tb.NODE_HYPOTHESIS: 400, tb.NODE_GAP: 595}
_TOP, _LINE, _PAD = 52, 14, 8

_WORDS: Final[dict[str, dict[str, str]]] = {
    "en": {
        "title": "Ways to read this result, and what each rests on",
        "fact": "Stored value", "principle": "Reviewed principle", "hypothesis": "Hypothesis",
        "gap": "Not known / assumed", "unreviewed": " (pack not yet approved)",
        "legend": "Solid line: grounded in a source. Dashed line or outline: an assumption or an unknown.",
        "alt": "Diagram of {n} hypothesis(es) about a compound with no measurement of its own. {parts}",
        "caption": "No hypothesis here is a finding about this compound: each rests on a published "
                   "principle, assumes steps nobody verified, and leaves the model's score and the "
                   "verdict unchanged.",
        "question": "Question: ",
    },
    "vi": {
        "title": "Các cách đọc kết quả này và căn cứ của từng cách",
        "fact": "Giá trị đã lưu", "principle": "Nguyên lý đã rà soát", "hypothesis": "Giả thuyết",
        "gap": "Chưa biết / giả định", "unreviewed": " (gói chưa được duyệt)",
        "legend": "Nét liền: có căn cứ từ nguồn. Nét đứt hoặc viền đứt: giả định hoặc điều chưa biết.",
        "alt": "Sơ đồ {n} giả thuyết về một hợp chất chưa có phép đo riêng. {parts}",
        "caption": "Không giả thuyết nào ở đây là phát hiện về hợp chất này: mỗi giả thuyết dựa trên một "
                   "nguyên lý đã công bố, giả định các bước chưa ai kiểm chứng và không làm đổi điểm "
                   "của mô hình hay kết luận đối chiếu.",
        "question": "Câu hỏi: ",
    },
}


def _wrap(text: str, chars: int = 27) -> list[str]:
    return textwrap.wrap(text, width=chars) or [""]


def _node_label(node: Mapping[str, Any], words: Mapping[str, str]) -> str:
    text = str(node["text"])
    if node["kind"] == tb.NODE_GAP and node.get("question"):
        text = words["question"] + text
    if node["kind"] == tb.NODE_PRINCIPLE and node.get("pack_approved") is False:
        text += words["unreviewed"]
    return text


def render_hypothesis_map(brief: Mapping[str, Any], observation_id: str, language: str = "en"
                          ) -> AnswerVisual | None:
    """The diagram for one stored brief, or ``None`` when it holds no hypothesis."""
    words = _WORDS.get(language, _WORDS["en"])
    nodes: Sequence[Mapping[str, Any]] = brief.get("nodes") or ()
    if not any(n["kind"] == tb.NODE_HYPOTHESIS for n in nodes):
        return None

    boxes: dict[str, dict[str, Any]] = {}
    for node in nodes:
        lines = _wrap(_node_label(node, words))
        boxes[node["id"]] = {"node": node, "lines": lines, "x": _X[node["kind"]], "y": 0.0,
                             "h": len(lines) * _LINE + 2 * _PAD}
    edges = list(brief.get("edges") or ())

    # Each hypothesis sits at the middle of its own block of gaps, so its dashed
    # edges fan out only within that block and never cross another's.
    group_top = float(_TOP)
    centers: dict[str, float] = {}
    for node in nodes:
        if node["kind"] != tb.NODE_HYPOTHESIS:
            continue
        mine = [e["to"] for e in edges if e["from"] == node["id"] and e["kind"] == tb.EDGE_ASSUMES]
        y = group_top
        for gap_id in mine:
            boxes[gap_id]["y"] = y
            y += boxes[gap_id]["h"] + 10
        block = max(y - 10 - group_top, boxes[node["id"]]["h"])
        boxes[node["id"]]["y"] = group_top + (block - boxes[node["id"]]["h"]) / 2
        centers[node["id"]] = boxes[node["id"]]["y"] + boxes[node["id"]]["h"] / 2
        group_top += block + 26

    def place_column(kind: str, wanted: dict[str, float]) -> None:
        """Stack a column's nodes, each as near its wanted centre as the ones above allow."""
        floor = float(_TOP)
        for node_id in sorted(wanted, key=lambda i: wanted[i]):
            box = boxes[node_id]
            box["y"] = max(floor, wanted[node_id] - box["h"] / 2)
            floor = box["y"] + box["h"] + 12

    def mean_centre(node_id: str, role: str, side: str) -> float:
        linked = [centers[e["to" if side == "to" else "from"]] for e in edges
                  if e["kind"] == role and e["from" if side == "to" else "to"] == node_id
                  and (e["to" if side == "to" else "from"]) in centers]
        return sum(linked) / len(linked) if linked else float(_TOP)

    place_column(tb.NODE_PRINCIPLE, {n["id"]: mean_centre(n["id"], tb.EDGE_PRINCIPLE, "to")
                                     for n in nodes if n["kind"] == tb.NODE_PRINCIPLE})
    middle = sum(centers.values()) / len(centers) if centers else float(_TOP)
    place_column(tb.NODE_FACT, {n["id"]: middle for n in nodes if n["kind"] == tb.NODE_FACT})
    body_bottom = max(b["y"] + b["h"] for b in boxes.values())
    height = body_bottom + 46

    parts: list[str] = []
    for kind, label in ((tb.NODE_FACT, words["fact"]), (tb.NODE_PRINCIPLE, words["principle"]),
                        (tb.NODE_HYPOTHESIS, words["hypothesis"]), (tb.NODE_GAP, words["gap"])):
        parts.append(_text(_X[kind], 30, label, size=12, weight="bold", fill=_MUTED))
    # Edges first, so the boxes sit on top of them.
    for edge in edges:
        a, b = boxes.get(edge["from"]), boxes.get(edge["to"])
        if a is None or b is None:
            continue
        dashed = ' stroke-dasharray="5 4"' if not edge.get("grounded") else ""
        if edge["kind"] == tb.EDGE_ALTERNATIVE:
            x = a["x"] + _COL_W / 2
            parts.append(f'<line x1="{x:.1f}" y1="{a["y"] + a["h"]:.1f}" x2="{x:.1f}" y2="{b["y"]:.1f}" '
                         f'stroke="{_OTHER}" stroke-width="1.5" stroke-dasharray="2 4"/>')
            continue
        x1, y1 = a["x"] + _COL_W, a["y"] + a["h"] / 2
        x2, y2 = b["x"], b["y"] + b["h"] / 2
        # What the hypothesis starts from is drawn lighter than what it rests on, so a line
        # passing the principle column is not read as pointing at a principle.
        color = (_FAINT if edge["kind"] == tb.EDGE_OBSERVED else _INK) if edge.get("grounded") else _FAINT
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                     f'stroke-width="1.3"{dashed}/>')
    for box in boxes.values():
        node, x, y, h = box["node"], box["x"], box["y"], box["h"]
        kind = node["kind"]
        fill, stroke, width, dash, rx = {
            tb.NODE_FACT: (_WHITE, _THIS, 1.5, "", 0),
            tb.NODE_PRINCIPLE: (_BAND_LEFT, _MUTED, 1.2, "", 10),
            tb.NODE_HYPOTHESIS: (_BAND_RIGHT, _INK, 2.6, "", 3),
            tb.NODE_GAP: (_WHITE, _OTHER, 1.5, ' stroke-dasharray="5 3"', 3),
        }[kind]
        parts.append(f'<rect x="{x}" y="{y}" width="{_COL_W}" height="{h}" rx="{rx}" fill="{fill}" '
                     f'stroke="{stroke}" stroke-width="{width}"{dash}/>')
        for i, line in enumerate(box["lines"]):
            parts.append(_text(x + _PAD, y + _PAD + 11 + i * _LINE, line, size=11, fill=_INK))
    parts.append(_text(10, height - 14, words["legend"], size=11, fill=_MUTED))

    title = words["title"]
    by_kind = {k: [_node_label(n, words) for n in nodes if n["kind"] == k] for k in _X}
    summary = (f"{words['fact']}: {'; '.join(by_kind[tb.NODE_FACT])}. "
               f"{words['principle']}: {'; '.join(by_kind[tb.NODE_PRINCIPLE])}. "
               f"{words['hypothesis']}: {'; '.join(by_kind[tb.NODE_HYPOTHESIS])}. "
               f"{words['gap']}: {'; '.join(by_kind[tb.NODE_GAP])}.")
    alt = words["alt"].format(n=len(by_kind[tb.NODE_HYPOTHESIS]), parts=summary)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{height:.0f}" '
           f'viewBox="0 0 {_W} {height:.0f}"><title>{_esc(title)}</title><desc>{_esc(alt)}</desc>'
           f'<rect x="0" y="0" width="{_W}" height="{height:.0f}" fill="{_WHITE}"/>{"".join(parts)}</svg>')
    visual = _finish(KIND_HYPOTHESIS_MAP, title, words["caption"], alt, svg, observation_id)
    rows = [{"name": {tb.NODE_FACT: words["fact"], tb.NODE_PRINCIPLE: words["principle"],
                      tb.NODE_HYPOTHESIS: words["hypothesis"], tb.NODE_GAP: words["gap"]}[n["kind"]],
             "value": _node_label(n, words), "node": n["id"]} for n in nodes]
    data = {"type": "hypothesis_map", "nodes": [dict(n) for n in nodes],
            "edges": [dict(e) for e in brief.get("edges") or ()], "rows": rows}
    digest = hashlib.sha256((observation_id + visual.content_sha256).encode()).hexdigest()[:16]
    return AnswerVisual(
        visual_id=f"vis_{digest}", kind=visual.kind, title=visual.title, caption=visual.caption,
        alt_text=visual.alt_text, svg=visual.svg, observation_id=visual.observation_id,
        content_sha256=visual.content_sha256, data=data)
