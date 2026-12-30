"""Figures the server draws for an answer, from observations it already holds.

The independent-evidence check (``assess_prediction_standing``) leaves a citable
observation behind: a verdict, what each rung of the ladder found, and the
measured values it set against the prediction. Those are the facts a reader needs
most when the predictor or the explainer is wrong, and until now they reached the
reader only through the model's prose. On the benchmark's 60 product answers, 21
reached the researcher without a narrative, and none of the 14 fallbacks carried
the ladder's verdict (docs/results/ladder-benchmark-2026-12-24.md).

So these figures are **a projection of the stored observation, not of the model's
answer**: the same observation gives the same bytes, nothing is written, and a
fallback answer shows them as well as a narrative one does. The model writes no
value, label, axis, colour or caption here; the server reads the observation and
draws it. Design: docs/research/agent-rich-output-2026-12-28.md.

Three rules the drawings keep, each one a way a picture of evidence can mislead:

* A measurement of **this molecule** and a measurement of **another molecule** are
  drawn differently (solid against hollow) and named in words, never by colour alone.
  A neighbour is a proposal; it must not read as a measurement of the compound.
* Colour carries no meaning about toxicity: nothing is red or green. Position
  against the declared cut-off is what says which side a value is on.
* A source that **could not be asked** looks different from one that **was asked
  and held nothing** (ladder rule 3).
"""
from __future__ import annotations

import functools
import hashlib
import html
import json
import logging
import math
import textwrap
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Final, Iterable, Mapping, Sequence
from xml.etree import ElementTree

from ..domain import standing_words
from ..domain.measurement_value import concentration_factors
from .figures import SVG_NS, FigureRejected, sanitize_svg

log = logging.getLogger("toxagent.answer_visuals")

#: Bumped whenever the same observation would be drawn differently.
VISUALS_RENDERER_VERSION: Final = "toxagent-answer-visuals-v2"

#: ``domain.standing.SCHEMA_VERSION``, restated so this module imports no domain
#: code that reaches a provider; a test fails if the two drift.
STANDING_SCHEMA: Final = "evidence-standing-v1"

KIND_LADDER: Final = "ladder_status"
KIND_STRIP: Final = "standing_strip"
KIND_NEIGHBOURS: Final = "neighbour_panel"

# Neutral, non-semantic colours. Blue against amber survives the common forms of
# colour-vision deficiency, and the solid/hollow and shape differences carry the
# same distinctions without it.
_INK: Final = "#1f2937"
_MUTED: Final = "#4b5563"
_FAINT: Final = "#9ca3af"
_GRID: Final = "#e5e7eb"
_THIS: Final = "#1d4ed8"
_OTHER: Final = "#b45309"
_BAND_LEFT: Final = "#e0e7ff"
_BAND_RIGHT: Final = "#f3f4f6"
_WHITE: Final = "#ffffff"

_WIDTH: Final = 640


@dataclass(frozen=True, slots=True)
class AnswerVisual:
    visual_id: str
    kind: str
    title: str
    caption: str
    alt_text: str
    svg: str
    observation_id: str
    content_sha256: str
    renderer_version: str = VISUALS_RENDERER_VERSION
    media_type: str = "image/svg+xml"
    #: The data the figure is drawn from, typed, for a client that draws it itself (themed,
    #: responsive, with a cut-off the reader can move). ``None`` for a figure that is only a
    #: picture. The SVG stays: it is what a report embeds and what a client falls back to.
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "visual_id": self.visual_id, "kind": self.kind, "title": self.title,
            "caption": self.caption, "alt_text": self.alt_text, "svg": self.svg,
            "observation_id": self.observation_id, "content_sha256": self.content_sha256,
            "renderer_version": self.renderer_version, "media_type": self.media_type,
            "data": self.data,
        }


# ── choosing the observation ──────────────────────────────────────────────────

def standing_observation(observations: Iterable[Any], cited_ids: frozenset[str]):
    """The check an answer is about: the one its claims cite, else the run's latest.

    A run can call the check twice (a refresh, or again with transcribed numbers);
    the figure follows the observation the answer actually cites, so it cannot
    show a state the answer does not rest on.
    """
    checks = [o for o in observations if o.schema_version == STANDING_SCHEMA]
    pool = [o for o in checks if o.id in cited_ids] or checks
    return max(pool, key=lambda o: o.created_at) if pool else None


# ── small drawing helpers ─────────────────────────────────────────────────────

def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _text(x: float, y: float, content: Any, *, size: float = 12, weight: str = "normal",
          fill: str = _INK, anchor: str = "start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="sans-serif" font-size="{size:g}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{_esc(content)}</text>')


def _fit(content: str, width: float, size: float, *, floor: float = 9.0) -> float:
    """The largest font size, down to ``floor``, at which ``content`` is expected to fit
    ``width``. Sans-serif averages about 0.56 em a character; a sentence that is still too
    wide at the floor is the caller's to shorten."""
    return max(floor, min(size, width / (max(len(content), 1) * 0.56)))


def _wrapped(x: float, y: float, content: str, *, width_chars: int, size: float = 12,
             line_height: float = 16, fill: str = _INK, weight: str = "normal",
             anchor: str = "start") -> tuple[str, float]:
    """Wrapped text and the y of the line after it. ``width_chars`` is an upper bound: the
    line is also kept inside the figure at this font size, which a character count alone
    does not do once the text is in another language."""
    room = int((_WIDTH - 20 - x) / (size * 0.56))
    lines = textwrap.wrap(content, width=max(20, min(width_chars, room))) or [""]
    parts = [_text(x, y + i * line_height, line, size=size, fill=fill, weight=weight,
                   anchor=anchor) for i, line in enumerate(lines)]
    return "".join(parts), y + len(lines) * line_height


def _canvas(height: float, title: str, description: str, body: str) -> str:
    return (f'<svg xmlns="{SVG_NS}" width="{_WIDTH}" height="{height:.0f}" '
            f'viewBox="0 0 {_WIDTH} {height:.0f}">'
            f"<title>{_esc(title)}</title><desc>{_esc(description)}</desc>"
            f'<rect x="0" y="0" width="{_WIDTH}" height="{height:.0f}" fill="{_WHITE}"/>'
            f"{body}</svg>")


def _finish(kind: str, title: str, caption: str, alt_text: str, svg: str,
            observation_id: str) -> AnswerVisual:
    cleaned = sanitize_svg(svg)
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    return AnswerVisual(
        visual_id=f"vis_{hashlib.sha256((kind + digest).encode()).hexdigest()[:16]}",
        kind=kind, title=title, caption=caption, alt_text=alt_text, svg=cleaned,
        observation_id=observation_id, content_sha256=digest,
    )


# ── units ─────────────────────────────────────────────────────────────────────

_FACTORS: Final[dict[str, float]] = {u: float(f) for u, f in concentration_factors().items()}


def _to_nm(value: float | None, unit: str | None) -> float | None:
    """A value in nanomolar, or ``None`` when the unit is not a concentration the
    table knows. Never a guess: an unplaceable value is left off the chart and the
    caption says how many."""
    if value is None or not unit or value <= 0:
        return None
    for key in (unit, unit.replace("μ", "µ"), unit.replace("µ", "u"), unit.replace("μ", "u")):
        if key in _FACTORS:
            return value * _FACTORS[key]
    return None


def _reading_nm(reading: Mapping[str, Any]) -> float | None:
    exact = reading.get("value_nM")
    if isinstance(exact, (int, float)) and exact > 0:
        return float(exact)
    value = reading.get("value")
    return _to_nm(float(value), reading.get("unit")) if isinstance(value, (int, float)) else None


def _nm_label(nm: float) -> str:
    if nm >= 1e6:
        return f"{nm / 1e6:g} mM"
    if nm >= 1e3:
        return f"{nm / 1e3:g} µM"
    return f"{nm:g} nM"


def _nm_short(nm: float) -> str:
    """Three significant digits, for a value shown as a label: ``7.94 µM``, not ``7.9433 µM``."""
    if nm >= 1e6:
        return f"{nm / 1e6:.3g} mM"
    if nm >= 1e3:
        return f"{nm / 1e3:.3g} µM"
    return f"{nm:.3g} nM"


def _stated(reading: Mapping[str, Any]) -> str:
    """The value as its source wrote it, with its relation: ``< 10 µM``."""
    relation = reading.get("relation") or "="
    written = reading.get("written")
    unit = reading.get("unit") or ""
    if written in (None, ""):
        return ""
    prefix = "" if relation == "=" else f"{relation} "
    return f"{prefix}{written} {unit}".strip()


# ── words ─────────────────────────────────────────────────────────────────────
#
# Every sentence a figure shows comes from this table, in the session's language.
# "blocker" and "non-blocker" stay as written: they are the product's own label
# values, shown the same way everywhere else.

_WORDS: Final[dict[str, dict[str, str]]] = {
    "en": {
        "ladder.title": "What the independent-evidence check found",
        "ladder.banner": "Evidence verdict: {verdict}",
        "ladder.undetermined": "Undetermined: {why}.",
        "ladder.leads": " There are leads from other molecules or other kinds of record; none of "
                        "them verifies this molecule.",
        "unchecked.label": "not checked",
        "unchecked.sentence": "This is the model's prediction. It has not been checked against "
                              "outside sources.",
        "ladder.values": "{count} value(s): {active} below the cut-off, {inactive} at or above, {unsettled} unsettled",
        "ladder.statements": "{n} statement(s) or record(s) in another readout",
        "ladder.refs": "{n} document(s) retrieved; not judged by the server",
        "ladder.mode": "Mode: {mode}, {meaning}.",
        "ladder.origins": "Independent documents behind the measurements: {n}.",
        "ladder.footer": "This diagram restates what the check found; it adds no measurement.",
        "ladder.caption": "Where the check looked and what each place held. Filled: found. Open: searched, nothing usable. Dashed with a question mark: could not be asked, which says nothing about whether evidence exists. Only a comparable measurement of this molecule can set the verdict.",
        "ladder.alt": "Diagram of the independent-evidence check for the declared cut-off {cutoff}. Verdict: {verdict}. {sentence} Rungs: {rungs}. Mode: {mode}.",
        "strip.title": "Prediction against measured values",
        "strip.heading": "Prediction against measured IC50 values",
        "strip.subtitle": "Model: {label}{score}. Cut-off: IC50 below {cutoff} counts as blocker.",
        "strip.score": " (score {score}, uncalibrated)",
        "strip.prediction": "Prediction",
        "strip.blocker_side": "blocker side",
        "strip.non_blocker_side": "non-blocker side",
        "strip.model_side": "the model predicts this side",
        "strip.this": "This molecule",
        "strip.this_sub": "(measured)",
        "strip.other": "Similar molecules",
        "strip.other_sub": "(measured; a proposal)",
        "strip.no_this": "no comparable measurement was found",
        "strip.no_other": "none found",
        "strip.cutoff": "cut-off {cutoff}",
        "strip.axis": "IC50, log scale",
        "strip.legend_this": "measured for this molecule",
        "strip.legend_other": "measured for another molecule",
        "strip.legend_bound": "a bound (< or >), not a point",
        "strip.range": "{n} values, from {low} to {high}",
        "strip.caption": "The model's predicted label set against measured IC50 values. Solid markers are measured for this molecule; hollow markers are measured for other molecules and are a proposal, not a measurement of this one. A triangle is a bound, not a point value. Each value is shown as its source wrote it.",
        "strip.skipped": " {n} value(s) in a unit the chart cannot place is not drawn.",
        "strip.alt": "Log-scale chart of measured hERG IC50 values against the declared cut-off of {cutoff}. The model predicts {side}. Measured for this molecule: {mine}. Measured for other, similar molecules: {other}.",
        "strip.alt_none": "none found",
        "strip.alt_other": "{n} value(s)",
        "strip.alt_other_range": "{n} value(s), similarity {low} to {high}",
        "strip.tooltip_similarity": " (similarity {value})",
        "nb.title": "Similar molecules with a measurement",
        "nb.heading": "This molecule beside similar molecules that were measured",
        "nb.note": "These are other molecules. Their values are a proposal about this one, never a measurement of it.",
        "nb.this": "This molecule",
        "nb.similarity": "similarity {value}",
        "nb.side.active": "on the blocker side",
        "nb.side.inactive": "on the non-blocker side",
        "nb.side.unsettled": "side unsettled by its bound",
        "nb.side.mixed": "values on both sides",
        "nb.undrawn": "structure not drawn",
        "nb.more": " {n} more molecule(s) are not shown.",
        "nb.caption": "Structures are drawn from SMILES by the predictor service. The similarity and every value are as ChEMBL recorded them for each molecule. Other molecules' values are a proposal about this one, never a measurement of it.",
        "nb.alt": "This molecule beside {n} similar molecule(s) that have a measured hERG value. {items}",
        "nb.alt_item": "{name}: similarity {sim}, {values}.",
        "chart.lane.this": "This molecule (measured)",
        "chart.lane.nearby": "Similar molecules (measured; a proposal)",
        "chart.lane.other": "This molecule, other readouts (not comparable)",
        "chart.lane.reference": "Known drugs (ChEMBL median; for orientation only)",
        "chart.side.below": "blocker side",
        "chart.side.above": "non-blocker side",
        "chart.axis": "IC50, log scale",
        "chart.cutoff": "cut-off {cutoff}",
        "chart.slider": "Try another cut-off (to look only; the system's verdict still uses {cutoff})",
        "chart.reset": "Back to {cutoff}",
        "chart.counts": "At {cutoff}: {below} below, {above} at or above, {unsettled} unsettled",
        "chart.no_values": "no comparable measurement was found",
        "chart.unplaced": "No number to draw: {items}",
        "chart.no_value": "{readout}, no value stated",
        "chart.reference_note": "Known drugs: the median hERG IC50 in ChEMBL ({release}), one value per document. Assays disagree by orders of magnitude, so the range is shown; this places a molecule, it does not measure it.",
        "chart.bound_note": "An arrow is a bound (< or >), not a point value.",
        "chart.documents": "{n} document(s)",
    },
    "vi": {
        "ladder.title": "Kiểm tra bằng chứng độc lập đã tìm thấy gì",
        "ladder.banner": "Kết luận của bằng chứng độc lập: {verdict}",
        "ladder.undetermined": "Chưa xác định: {why}.",
        "ladder.leads": " Có đầu mối tham khảo từ chất gần giống hoặc bản ghi khác loại; chưa có "
                        "gì xác minh được chính phân tử này.",
        "unchecked.label": "chưa đối chiếu",
        "unchecked.sentence": "Đây là dự đoán của mô hình. Chưa kiểm tra bằng nguồn ngoài.",
        "ladder.values": "{count} giá trị: {active} dưới ngưỡng, {inactive} từ ngưỡng trở lên, {unsettled} chưa phân định",
        "ladder.statements": "{n} phát biểu hoặc bản ghi ở phép đo khác",
        "ladder.refs": "{n} tài liệu đã lấy; máy chủ không đánh giá",
        "ladder.mode": "Chế độ: {mode}, {meaning}.",
        "ladder.origins": "Số tài liệu độc lập đứng sau các phép đo: {n}.",
        "ladder.footer": "Sơ đồ này chỉ nhắc lại kết quả lần kiểm tra; nó không thêm phép đo nào.",
        "ladder.caption": "Nơi lần kiểm tra đã tìm và mỗi nơi có gì. Tô kín: tìm thấy. Vòng rỗng: đã tìm, không có gì dùng được. Vòng nét đứt có dấu hỏi: không hỏi được, nghĩa là chưa nói được gì về việc có bằng chứng hay không. Chỉ một phép đo so sánh được của chính phân tử này mới đặt được kết luận.",
        "ladder.alt": "Sơ đồ kiểm tra bằng chứng độc lập với ngưỡng đã khai báo {cutoff}. Kết luận: {verdict}. {sentence} Các bậc: {rungs}. Chế độ: {mode}.",
        "strip.title": "Dự đoán đối chiếu với giá trị đã đo",
        "strip.heading": "Dự đoán so với các giá trị IC50 đã đo",
        "strip.subtitle": "Mô hình: {label}{score}. Ngưỡng: IC50 dưới {cutoff} tính là blocker.",
        "strip.score": " (điểm {score}, chưa hiệu chuẩn)",
        "strip.prediction": "Dự đoán",
        "strip.blocker_side": "phía blocker",
        "strip.non_blocker_side": "phía non-blocker",
        "strip.model_side": "mô hình dự đoán phía này",
        "strip.this": "Chính phân tử này",
        "strip.this_sub": "(đã đo)",
        "strip.other": "Phân tử tương tự",
        "strip.other_sub": "(đã đo; chỉ là gợi ý)",
        "strip.no_this": "chưa có phép đo so sánh được",
        "strip.no_other": "không có",
        "strip.cutoff": "ngưỡng {cutoff}",
        "strip.axis": "IC50, thang log",
        "strip.legend_this": "đo trên chính phân tử này",
        "strip.legend_other": "đo trên phân tử khác",
        "strip.legend_bound": "cận (< hoặc >), không phải điểm",
        "strip.range": "{n} giá trị, từ {low} đến {high}",
        "strip.caption": "Nhãn mô hình dự đoán đặt cạnh các giá trị IC50 đã đo. Dấu đặc: đo trên chính phân tử này. Dấu rỗng: đo trên phân tử khác, chỉ là gợi ý, không phải phép đo của phân tử này. Hình tam giác là một cận, không phải giá trị điểm. Mỗi giá trị được ghi đúng như nguồn viết.",
        "strip.skipped": " {n} giá trị có đơn vị mà biểu đồ không đặt được nên không được vẽ.",
        "strip.alt": "Biểu đồ thang log các giá trị IC50 hERG đã đo so với ngưỡng đã khai báo {cutoff}. Mô hình dự đoán {side}. Đã đo trên chính phân tử này: {mine}. Đã đo trên các phân tử tương tự khác: {other}.",
        "strip.alt_none": "không có",
        "strip.alt_other": "{n} giá trị",
        "strip.alt_other_range": "{n} giá trị, độ tương đồng từ {low} đến {high}",
        "strip.tooltip_similarity": " (độ tương đồng {value})",
        "nb.title": "Phân tử tương tự đã được đo",
        "nb.heading": "Phân tử đang xét cạnh các phân tử tương tự đã được đo",
        "nb.note": "Đây là các phân tử khác. Giá trị của chúng chỉ là gợi ý về phân tử này, không phải phép đo của nó.",
        "nb.this": "Chính phân tử này",
        "nb.similarity": "độ tương đồng {value}",
        "nb.side.active": "ở phía blocker",
        "nb.side.inactive": "ở phía non-blocker",
        "nb.side.unsettled": "cận chưa phân định được phía",
        "nb.side.mixed": "giá trị ở cả hai phía",
        "nb.undrawn": "chưa vẽ được cấu trúc",
        "nb.more": " Còn {n} phân tử khác không được hiển thị.",
        "nb.caption": "Cấu trúc do dịch vụ dự đoán vẽ từ SMILES. Độ tương đồng và mọi giá trị đúng như ChEMBL ghi cho từng phân tử. Giá trị của phân tử khác chỉ là gợi ý về phân tử này, không phải phép đo của nó.",
        "nb.alt": "Phân tử đang xét cạnh {n} phân tử tương tự có giá trị hERG đã đo. {items}",
        "nb.alt_item": "{name}: độ tương đồng {sim}, {values}.",
        "chart.lane.this": "Chính phân tử này (đã đo)",
        "chart.lane.nearby": "Phân tử tương tự (đã đo; chỉ là gợi ý)",
        "chart.lane.other": "Chính phân tử này, phép đo khác (không so sánh được)",
        "chart.lane.reference": "Thuốc đã biết (trung vị ChEMBL; chỉ để định vị)",
        "chart.side.below": "phía blocker",
        "chart.side.above": "phía non-blocker",
        "chart.axis": "IC50, thang log",
        "chart.cutoff": "ngưỡng {cutoff}",
        "chart.slider": "Thử ngưỡng khác (chỉ để xem; kết luận của hệ thống vẫn dùng {cutoff})",
        "chart.reset": "Về {cutoff}",
        "chart.counts": "Ở ngưỡng {cutoff}: {below} dưới ngưỡng, {above} từ ngưỡng trở lên, {unsettled} chưa phân định",
        "chart.no_values": "chưa có phép đo so sánh được",
        "chart.unplaced": "Không có số để vẽ: {items}",
        "chart.no_value": "{readout}, không ghi giá trị",
        "chart.reference_note": "Thuốc đã biết: trung vị IC50 hERG trong ChEMBL ({release}), mỗi tài liệu một giá trị. Các thử nghiệm khác nhau lệch nhau nhiều bậc nên có hiển thị khoảng; hình này định vị một phân tử, không đo nó.",
        "chart.bound_note": "Mũi tên là một cận (< hoặc >), không phải giá trị điểm.",
        "chart.documents": "{n} tài liệu",
    },
}



# The words for the ladder's own vocabulary (rungs, states, reasons, modes, verdicts and the
# sentence a verdict means) live in one place, shared with the stored observation, so a figure and
# an answer never name the same thing differently.
for _language, _table in _WORDS.items():
    _table.update(standing_words.flat_labels(_language))

def _w(language: str, key: str, **values: Any) -> str:
    table = _WORDS.get(language) or _WORDS["en"]
    return table[key].format(**values) if values else table[key]


def _cutoff(payload: Mapping[str, Any]) -> tuple[float | None, str]:
    prediction = payload.get("prediction") or {}
    value, unit = prediction.get("active_below"), prediction.get("unit") or ""
    if not isinstance(value, (int, float)):
        return None, ""
    return _to_nm(float(value), unit), f"{float(value):g} {unit}".strip()


def _findings(payload: Mapping[str, Any], rung: str) -> list[dict[str, Any]]:
    return [dict(f) for f in ((payload.get("rungs") or {}).get(rung) or {}).get("findings") or ()]


# ── figure 1: the ladder ──────────────────────────────────────────────────────

def _verdict_text(verdict: str, language: str) -> str:
    return _w(language, f"verdict.{verdict}") if f"verdict.{verdict}" in _WORDS["en"] else verdict


def _verdict_sentence(payload: Mapping[str, Any], language: str) -> str:
    """What the verdict means, or why there is none: the sentence under the banner."""
    verdict = str(payload.get("verdict") or "undetermined")
    if verdict == "undetermined":
        why = str(payload.get("why_undetermined") or "")
        key = f"why.{why}" if f"why.{why}" in _WORDS["en"] else "why.default"
        sentence = _w(language, "ladder.undetermined", why=_w(language, key))
        # Nothing about this molecule, but something about others or in another
        # kind of record: said, because "nothing was found" would be false.
        if why == "no_direct_measurement" and payload.get("mode") == "indirect":
            sentence += _w(language, "ladder.leads")
        return sentence
    key = f"verdict.sentence.{verdict}"
    return _w(language, key) if key in _WORDS["en"] else ""



def _glyph(state: str, cx: float, cy: float) -> str:
    if state == "found":
        return f'<circle cx="{cx}" cy="{cy}" r="7" fill="{_INK}"/>'
    if state == "empty":
        return f'<circle cx="{cx}" cy="{cy}" r="7" fill="{_WHITE}" stroke="{_INK}" stroke-width="2"/>'
    if state == "unavailable":
        return (f'<circle cx="{cx}" cy="{cy}" r="7" fill="{_WHITE}" stroke="{_INK}" '
                f'stroke-width="2" stroke-dasharray="3 2"/>'
                + _text(cx, cy + 4, "?", size=11, weight="bold", anchor="middle"))
    return (f'<line x1="{cx - 6}" y1="{cy}" x2="{cx + 6}" y2="{cy}" stroke="{_FAINT}" '
            f'stroke-width="2"/>')


def _rung_detail(payload: Mapping[str, Any], rung: str, language: str) -> str:
    body = (payload.get("rungs") or {}).get(rung) or {}
    summary = body.get("summary")
    if summary:
        return _w(language, "ladder.values", count=summary.get("count", 0),
                  active=summary.get("active", 0), inactive=summary.get("inactive", 0),
                  unsettled=summary.get("unsettled", 0))
    if body.get("statements"):
        return _w(language, "ladder.statements", n=len(body["statements"]))
    if body.get("refs"):
        return _w(language, "ladder.refs", n=len(body["refs"]))
    return ""


_RUNGS: Final = ("measured_here", "recorded_here", "measured_nearby", "mechanism")


def _ladder(payload: Mapping[str, Any], observation_id: str, language: str) -> AnswerVisual:
    verdict = str(payload.get("verdict") or "undetermined")
    mode = str(payload.get("mode") or "none")
    _, cutoff_text = _cutoff(payload)
    verdict_text = _verdict_text(verdict, language)
    sentence = _verdict_sentence(payload, language)

    body = [f'<rect x="12" y="12" width="{_WIDTH - 24}" height="74" rx="6" fill="{_BAND_RIGHT}" '
            f'stroke="{_INK}" stroke-width="1.5"/>',
            _text(26, 38, _w(language, "ladder.banner", verdict=verdict_text), size=16,
                  weight="bold")]
    lines, _ = _wrapped(26, 58, sentence, width_chars=88, size=12, fill=_MUTED)
    body.append(lines)

    y = 112.0
    for rung in _RUNGS:
        state = str(((payload.get("rungs") or {}).get(rung) or {}).get("state") or "not_run")
        body.append(_text(24, y + 5, _w(language, f"rung.{rung}"), size=13, weight="bold"))
        body.append(f'<line x1="24" y1="{y + 30}" x2="{_WIDTH - 24}" y2="{y + 30}" '
                    f'stroke="{_GRID}" stroke-width="1"/>')
        body.append(_glyph(state, 292, y))
        body.append(_text(308, y + 4, _w(language, f"state.{state}") if f"state.{state}" in _WORDS["en"]
                          else state, size=12))
        detail = _rung_detail(payload, rung, language)
        if detail:
            body.append(_text(24, y + 21, detail, size=11, fill=_MUTED))
        y += 54
    body.append(_text(24, y + 6, _w(language, "ladder.mode", mode=mode,
                                    meaning=_w(language, f"mode.{mode}")
                                    if f"mode.{mode}" in _WORDS["en"] else ""),
                      size=12, fill=_MUTED))
    body.append(_text(24, y + 24, _w(language, "ladder.origins",
                                     n=payload.get("independent_origins", 0)),
                      size=12, fill=_MUTED))
    body.append(_text(24, y + 46, _w(language, "ladder.footer"), size=11, fill=_MUTED))
    height = y + 62

    title = _w(language, "ladder.title")
    rungs = ", ".join(
        f"{_w(language, f'rung.{r}').lower()}: "
        f"{_w(language, 'state.' + str(((payload.get('rungs') or {}).get(r) or {}).get('state') or 'not_run'))}"
        for r in _RUNGS)
    alt = _w(language, "ladder.alt", cutoff=cutoff_text, verdict=verdict_text, sentence=sentence,
             rungs=rungs, mode=mode)
    return _finish(KIND_LADDER, title, _w(language, "ladder.caption"), alt,
                   _canvas(height, title, alt, "".join(body)), observation_id)


# ── figure 2: the prediction against measured values ──────────────────────────

_LEFT, _RIGHT = 156.0, 28.0
_PLOT_W = _WIDTH - _LEFT - _RIGHT


@dataclass(frozen=True)
class _Mark:
    nm: float
    relation: str
    stated: str
    similarity: float | None
    ref: str


def _marks(readings: Sequence[Mapping[str, Any]]) -> tuple[list[_Mark], int]:
    drawn, skipped = [], 0
    for reading in readings:
        nm = _reading_nm(reading)
        if nm is None:
            skipped += 1
            continue
        drawn.append(_Mark(nm, str(reading.get("relation") or "="), _stated(reading),
                           reading.get("similarity"), str(reading.get("ref") or "")))
    return sorted(drawn, key=lambda m: m.nm), skipped


def _marker(mark: _Mark, x: float, y: float, *, mine: bool, language: str) -> str:
    tooltip = mark.stated + (
        _w(language, "strip.tooltip_similarity", value=f"{mark.similarity:.2f}")
        if mark.similarity is not None else "")
    fill = _THIS if mine else _WHITE
    stroke = _WHITE if mine else _OTHER
    cls = "this-molecule" if mine else "other-molecule"
    common = f'fill="{fill}" stroke="{stroke}" stroke-width="{1 if mine else 2}"'
    # The flat edge sits on the bound; the tip points the way the true value may lie.
    if mark.relation in ("<", "<=", "≤"):
        points = f"{x - 10:.1f},{y:.1f} {x:.1f},{y - 6:.1f} {x:.1f},{y + 6:.1f}"
        return (f'<polygon class="{cls}-bound" points="{points}" {common}>'
                f"<title>{_esc(tooltip)}</title></polygon>")
    if mark.relation in (">", ">=", "≥"):
        points = f"{x + 10:.1f},{y:.1f} {x:.1f},{y - 6:.1f} {x:.1f},{y + 6:.1f}"
        return (f'<polygon class="{cls}-bound" points="{points}" {common}>'
                f"<title>{_esc(tooltip)}</title></polygon>")
    return (f'<circle class="{cls}" cx="{x:.1f}" cy="{y:.1f}" r="5.5" {common}>'
            f"<title>{_esc(tooltip)}</title></circle>")


def _lanes(positions: Sequence[float], gap: float = 14.0) -> list[int]:
    """The first lane each mark fits in without touching the one before it."""
    ends: list[float] = []
    lanes = []
    for x in positions:
        for index, end in enumerate(ends):
            if x - end >= gap:
                ends[index] = x
                lanes.append(index)
                break
        else:
            ends.append(x)
            lanes.append(len(ends) - 1)
    return lanes


def _strip(payload: Mapping[str, Any], observation_id: str, language: str) -> AnswerVisual | None:
    cutoff_nm, cutoff_text = _cutoff(payload)
    mine, skipped_mine = _marks(_findings(payload, "measured_here"))
    other, skipped_other = _marks(_findings(payload, "measured_nearby"))
    if cutoff_nm is None or not (mine or other):
        return None
    skipped = skipped_mine + skipped_other

    values = [m.nm for m in (*mine, *other)] + [cutoff_nm]
    low = min(math.floor(math.log10(min(values))), math.floor(math.log10(cutoff_nm)) - 1)
    high = max(math.ceil(math.log10(max(values))), math.ceil(math.log10(cutoff_nm)) + 1)
    while high - low < 3:
        low, high = low - 1, high + 1

    def x_of(nm: float) -> float:
        return _LEFT + (math.log10(nm) - low) / (high - low) * _PLOT_W

    predicted = payload.get("predictor") or {}
    active = bool((payload.get("prediction") or {}).get("active"))
    label = str(predicted.get("label") or ("blocker" if active else "non_blocker")).replace("_", "-")
    score = predicted.get("probability_blocker")
    cut_x = x_of(cutoff_nm)

    body = [_text(20, 26, _w(language, "strip.heading"), size=15, weight="bold")]
    score_text = (_w(language, "strip.score", score=f"{score:.2f}")
                  if isinstance(score, (int, float)) else "")
    text, after_subtitle = _wrapped(20, 46, _w(language, "strip.subtitle", label=label,
                                               score=score_text, cutoff=cutoff_text),
                                    width_chars=98, size=11.5, fill=_MUTED)
    body.append(text)

    band_y, band_h = max(72.0, after_subtitle + 10), 38.0
    for left_side in (True, False):
        x0, x1 = (_LEFT, cut_x) if left_side else (cut_x, _LEFT + _PLOT_W)
        predicted_side = left_side == active
        body.append(f'<rect x="{x0:.1f}" y="{band_y}" width="{x1 - x0:.1f}" height="{band_h}" '
                    f'fill="{_BAND_LEFT if left_side else _BAND_RIGHT}" '
                    f'stroke="{_INK if predicted_side else "none"}" '
                    f'stroke-width="{2 if predicted_side else 0}"/>')
        mid = (x0 + x1) / 2
        side_label = _w(language, "strip.blocker_side" if left_side else "strip.non_blocker_side")
        body.append(_text(mid, band_y + 16, side_label,
                          size=_fit(side_label, x1 - x0 - 12, 11.5), weight="bold", anchor="middle"))
        if predicted_side:
            note = _w(language, "strip.model_side")
            body.append(_text(mid, band_y + 31, note, size=_fit(note, x1 - x0 - 12, 10.5),
                              fill=_MUTED, anchor="middle"))
    body.append(_text(_LEFT - 12, band_y + 24, _w(language, "strip.prediction"), size=12,
                      weight="bold", anchor="end"))

    lane_h = 18.0
    mine_top = band_y + band_h + 16
    crowded = len(mine) > 4
    mine_positions = [x_of(m.nm) for m in mine]
    mine_lanes = _lanes(mine_positions, gap=13.0) if crowded else [0] * len(mine)
    mine_lane_count = (max(mine_lanes) + 1) if mine_lanes else 1
    mine_h = (30 + mine_lane_count * 16 + 22) if crowded else 66
    mine_y = mine_top + (22 if crowded else 34)
    mid_y = mine_top + mine_h / 2
    body.append(_text(_LEFT - 12, mid_y, _w(language, "strip.this"), size=12, weight="bold",
                      anchor="end"))
    body.append(_text(_LEFT - 12, mid_y + 15, _w(language, "strip.this_sub"), size=11,
                      fill=_MUTED, anchor="end"))
    if mine:
        for index, mark in enumerate(mine):
            x = mine_positions[index]
            y = mine_y + mine_lanes[index] * 16
            body.append(_marker(mark, x, y, mine=True, language=language))
            if not crowded:
                above = index % 2 == 0
                anchor_x = min(max(x, _LEFT + 30), _LEFT + _PLOT_W - 30)
                body.append(_text(anchor_x, y - 12 if above else y + 22, mark.stated,
                                  size=11, fill=_THIS, anchor="middle"))
        if crowded:
            summary = _w(language, "strip.range", n=len(mine), low=mine[0].stated, high=mine[-1].stated)
            body.append(_text(_LEFT + _PLOT_W / 2, mine_y + mine_lane_count * 16 + 8, summary,
                              size=_fit(summary, _PLOT_W, 11), fill=_THIS, anchor="middle"))
    else:
        body.append(_text(_LEFT + 8, mine_y + 4, _w(language, "strip.no_this"), size=11,
                          fill=_MUTED))
    mine_bottom = mine_top + mine_h

    other_top = mine_bottom + 8
    positions = [x_of(m.nm) for m in other]
    lanes = _lanes(positions)
    lane_count = (max(lanes) + 1) if lanes else 1
    other_h = 22 + lane_count * lane_h
    body.append(_text(_LEFT - 12, other_top + other_h / 2 - 2, _w(language, "strip.other"),
                      size=12, weight="bold", anchor="end"))
    body.append(_text(_LEFT - 12, other_top + other_h / 2 + 13, _w(language, "strip.other_sub"),
                      size=11, fill=_MUTED, anchor="end"))
    if other:
        for mark, x, lane in zip(other, positions, lanes):
            body.append(_marker(mark, x, other_top + 16 + lane * lane_h, mine=False,
                                language=language))
    else:
        body.append(_text(_LEFT + 8, other_top + 18, _w(language, "strip.no_other"), size=11,
                          fill=_MUTED))

    axis_y = other_top + other_h + 6
    body.append(f'<line x1="{_LEFT}" y1="{axis_y}" x2="{_LEFT + _PLOT_W}" y2="{axis_y}" '
                f'stroke="{_MUTED}" stroke-width="1.5"/>')
    for exponent in range(low, high + 1):
        x = x_of(10.0 ** exponent)
        body.append(f'<line x1="{x:.1f}" y1="{band_y + band_h}" x2="{x:.1f}" y2="{axis_y}" '
                    f'stroke="{_GRID}" stroke-width="1"/>')
        body.append(f'<line x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 6}" '
                    f'stroke="{_MUTED}" stroke-width="1.5"/>')
        body.append(_text(x, axis_y + 20, _nm_label(10.0 ** exponent), size=11, fill=_MUTED,
                          anchor="middle"))
    body.append(f'<line class="cutoff" x1="{cut_x:.1f}" y1="{band_y}" x2="{cut_x:.1f}" '
                f'y2="{axis_y}" stroke="{_INK}" stroke-width="2" stroke-dasharray="6 4"/>')
    body.append(_text(cut_x, band_y - 6, _w(language, "strip.cutoff", cutoff=cutoff_text),
                      size=11, weight="bold", anchor="middle"))
    body.append(_text(_LEFT + _PLOT_W / 2, axis_y + 38, _w(language, "strip.axis"), size=11,
                      fill=_MUTED, anchor="middle"))

    legend = [
        ("this", _w(language, "strip.legend_this")),
        ("other", _w(language, "strip.legend_other")),
        ("bound", _w(language, "strip.legend_bound")),
    ]
    legend_y, cursor = axis_y + 62, 28.0
    for kind, label in legend:
        width = 26 + len(label) * 5.9
        if cursor + width > _WIDTH - 16 and cursor > 28:
            cursor, legend_y = 28.0, legend_y + 20
        if kind == "this":
            body.append(f'<circle cx="{cursor}" cy="{legend_y}" r="5.5" fill="{_THIS}" stroke="{_WHITE}"/>')
        elif kind == "other":
            body.append(f'<circle cx="{cursor}" cy="{legend_y}" r="5.5" fill="{_WHITE}" '
                        f'stroke="{_OTHER}" stroke-width="2"/>')
        else:
            body.append(f'<polygon points="{cursor - 5:.1f},{legend_y} {cursor + 5:.1f},{legend_y - 6} '
                        f'{cursor + 5:.1f},{legend_y + 6}" fill="{_WHITE}" stroke="{_MUTED}" '
                        f'stroke-width="1.5"/>')
        body.append(_text(cursor + 12, legend_y + 4, label, size=11))
        cursor += width + 14
    height = legend_y + 22

    title = _w(language, "strip.title")
    side = "blocker" if active else "non-blocker"
    mine_text = (
        _w(language, "strip.range", n=len(mine), low=mine[0].stated, high=mine[-1].stated)
        if len(mine) > 6 else "; ".join(m.stated for m in mine)
    ) or _w(language, "strip.alt_none")
    similarities = [m.similarity for m in other if m.similarity is not None]
    if not other:
        other_text = _w(language, "strip.alt_none")
    elif similarities:
        other_text = _w(language, "strip.alt_other_range", n=len(other),
                        low=f"{min(similarities):.2f}", high=f"{max(similarities):.2f}")
    else:
        other_text = _w(language, "strip.alt_other", n=len(other))
    alt = _w(language, "strip.alt", cutoff=cutoff_text, side=side, mine=mine_text, other=other_text)
    caption = _w(language, "strip.caption") + (
        _w(language, "strip.skipped", n=skipped) if skipped else "")
    return _finish(KIND_STRIP, title, caption, alt, _canvas(height, title, alt, "".join(body)),
                   observation_id)


# ── figure 3: this molecule beside its measured neighbours ────────────────────

#: Draws one structure: SMILES in, an SVG document out, or ``None`` when it cannot.
Depict = Callable[[str], Awaitable["str | None"]]

_CELL_W, _CELL_H, _GAP = 192.0, 212.0, 8.0
_MAX_NEIGHBOURS = 5


def _embed(svg: str, x: float, y: float, width: float, height: float) -> str | None:
    """A drawn structure, placed at ``x, y`` and scaled to fit ``width`` by ``height``.

    The drawing is parsed rather than pasted: only what survives parsing is put in
    the figure, and the whole figure is sanitized again afterwards."""
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return None
    if root.tag.rsplit("}", 1)[-1] != "svg":
        return None
    if not root.get("viewBox"):
        try:
            w = float(str(root.get("width", "")).removesuffix("px"))
            h = float(str(root.get("height", "")).removesuffix("px"))
        except ValueError:
            return None
        root.set("viewBox", f"0 0 {w:g} {h:g}")
    for name, value in (("x", x), ("y", y), ("width", width), ("height", height)):
        root.set(name, f"{value:.1f}")
    root.set("preserveAspectRatio", "xMidYMid meet")
    ElementTree.register_namespace("", SVG_NS)
    return ElementTree.tostring(root, encoding="unicode")


def _group_neighbours(payload: Mapping[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for finding in _findings(payload, "measured_nearby"):
        if finding.get("smiles") and finding.get("molecule"):
            groups.setdefault(str(finding["molecule"]), []).append(finding)

    def closeness(item: tuple[str, list[dict[str, Any]]]) -> tuple[float, str]:
        return (-max(float(f.get("similarity") or 0) for f in item[1]), item[0])

    return sorted(groups.items(), key=closeness)


def _side_key(findings: Sequence[Mapping[str, Any]]) -> str:
    sides = {str(f.get("side")) for f in findings}
    if sides == {"active"}:
        return "nb.side.active"
    if sides == {"inactive"}:
        return "nb.side.inactive"
    if sides == {"unsettled"}:
        return "nb.side.unsettled"
    return "nb.side.mixed"


async def _draw(depict: Depict, smiles: str) -> str | None:
    try:
        return await depict(smiles)
    except Exception:  # noqa: BLE001 - a structure that cannot be drawn is a blank cell, not a failure
        log.warning("could not draw a structure for the neighbour panel", exc_info=True)
        return None


async def _neighbour_panel(payload: Mapping[str, Any], observation_id: str, language: str,
                           query_smiles: str | None, depict: Depict | None) -> AnswerVisual | None:
    groups = _group_neighbours(payload)
    if not groups or not query_smiles or depict is None:
        return None
    shown, hidden = groups[:_MAX_NEIGHBOURS], max(0, len(groups) - _MAX_NEIGHBOURS)
    cells: list[tuple[str, str, list[str], str]] = [
        (_w(language, "nb.this"), query_smiles, [], "this")]
    for molecule, findings in shown:
        similarity = max(float(f.get("similarity") or 0) for f in findings)
        lines = [molecule, _w(language, "nb.similarity", value=f"{similarity:.2f}"),
                 ", ".join(filter(None, (_stated(f) for f in findings[:2]))) or "—",
                 _w(language, _side_key(findings))]
        cells.append((molecule, str(findings[0]["smiles"]), lines, "other"))

    body = [_text(20, 26, _w(language, "nb.heading"), size=15, weight="bold")]
    note, after_note = _wrapped(20, 46, _w(language, "nb.note"), width_chars=98, size=11.5,
                                fill=_MUTED)
    body.append(note)

    top, rows = max(70.0, after_note + 8), (len(cells) + 2) // 3
    alt_items = []
    for index, (label, smiles, lines, kind) in enumerate(cells):
        x = 20 + (index % 3) * (_CELL_W + _GAP)
        y = top + (index // 3) * (_CELL_H + _GAP)
        outline = _THIS if kind == "this" else _OTHER
        body.append(f'<rect class="{kind}-cell" x="{x:.1f}" y="{y:.1f}" width="{_CELL_W}" '
                    f'height="{_CELL_H}" rx="6" fill="{_WHITE}" stroke="{outline}" '
                    f'stroke-width="{2 if kind == "this" else 1.5}"/>')
        drawing = await _draw(depict, smiles)
        placed = _embed(drawing, x + 6, y + 6, _CELL_W - 12, 120) if drawing else None
        if placed is not None:
            body.append(placed)
        else:
            body.append(_text(x + _CELL_W / 2, y + 62, _w(language, "nb.undrawn"), size=11,
                              fill=_MUTED, anchor="middle"))
            body.append(_text(x + _CELL_W / 2, y + 80, smiles[:30], size=9.5, fill=_MUTED,
                              anchor="middle"))
        if kind == "this":
            body.append(_text(x + 10, y + 146, label, size=12, weight="bold", fill=_THIS))
        else:
            for line_no, line in enumerate(lines):
                body.append(_text(x + 10, y + 142 + line_no * 16, line,
                                  size=_fit(line, _CELL_W - 20, 11.5 if line_no == 0 else 11),
                                  weight="bold" if line_no == 0 else "normal",
                                  fill=_OTHER if line_no == 2 else _INK))
            alt_items.append(_w(language, "nb.alt_item", name=label,
                                sim=f"{max(float(f.get('similarity') or 0) for f in dict(shown)[label]):.2f}",
                                values="; ".join(filter(None, (_stated(f) for f in dict(shown)[label][:2])))
                                or "—"))
    height = top + rows * (_CELL_H + _GAP) + 10

    title = _w(language, "nb.title")
    alt = _w(language, "nb.alt", n=len(shown), items=" ".join(alt_items))
    caption = _w(language, "nb.caption") + (_w(language, "nb.more", n=hidden) if hidden else "")
    return _finish(KIND_NEIGHBOURS, title, caption, alt,
                   _canvas(height, title, alt, "".join(body)), observation_id)


# ── entry point ───────────────────────────────────────────────────────────────

# ── the summary: the same check, as a sentence at the top of the answer ────────

@dataclass(frozen=True, slots=True)
class AnswerSummary:
    """What the independent check found, as data the page can set in its own type.

    The long answer is the model's reasoning; this is the server's one-line statement of the
    check it ran, drawn from the same stored observation as the figures, so it can sit above
    the reasoning without the model having written a word of it (live 2026-12-28: the answer
    came first and the check three screens below it).
    """

    verdict: str
    verdict_label: str
    sentence: str
    values: str
    observation_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "verdict_label": self.verdict_label,
                "sentence": self.sentence, "values": self.values,
                "observation_id": self.observation_id}


def compose_unchecked_summary(observation_id: str, language: str = "en") -> AnswerSummary:
    """The statement for an answer that rests on a model prediction and no check.

    It is the first row of the six states a reader can be in: nothing outside
    the model has been asked. It is a statement about the product, not a
    finding, so it carries no values.
    """
    language = language if language in _WORDS else "en"
    return AnswerSummary(
        verdict="not_checked", verdict_label=_w(language, "unchecked.label"),
        sentence=_w(language, "unchecked.sentence"), values="", observation_id=observation_id)


def compose_summary(payload: Mapping[str, Any], observation_id: str,
                    language: str = "en") -> AnswerSummary:
    language = language if language in _WORDS else "en"
    verdict = str(payload.get("verdict") or "undetermined")
    return AnswerSummary(
        verdict=verdict, verdict_label=_verdict_text(verdict, language),
        sentence=_verdict_sentence(payload, language),
        values=_rung_detail(payload, "measured_here", language),
        observation_id=observation_id)


# ── the strip as data: the same check, for a client that draws it itself ────────

_REFERENCE_FILE: Final = Path(__file__).parent / "reference" / "herg_ic50_v1.json"


@functools.lru_cache(maxsize=1)
def _reference_table() -> dict[str, Any]:
    """The committed table of known drugs (``scripts/build_reference_compounds.py``).

    Data about the world, reviewed in a diff and the same on every start; never fetched while
    a reader waits. A missing or unreadable file drops the lane and nothing else.
    """
    try:
        return json.loads(_REFERENCE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.exception("the reference compounds could not be read")
        return {}


def _reference_points(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    table = _reference_table()
    if (payload.get("prediction") or {}).get("endpoint") != table.get("endpoint"):
        return [], ""
    own = str(((payload.get("identity") or {}).get("inchikey")) or "").upper()
    points = [
        {"name": c["name"], "nm": c["median_nM"], "low": c["min_nM"], "high": c["max_nM"],
         "documents": c["documents"], "ref": c["chembl_id"]}
        for c in table.get("compounds") or ()
        # the molecule is never its own reference
        if not own or str(c.get("inchikey") or "").upper() != own
    ]
    return points, str(table.get("chembl_release") or "")


def _points(readings: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    drawn, skipped = [], 0
    for reading in readings:
        nm = _reading_nm(reading)
        if nm is None:
            skipped += 1
            continue
        point: dict[str, Any] = {
            "nm": nm, "relation": str(reading.get("relation") or "="), "stated": _stated(reading),
            "ref": str(reading.get("ref") or ""),
        }
        if isinstance(reading.get("similarity"), (int, float)):
            point["similarity"] = float(reading["similarity"])
        if reading.get("molecule"):
            point["molecule"] = str(reading["molecule"])
        drawn.append(point)
    return sorted(drawn, key=lambda p: p["nm"]), skipped


def _other_readouts(payload: Mapping[str, Any], language: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """What ChEMBL holds for *this* molecule that is not an exact IC50 of the declared kind: an AC50,
    a Potency, a Ki, an IC50 with no number. Shown beside the comparable values and labelled as not
    comparable; the ladder does not count them and neither does the chart's verdict."""
    points: list[dict[str, Any]] = []
    unplaced: list[dict[str, str]] = []
    for item in payload.get("recorded_here_detail") or ():
        if item.get("source") != "chembl":
            continue
        readout = str(item.get("standard_type") or "").strip() or "?"
        try:
            number = float(item["standard_value"]) if item.get("standard_value") is not None else None
        except (TypeError, ValueError):
            number = None
        nm = _to_nm(number, item.get("standard_units"))
        ref = str(item.get("ref") or "")
        if nm is None:
            unplaced.append({"readout": readout, "ref": ref,
                             "text": _w(language, "chart.no_value", readout=readout)})
            continue
        relation = str(item.get("standard_relation") or "=")
        prefix = "" if relation == "=" else f"{relation} "
        points.append({"nm": nm, "relation": relation, "readout": readout, "ref": ref,
                       "stated": f"{readout} {prefix}{_nm_short(nm)}"})
    return sorted(points, key=lambda p: p["nm"]), unplaced


def strip_data(payload: Mapping[str, Any], language: str = "en") -> dict[str, Any] | None:
    """The typed data behind the values-against-cut-off figure, or ``None`` when there is no
    cut-off or nothing about this molecule to place.

    Every number here is a stored finding or a committed reference value; the client moves a
    cut-off to look, and counts which side each value falls on, but decides nothing.
    """
    language = language if language in _WORDS else "en"
    cutoff_nm, cutoff_text = _cutoff(payload)
    if cutoff_nm is None:
        return None
    mine, skipped_mine = _points(_findings(payload, "measured_here"))
    nearby, skipped_nearby = _points(_findings(payload, "measured_nearby"))
    other, unplaced = _other_readouts(payload, language)
    if not (mine or nearby or other):
        return None
    references, release = _reference_points(payload)
    predicted = payload.get("predictor") or {}
    active = bool((payload.get("prediction") or {}).get("active"))
    score = predicted.get("probability_blocker")
    label = str(predicted.get("label") or ("blocker" if active else "non_blocker")).replace("_", "-")

    def lane(lane_id: str, kind: str, points: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        return {"id": lane_id, "kind": kind, "label": _w(language, f"chart.lane.{lane_id}"),
                "points": points, **extra}

    lanes = [lane("this", "measured", mine, empty=_w(language, "chart.no_values"))]
    if nearby:
        lanes.append(lane("nearby", "measured", nearby))
    if other or unplaced:
        lanes.append(lane("other", "other_readout", other, unplaced=unplaced))
    if references:
        lanes.append(lane("reference", "reference", references,
                          note=_w(language, "chart.reference_note", release=release)))
    keys = ("side.below", "side.above", "axis", "no_values", "bound_note", "documents")
    words = {k.replace(".", "_"): _w(language, f"chart.{k}") for k in keys}
    words.update({
        "title": _w(language, "strip.heading"),
        "subtitle": _w(language, "strip.subtitle", label=label,
                       score=(_w(language, "strip.score", score=f"{score:.2f}")
                              if isinstance(score, (int, float)) else ""), cutoff=cutoff_text),
        "slider": _w(language, "chart.slider", cutoff=cutoff_text),
        "reset": _w(language, "chart.reset", cutoff=cutoff_text),
        # filled in by the client as the cut-off moves
        "counts": _w(language, "chart.counts", cutoff="{cutoff}", below="{below}", above="{above}",
                     unsettled="{unsettled}"),
        "unplaced": _w(language, "chart.unplaced", items="{items}"),
    })
    return {
        "type": "log_strip", "version": 1, "unit": "nM",
        "cutoff": {"nm": cutoff_nm, "text": cutoff_text},
        "prediction": {"active": active, "label": label,
                       "score": float(score) if isinstance(score, (int, float)) else None},
        "lanes": lanes, "skipped": skipped_mine + skipped_nearby, "words": words,
    }


def _strip_without_values(payload: Mapping[str, Any], observation_id: str, language: str) -> AnswerVisual:
    """The picture for a molecule with nothing comparable to place: it says so, with the cut-off."""
    _, cutoff_text = _cutoff(payload)
    title = _w(language, "strip.title")
    heading = _w(language, "strip.heading")
    body = [_text(20, 26, heading, size=15, weight="bold"),
            _text(20, 54, _w(language, "chart.cutoff", cutoff=cutoff_text), size=12, fill=_MUTED),
            _text(20, 84, _w(language, "chart.no_values"), size=13)]
    alt = f"{heading}. {_w(language, 'chart.no_values')}."
    return _finish(KIND_STRIP, title, _w(language, "ladder.footer"), alt,
                   _canvas(110, title, alt, "".join(body)), observation_id)


def _with_data(visual: AnswerVisual, data: Mapping[str, Any]) -> AnswerVisual:
    """The visual with its typed data, the data covered by the hash and the id."""
    body = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256((visual.svg + "\n" + body).encode("utf-8")).hexdigest()
    return replace(visual, data=dict(data), content_sha256=digest,
                   visual_id=f"vis_{hashlib.sha256((visual.kind + digest).encode()).hexdigest()[:16]}")


def compose_standing_visuals(payload: Mapping[str, Any], observation_id: str,
                             language: str = "en") -> list[AnswerVisual]:
    """The figures one independent-evidence check supports, in reading order.

    A figure that cannot be made safe or well-formed is dropped and logged: a
    missing picture must never cost the reader the answer beside it.
    """
    language = language if language in _WORDS else "en"
    drawn: list[AnswerVisual] = []
    for build in (_ladder, _strip):
        try:
            visual = build(payload, observation_id, language)
        except (FigureRejected, KeyError, TypeError, ValueError):
            log.exception("could not draw %s for observation %s", build.__name__, observation_id)
            continue
        if visual is not None:
            drawn.append(visual)
    try:
        spec = strip_data(payload, language)
    except (KeyError, TypeError, ValueError):
        log.exception("could not build the chart data for observation %s", observation_id)
        spec = None
    if spec is not None:
        index = next((i for i, v in enumerate(drawn) if v.kind == KIND_STRIP), None)
        if index is None:
            drawn.append(_strip_without_values(payload, observation_id, language))
            index = len(drawn) - 1
        drawn[index] = _with_data(drawn[index], spec)
    return drawn


async def compose_answer_visuals(
    payload: Mapping[str, Any], observation_id: str, language: str = "en", *,
    query_smiles: str | None = None, depict: Depict | None = None,
) -> list[AnswerVisual]:
    """Every figure one independent-evidence check supports, in reading order.

    The neighbour panel needs the predictor service to draw structures, so it is the
    only figure that can be absent for a reason other than the data: with no
    ``depict`` function, or no structure for any neighbour, it is simply not drawn.
    """
    language = language if language in _WORDS else "en"
    drawn = compose_standing_visuals(payload, observation_id, language)
    try:
        panel = await _neighbour_panel(payload, observation_id, language, query_smiles, depict)
    except (FigureRejected, KeyError, TypeError, ValueError):
        log.exception("could not draw the neighbour panel for observation %s", observation_id)
        panel = None
    if panel is not None:
        drawn.append(panel)
    return drawn
