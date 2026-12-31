"""A model score against its threshold, drawn from the stored prediction (M1, U43).

"Vẽ cho tôi xem điểm nằm đâu so với ngưỡng." The bar has a 0-to-1 axis, the
threshold as a dashed line and the score as a marker, and it is drawn from the
two stored numbers and nothing else. Beside it go the same two numbers as a
table and a sentence as alternative text, because a picture of a score is read
by people who cannot see it too.

Three things it will not do:

* it will not draw without a threshold: a bar with one mark is a number with
  decoration, and the row of data says what is missing instead;
* it will not put a measurement on this axis: the axis is a model score, and a
  concentration is another quantity (the strip figure carries those);
* it will not round the two to the same figure: when they differ only past the
  third digit it shows the digits that tell them apart (U02).
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Final

from ..domain.observation import Observation
from ..validation.answer.claim_resolver import render_number
from ..validation.public_facts import distinguishing_digits, field_label
from .answer_visuals import (
    _BAND_LEFT,
    _BAND_RIGHT,
    _FAINT,
    _INK,
    _MUTED,
    _THIS,
    _WHITE,
    AnswerVisual,
    _canvas,
    _finish,
    _text,
)

KIND_SCORE_BAR: Final = "score_bar"

_LEFT: Final = 40.0
_RIGHT: Final = 600.0
_BAND_TOP: Final = 52.0
_BAND_BOTTOM: Final = 92.0
_HEIGHT: Final = 176.0

_WORDS: Final[dict[str, dict[str, str]]] = {
    "en": {
        "title": "{name}: the model's score against its threshold",
        "threshold": "threshold {value}",
        "score": "score {value}",
        "below": "below the threshold",
        "above": "at or above the threshold",
        "note": "A model score between 0 and 1; not a measurement and not a clinical risk.",
        "alt": "Score bar: the {name} score is {score}, {side} of {threshold}. The label is {label}.",
        "left": "left", "right": "right",
        "caption": "{name}: score {score} against threshold {threshold} ({label}). Values are the "
                   "stored prediction's; the model wrote none of them.",
        "equal": "equal to",
    },
    "vi": {
        "title": "{name}: điểm của mô hình so với ngưỡng",
        "threshold": "ngưỡng {value}",
        "score": "điểm {value}",
        "below": "dưới ngưỡng",
        "above": "từ ngưỡng trở lên",
        "note": "Điểm của mô hình trong khoảng 0 đến 1; không phải phép đo và không phải nguy cơ lâm sàng.",
        "alt": "Thanh điểm: điểm {name} là {score}, nằm bên {side} ngưỡng {threshold}. Nhãn là {label}.",
        "left": "trái", "right": "phải",
        "caption": "{name}: điểm {score} so với ngưỡng {threshold} ({label}). Các giá trị lấy từ kết "
                   "quả dự đoán đã lưu; mô hình không viết số nào trong hình.",
        "equal": "đúng bằng",
    },
}


def _x(value: float) -> float:
    return _LEFT + max(0.0, min(1.0, value)) * (_RIGHT - _LEFT)


def _section(observation: Observation, endpoint: str, task: str | None
             ) -> tuple[dict[str, Any], str] | None:
    """The stored section and the field-path prefix it lives under."""
    predictions = (observation.canonical_payload or {}).get("predictions") or {}
    section = predictions.get(endpoint)
    if not isinstance(section, Mapping):
        return None
    if endpoint == "tox21":
        body = (section.get("assays") or {}).get(task or "")
        return (dict(body), f"predictions.tox21.assays.{task}") if isinstance(body, Mapping) else None
    return dict(section), f"predictions.{endpoint}"


def _number(value: Any) -> float | None:
    return None if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)


def render_score_bar(
    observation: Observation, endpoint: str, task: str | None = None, language: str = "en",
) -> AnswerVisual | None:
    """The bar for one endpoint (and Tox21 task) of a stored prediction, or
    ``None`` when the prediction lacks the score or the threshold."""
    words = _WORDS.get(language, _WORDS["en"])
    found = _section(observation, endpoint, task)
    if found is None:
        return None
    body, prefix = found
    score_key = "probability_activity" if endpoint == "tox21" else next(
        (k for k in body if str(k).startswith("probability_")), None)
    score, threshold = (_number(body.get(score_key)) if score_key else None), _number(body.get("threshold"))
    if score is None or threshold is None:
        return None
    label = body.get("label") if isinstance(body.get("label"), str) else (
        ("active" if body.get("active") else "inactive") if isinstance(body.get("active"), bool) else "")

    digits = distinguishing_digits(score, threshold)
    shown_score = render_number(score, f"round:{digits}", language=language)
    shown_threshold = render_number(threshold, f"round:{digits}", language=language)
    name = field_label(f"{prefix}.{score_key}", language).rsplit(" ", 1)[0]
    if endpoint == "tox21":
        name = f"Tox21 {task}"
    elif endpoint == "herg":
        name = "hERG"
    elif endpoint == "clintox":
        name = "ClinTox"
    side = words["equal"] if score == threshold else (words["right"] if score > threshold else words["left"])
    x_threshold, x_score = _x(threshold), _x(score)

    parts: list[str] = [
        f'<rect x="{_LEFT}" y="{_BAND_TOP}" width="{x_threshold - _LEFT:.1f}" '
        f'height="{_BAND_BOTTOM - _BAND_TOP}" fill="{_BAND_LEFT}"/>',
        f'<rect x="{x_threshold:.1f}" y="{_BAND_TOP}" width="{_RIGHT - x_threshold:.1f}" '
        f'height="{_BAND_BOTTOM - _BAND_TOP}" fill="{_BAND_RIGHT}"/>',
        f'<line x1="{_LEFT}" y1="{_BAND_BOTTOM}" x2="{_RIGHT}" y2="{_BAND_BOTTOM}" stroke="{_FAINT}"/>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = _x(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{_BAND_BOTTOM}" x2="{x:.1f}" y2="{_BAND_BOTTOM + 5}" '
                     f'stroke="{_FAINT}"/>')
        parts.append(_text(x, _BAND_BOTTOM + 19, render_number(tick, "round:2", language=language),
                           size=11, fill=_MUTED, anchor="middle"))
    parts.append(f'<line x1="{x_threshold:.1f}" y1="{_BAND_TOP - 8}" x2="{x_threshold:.1f}" '
                 f'y2="{_BAND_BOTTOM}" stroke="{_INK}" stroke-width="1.5" stroke-dasharray="5 3"/>')
    parts.append(_text(x_threshold, _BAND_TOP - 14, words["threshold"].format(value=shown_threshold),
                       size=12, weight="bold", anchor="middle"))
    y_mid = (_BAND_TOP + _BAND_BOTTOM) / 2
    parts.append(f'<circle cx="{x_score:.1f}" cy="{y_mid:.1f}" r="8" fill="{_THIS}" stroke="{_WHITE}" '
                 f'stroke-width="2"/>')
    # The score's label sits below the axis numbers, clear of the threshold's.
    anchor = "start" if x_score < _LEFT + 50 else "end" if x_score > _RIGHT - 50 else "middle"
    parts.append(_text(x_score, _BAND_BOTTOM + 42, words["score"].format(value=shown_score),
                       size=12, weight="bold", fill=_THIS, anchor=anchor))
    parts.append(_text(_LEFT, _HEIGHT - 12, words["note"], size=11, fill=_MUTED))

    title = words["title"].format(name=name)
    alt = words["alt"].format(name=name, score=shown_score, side=side,
                              threshold=shown_threshold, label=label or "-")
    caption = words["caption"].format(name=name, score=shown_score, threshold=shown_threshold,
                                      label=label or "-")
    visual = _finish(KIND_SCORE_BAR, title, caption, alt, _canvas(_HEIGHT, title, alt, "".join(parts)),
                     observation.id)
    rows = [
        {"name": field_label(f"{prefix}.{score_key}", language), "value": shown_score,
         "ref": {"observation_id": observation.id, "field_path": f"{prefix}.{score_key}"}},
        {"name": field_label(f"{prefix}.threshold", language), "value": shown_threshold,
         "ref": {"observation_id": observation.id, "field_path": f"{prefix}.threshold"}},
    ]
    if label:
        key = "label" if isinstance(body.get("label"), str) else "active"
        rows.append({"name": field_label(f"{prefix}.{key}", language), "value": label,
                     "ref": {"observation_id": observation.id, "field_path": f"{prefix}.{key}"}})
    data = {"type": "score_bar", "scale": [0, 1], "score": score, "threshold": threshold,
            "label": label or None, "rows": rows}
    # The figure id is a function of what is drawn, so the same stored prediction
    # always gives the same figure.
    digest = hashlib.sha256(f"{observation.id}|{endpoint}|{task}|{shown_score}|{shown_threshold}"
                            .encode()).hexdigest()[:16]
    return AnswerVisual(
        visual_id=f"vis_{digest}", kind=visual.kind, title=visual.title, caption=visual.caption,
        alt_text=visual.alt_text, svg=visual.svg, observation_id=visual.observation_id,
        content_sha256=visual.content_sha256, data=data,
    )
