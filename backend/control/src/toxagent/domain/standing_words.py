"""The words of the evidence ladder, in each language a session can have.

Two kinds of text, kept together so a figure, a stored observation and an answer
never describe the same verdict in different words:

* **labels**: what a person calls a machine key (``measured_here`` -> "measured for
  this molecule"). Prose should use these, never the key.
* **readings**: the sentence that says what an outcome *means*. A claim about meaning
  cites the observation's ``readings`` field and the reviewer judges the claim against
  it, so the sentence a model copies has to be in the language the answer is written
  in. They used to exist only in English: a Vietnamese session got an English
  sentence pasted into the middle of its answer (live 2026-12-28).

An unknown language falls back to English rather than failing; the session's
language is a preference, not a contract the ladder can break on.
"""
from __future__ import annotations

from typing import Final, Mapping

LABELS: Final[dict[str, dict[str, dict[str, str]]]] = {
    "en": {
        "rung": {
            "measured_here": "Measured for this molecule",
            "recorded_here": "Recorded about this molecule",
            "measured_nearby": "Measured for similar molecules",
            "mechanism": "Mechanism (theory)",
        },
        "state": {
            "found": "found",
            "empty": "searched, nothing usable",
            "unavailable": "could not be asked",
            "not_run": "not run",
        },
        "why": {
            "no_direct_measurement": "no comparable measurement of this molecule was found",
            "bound_does_not_settle": "the measurement's bound does not settle which side of the cut-off it is on",
            "direct_measurements_disagree": "measurements of this molecule disagree with each other",
            "unit_not_placed": "a measurement's unit could not be placed on the cut-off's scale",
            "source_unavailable": "a source could not be asked",
            "default": "no comparable measurement of this molecule settles it",
        },
        "mode": {
            "direct": "a comparable measurement of this molecule exists",
            "indirect": "only indirect records exist (another readout, other molecules, or theory)",
            "none": "nothing was found on any rung",
        },
        "verdict": {
            "corroborated": "corroborated",
            "defer": "defer",
            "undetermined": "undetermined",
        },
    },
    "vi": {
        "rung": {
            "measured_here": "Đã đo trên chính phân tử này",
            "recorded_here": "Có ghi nhận về phân tử này",
            "measured_nearby": "Đã đo trên các phân tử tương tự",
            "mechanism": "Cơ chế (lý thuyết)",
        },
        "state": {
            "found": "tìm thấy",
            "empty": "đã tìm, không có gì dùng được",
            "unavailable": "không hỏi được",
            "not_run": "chưa chạy",
        },
        "why": {
            "no_direct_measurement": "chưa tìm thấy phép đo so sánh được của chính phân tử này",
            "bound_does_not_settle": "cận của phép đo không đủ để biết nó nằm bên nào của ngưỡng",
            "direct_measurements_disagree": "các phép đo của chính phân tử này mâu thuẫn nhau",
            "unit_not_placed": "không quy đổi được đơn vị của một phép đo về thang của ngưỡng",
            "source_unavailable": "có một nguồn không hỏi được",
            "default": "chưa có phép đo nào của chính phân tử này đủ để quyết định",
        },
        "mode": {
            "direct": "có phép đo so sánh được của chính phân tử này",
            "indirect": "chỉ có bản ghi gián tiếp (phép đo khác, phân tử khác hoặc lý thuyết)",
            "none": "không tìm thấy gì ở bậc nào",
        },
        "verdict": {
            "corroborated": "ủng hộ dự đoán",
            "defer": "đi ngược dự đoán (defer)",
            "undetermined": "chưa xác định",
        },
    },
}

READINGS: Final[dict[str, dict[str, dict[str, str]]]] = {
    "en": {
        "verdict": {
            "corroborated": "A comparable measurement of this molecule is on the same side of "
                            "the declared cut-off as the prediction.",
            "defer": "A comparable measurement of this molecule is on the other side of the "
                     "declared cut-off from the prediction.",
            "undetermined": "No comparable measurement of this molecule settles which side of "
                            "the declared cut-off the prediction is on; why_undetermined says why.",
        },
        "mode": {
            "direct": "At least one comparable measurement of this molecule (same structure, target, "
                      "readout and species) was found.",
            "indirect": "No comparable measurement of this molecule was found; what was found is about "
                        "this molecule in another readout or a regulator's words, about other "
                        "molecules, or is theory, and can be a proposal or context only.",
            "none": "Nothing was found on any rung.",
        },
        "state": {
            "found": "The source was asked and returned usable records.",
            "empty": "The source was asked, answered, and holds nothing usable for this molecule "
                     "by structure or name. A coverage result, not evidence that nothing exists "
                     "elsewhere.",
            "unavailable": "The source could not be asked (outage, refusal or data scope). This "
                           "says nothing about whether evidence exists.",
            "not_run": "This rung was not asked in this call.",
        },
    },
    "vi": {
        "verdict": {
            "corroborated": "Một phép đo so sánh được của chính phân tử này nằm cùng phía với dự đoán "
                            "so với ngưỡng đã khai báo.",
            "defer": "Một phép đo so sánh được của chính phân tử này nằm ở phía bên kia ngưỡng đã "
                     "khai báo so với dự đoán.",
            "undetermined": "Chưa có phép đo so sánh được nào của chính phân tử này cho biết dự đoán "
                            "nằm ở phía nào của ngưỡng đã khai báo; lý do được nêu riêng.",
        },
        "mode": {
            "direct": "Đã tìm thấy ít nhất một phép đo so sánh được của chính phân tử này (cùng cấu "
                      "trúc, cùng đích tác dụng, cùng phép đo và cùng loài).",
            "indirect": "Không tìm thấy phép đo so sánh được nào của chính phân tử này; những gì tìm "
                        "thấy là về chính phân tử này ở một phép đo khác hoặc lời của cơ quan quản "
                        "lý, về các phân tử khác, hoặc là lý thuyết, và chỉ có thể làm gợi ý hoặc "
                        "bối cảnh.",
            "none": "Không tìm thấy gì ở bậc nào.",
        },
        "state": {
            "found": "Nguồn đã được hỏi và trả về các bản ghi dùng được.",
            "empty": "Nguồn đã được hỏi, đã trả lời, và không có gì dùng được cho phân tử này theo "
                     "cấu trúc hoặc tên. Đây là kết quả về độ phủ của nguồn, không phải bằng chứng "
                     "rằng ở nơi khác cũng không có.",
            "unavailable": "Không hỏi được nguồn này (sự cố, bị từ chối hoặc ngoài phạm vi dữ liệu). "
                           "Điều này không cho biết có bằng chứng hay không.",
            "not_run": "Bậc này không được hỏi trong lần gọi này.",
        },
    },
}


def _pick(table: Mapping[str, Mapping[str, Mapping[str, str]]], language: str) -> Mapping[str, Mapping[str, str]]:
    return table.get(language) or table["en"]


def label(kind: str, key: str, language: str = "en") -> str:
    """What a person calls ``key``; the key itself when it is not one this table knows."""
    return _pick(LABELS, language).get(kind, {}).get(key) or LABELS["en"].get(kind, {}).get(key) or key


def reading(kind: str, key: str, language: str = "en") -> str:
    """The sentence saying what ``key`` means. ``kind`` is ``verdict``, ``mode`` or ``state``."""
    return _pick(READINGS, language)[kind].get(key) or READINGS["en"][kind][key]


def flat_labels(language: str) -> dict[str, str]:
    """``{"rung.measured_here": ...}`` for a figure's string table, plus the verdict sentences."""
    table = _pick(LABELS, language)
    flat = {f"{kind}.{key}": text for kind, words in table.items() for key, text in words.items()}
    for key, text in _pick(READINGS, language)["verdict"].items():
        if key != "undetermined":
            flat[f"verdict.sentence.{key}"] = text
    return flat


def display_value(field_path: str | None, raw: str | None, language: str = "en") -> str | None:
    """The words for a classification claim whose value is a ladder key, or ``None``.

    The claim itself keeps the raw canonical value: the answer validator refuses a display
    alias on purpose (``validation/answer/classification.py``), so a reader's label is computed
    for display only, from the field the claim cites, and never stored. ``None`` for any field
    this table does not describe, so a chip falls back to the value as written.
    """
    if not field_path or raw is None:
        return None
    parts = field_path.split(".")
    if field_path in ("verdict", "mode"):
        kind = field_path
    elif field_path == "why_undetermined":
        kind = "why"
    elif len(parts) == 3 and parts[0] in ("rungs", "lookups") and parts[2] == "state":
        kind = "state"
    else:
        return None
    text = _pick(LABELS, language).get(kind, {}).get(raw) or LABELS["en"].get(kind, {}).get(raw)
    return text or None
