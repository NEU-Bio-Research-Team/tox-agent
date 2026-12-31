"""One narrow ambiguity that changes *which evidence* would answer a question.

Confusion between signs, a test result and an identity mix-up are different
questions. Do not search all three by default, and do not require a molecule.
Only an immediate, explicit selection can resume the earlier question.
"""
from __future__ import annotations

from typing import Sequence

from ...domain.message import Message, PartType, Role
from .intent_matching import matched_terms, tokenize

SCOPE_CODE = "research_scope_missing"
_CONFUSION = ("nhầm thành", "nhầm là", "nhầm với", "nhầm lẫn với", "nhầm lẫn thành",
              "mistaken for", "confused with", "misidentified as")
_OPEN_ASK = ("chất nào", "chất gì", "những chất", "hợp chất nào", "thuốc nào",
             "what", "which", "substances", "chemicals", "compounds")
_SCOPED = (
    "lâm sàng", "triệu chứng", "biểu hiện", "bệnh cảnh", "xét nghiệm", "phép thử",
    "phép đo", "phân tích", "định lượng", "dương tính giả", "âm tính giả", "mẫu",
    "nhãn", "tên", "nhận dạng", "nhận diện", "hình dạng", "màu sắc", "pháp y",
    "clinical", "clinically", "symptoms", "presentation", "laboratory", "lab", "test",
    "tests", "assay", "assays", "analytical", "analysis", "false positive", "sample",
    "label", "labelling", "labeling", "name", "appearance", "forensic", "identification",
    "cả ba", "cả 3", "tất cả", "mọi khía cạnh", "mọi trường hợp", "all three", "all 3", "all contexts",
)

_QUESTIONS = {
    "vi": ("Bạn muốn tìm hiểu kiểu nhầm lẫn nào: (1) biểu hiện lâm sàng giống nhau, "
           "(2) kết quả xét nghiệm dễ gây nhầm, hay (3) nhầm tên, nhãn hoặc nhận dạng mẫu? "
           "Mỗi hướng cần loại bằng chứng khác nhau. Trả lời 1, 2, 3 hoặc “cả ba”."),
    "en": ("Which kind of confusion do you mean: (1) similar clinical signs, (2) misleading "
           "test results, or (3) a name, label or sample identification mix-up? Each needs "
           "different evidence. Reply 1, 2, 3 or “all three”."),
}
_LABELS = {
    "vi": ("biểu hiện lâm sàng", "kết quả xét nghiệm", "tên, nhãn và nhận dạng mẫu"),
    "en": ("clinical presentation", "laboratory test results", "names, labels and sample identity"),
}
_CHOICES = (
    ("1", "một", "lâm sàng", "triệu chứng", "biểu hiện lâm sàng", "clinical", "symptoms"),
    ("2", "hai", "xét nghiệm", "kết quả xét nghiệm", "phép thử", "phân tích", "test", "lab",
     "laboratory", "laboratory test results"),
    ("3", "ba", "nhãn", "tên gọi", "nhãn mẫu", "nhận dạng mẫu", "identity", "labels", "sample"),
    ("cả ba", "cả 3", "tất cả", "1 2 3", "all", "all three", "all 3"),
)


def confusion_question(text: str) -> bool:
    return bool(matched_terms(text, _CONFUSION) and matched_terms(text, _OPEN_ASK))


def missing_scope(text: str) -> bool:
    return confusion_question(text) and not matched_terms(text, _SCOPED, negators=None)


def scope_question(language: str) -> str:
    return _QUESTIONS.get(language, _QUESTIONS["en"])


def branches(question: str, language: str) -> list[dict]:
    """All three is three evidence questions, not just a higher call limit."""
    if not (matched_terms(question, _CONFUSION) and matched_terms(
            question, ("cả ba", "cả 3", "mọi khía cạnh", "all three", "all 3", "all contexts"))):
        return []
    return [
        {"question": (f"{label}: nêu bằng chứng riêng hoặc chỉ rõ phần chưa xác minh."
                      if language == "vi" else f"{label}: give separate evidence or mark the gap."),
         "required_sources": ["evidence"]}
        for label in _LABELS.get(language, _LABELS["en"])
    ]


def scope_choice(reply: str) -> int | None:
    words = " ".join(tokenize(reply))
    for prefix in ("tôi chọn ", "mình chọn ", "chọn ", "hướng ", "phương án ", "option "):
        words = words.removeprefix(prefix)
    return next((i for i, names in enumerate(_CHOICES) if words in names), None)


def resume_scope(history: Sequence[Message], choice: int, language: str) -> str | None:
    if len(history) != 2:
        return None
    user, clarification = history
    if (user.role is not Role.USER or clarification.role is not Role.ASSISTANT
            or not any(p.type is PartType.TEXT and p.content.get("code") == SCOPE_CODE
                       for p in clarification.parts)):
        return None
    labels = _LABELS.get(language, _LABELS["en"])
    if language == "vi":
        scope = "cả ba: " + "; ".join(labels) if choice == 3 else labels[choice]
        return f"{user.text()}\nPhạm vi nghiên cứu đã chọn: {scope}."
    scope = "all three: " + "; ".join(labels) if choice == 3 else labels[choice]
    return f"{user.text()}\nSelected research scope: {scope}."
