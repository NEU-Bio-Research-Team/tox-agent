"""What the router and the in-place answers say, in each supported language.

These are the words of a deterministic answer: a question the router will not
guess the answer to, a refusal, or a notice that this deployment cannot do
something. The model never writes them, and the stored message part is what the
UI renders, so the language has to be right at the moment they are stored.

Live, 2026-12-30: a Vietnamese session that typed "thế phân tích xyanua phát"
was answered with the English literal "Provide a SMILES string to analyse.",
because the router held its sentences as English string literals. The session
already carries ``preferred_language``; this catalogue is where it is applied.

A language the catalogue does not know is answered in English, not with
nothing, the same fallback ``research_scope`` and ``figure_commands`` use.
Only the words live here: codes, options and the decision that picked the
answer stay in the router, so a translation can never change the routing.
"""
from __future__ import annotations

from typing import Final

LANGUAGES: Final[tuple[str, ...]] = ("en", "vi")
DEFAULT_LANGUAGE: Final = "en"

_TEXT: Final[dict[str, dict[str, str]]] = {
    # The router found text but no structure. A name does not say which structure is
    # meant ("cyanide" is an ion, a gas and two salts), so the person is told where a
    # structure comes from: a SMILES, or a name looked up on PubChem and checked by them
    # before anything is analysed.
    "molecule_missing": {
        "en": (
            "A toxicity analysis runs on a molecular structure. Provide a SMILES string, or "
            "give me the name of the substance and I will look its structure up on PubChem "
            "for you to check before anything is analysed. To ask about the evidence "
            "instead, just ask the question."
        ),
        "vi": (
            "Phân tích độc tính chạy trên cấu trúc phân tử. Bạn hãy nhập SMILES, hoặc cho tôi "
            "tên chất để tôi tra cấu trúc trên PubChem, bạn kiểm tra cấu trúc rồi mới phân "
            "tích. Nếu muốn hỏi về bằng chứng, cứ đặt câu hỏi."
        ),
    },
    "empty_request": {
        "en": "The request contained neither a molecule nor a question.",
        "vi": "Yêu cầu chưa có phân tử hoặc câu hỏi nào.",
    },
    "smiles_missing": {
        "en": "Which SMILES should be analysed?",
        "vi": "Bạn muốn phân tích SMILES nào?",
    },
    "report_subject_missing": {
        "en": "Which molecule or analysis should the report be about?",
        "vi": "Báo cáo này nói về phân tử hoặc lần phân tích nào?",
    },
    "question_subject_missing": {
        "en": "Which analysis is the question about? Submit a SMILES or select one.",
        "vi": "Câu hỏi này về lần phân tích nào? Hãy nhập SMILES hoặc chọn một lần phân tích.",
    },
    "attribution_target_missing": {
        "en": "Which analysis and endpoint should the attribution explain?",
        "vi": "Bạn muốn giải thích (XAI) cho lần phân tích và endpoint nào?",
    },
    "question_missing": {
        "en": "What would you like to know about this analysis?",
        "vi": "Bạn muốn biết điều gì về lần phân tích này?",
    },
    "subject_ambiguous": {
        "en": (
            "This session holds more than one analysis or screening. Which one is this "
            "question about?"
        ),
        "vi": (
            "Phiên này có nhiều hơn một lần phân tích hoặc sàng lọc. Câu hỏi này về lần "
            "nào?"
        ),
    },
    "out_of_scope": {
        "en": (
            "This request is outside what ToxAgent does. It reports hERG, Tox21 and "
            "ClinTox model outputs with their provenance and proposes verification "
            "steps; it does not give clinical, dosing or regulatory advice."
        ),
        "vi": (
            "Yêu cầu này nằm ngoài phạm vi của ToxAgent. ToxAgent báo cáo kết quả mô hình "
            "hERG, Tox21 và ClinTox kèm nguồn gốc của chúng và đề xuất các bước kiểm "
            "chứng; ToxAgent không đưa ra lời khuyên lâm sàng, liều dùng hay quy định."
        ),
    },
    # A capability this deployment has not wired. ``Intent`` values name the key.
    "capability_unavailable.decision_support": {
        "en": (
            "This deployment runs predictions only and has no agent to answer questions, "
            "compute attribution, or search literature about an analysis. The prediction "
            "results and their provenance are on screen."
        ),
        "vi": (
            "Bản triển khai này chỉ chạy dự đoán và không có tác tử để trả lời câu hỏi, "
            "tính giải thích (attribution) hay tìm tài liệu về một lần phân tích. Kết quả "
            "dự đoán và nguồn gốc của chúng đang hiện trên màn hình."
        ),
    },
    "capability_unavailable.structure_recognition": {
        "en": (
            "This deployment does not yet support recognising a chemical structure from an "
            "image. Submit a SMILES string directly, or draw the structure instead."
        ),
        "vi": (
            "Bản triển khai này chưa hỗ trợ nhận diện cấu trúc hoá học từ ảnh. Hãy nhập "
            "trực tiếp SMILES, hoặc vẽ cấu trúc."
        ),
    },
    "capability_unavailable.build_report": {
        "en": (
            "This deployment cannot build report documents because its restricted report "
            "runtime or literature provider is unavailable."
        ),
        "vi": (
            "Bản triển khai này chưa dựng được tài liệu báo cáo vì môi trường chạy báo cáo "
            "hạn chế hoặc nguồn tài liệu đang không khả dụng."
        ),
    },
}

#: Every key, for a test that holds the catalogue to "each text in each language".
KEYS: Final[tuple[str, ...]] = tuple(_TEXT)


def say(key: str, language: str | None = DEFAULT_LANGUAGE) -> str:
    """The sentence for ``key`` in ``language``, in English when that language is unknown."""
    table = _TEXT[key]
    return table.get(language or DEFAULT_LANGUAGE, table[DEFAULT_LANGUAGE])
