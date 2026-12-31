"""The deterministic fallback answer (plan section 9.5).

Reached only after a model has spent both its candidate attempts and still
produced something that fails validation. The fallback is server-authored: it
contains no model text at all, only facts read directly from observations that
are already on record: the prediction and, when this run had asked it, the
independent-evidence check's verdict, each with its field path and its required
limitation attached exactly as any other claim would need. There is no reflection loop and no third attempt — plan section 9.5 is
explicit that this is where a run stops.
"""
from __future__ import annotations

from datetime import datetime
from typing import Sequence

from ..domain.answer import GroundedAnswer, Limitation, LimitationCode
from ..domain.observation import Observation, ObservationKind
from ..domain.standing import SCHEMA_VERSION as STANDING_SCHEMA
from .limitations import required_for_answer, text_for
from .public_facts import (
    PublicFact,
    compose,
    fill,
    lookup_state_segments,
    prediction_facts,
    standing_facts,
)

_MESSAGE = {
    "en": (
        "I could not produce a fully grounded answer to that question. Below are the "
        "recorded prediction results this session has on file; each figure links to its "
        "source observation. Please rephrase the question, or ask about one of these "
        "figures directly."
    ),
    "vi": (
        "Tôi chưa thể tạo câu trả lời có căn cứ đầy đủ cho câu hỏi này. Dưới đây là kết quả "
        "dự đoán đã ghi nhận trong phiên này; mỗi con số đều liên kết tới observation nguồn. "
        "Vui lòng diễn đạt lại câu hỏi, hoặc hỏi trực tiếp về một trong các con số này."
    ),
}

_NO_DATA_MESSAGE = {
    "en": (
        "I could not produce a fully grounded answer to that question, and this session has "
        "no recorded prediction to fall back on. Please run an analysis first."
    ),
    "vi": (
        "Tôi chưa thể tạo câu trả lời có căn cứ đầy đủ cho câu hỏi này, và phiên này chưa có "
        "kết quả dự đoán nào để tham chiếu. Vui lòng chạy phân tích trước."
    ),
}


#: What the fallback adds when this run had already asked the independent-evidence check.
#: The check is code, not model text: its verdict was recorded before the answer failed, and
#: on the benchmark's 14 fallbacks none carried it (docs/results/ladder-benchmark-2026-12-24.md).
_STANDING_MESSAGE = {
    "en": (
        "The independent-evidence check on this prediction ran before this answer failed. "
        "Its verdict is {verdict} (mode: {mode}). It is a result the server recorded, not "
        "model text."
    ),
    "vi": (
        "Bước kiểm tra bằng chứng độc lập cho dự đoán này đã chạy xong trước khi câu trả lời "
        "bị lỗi. Kết luận: {verdict} (chế độ: {mode}). Đây là kết quả máy chủ đã ghi lại, "
        "không phải văn bản của mô hình."
    ),
}

#: No prediction, but the session has another subject (an attached activity
#: screening, #44): "run an analysis first" would send the researcher the wrong
#: way. Nothing of the refused draft is shown, and nothing is invented.
_NOT_VALIDATED_MESSAGE = {
    "en": (
        "I could not produce an answer to that question that passed validation, so none "
        "of this run's draft is shown. Please ask again, or ask about one figure at a time."
    ),
    "vi": (
        "Tôi chưa tạo được câu trả lời vượt qua bước kiểm tra cho câu hỏi này, nên không "
        "hiển thị bản nháp của lượt này. Vui lòng hỏi lại, hoặc hỏi lần lượt từng số liệu."
    ),
}


def latest_standing(observations: Sequence[Observation], run_id: str) -> Observation | None:
    """This run's own independent-evidence check that actually reached a verdict.

    The newest one, not the first: a run may check, correct a premise and check
    again, and the audit found 8 of 8 fallbacks with several checks quoting an
    earlier one. A check that failed to complete (no verdict in its payload) is
    skipped rather than preferred just for being newer; when none reached a
    verdict the newest one is returned, so "could not be checked" is still said.
    """
    own = [o for o in observations if o.schema_version == STANDING_SCHEMA and o.run_id == run_id]
    own.sort(key=lambda o: o.created_at)
    for observation in reversed(own):
        if isinstance(observation.canonical_payload.get("verdict"), str):
            return observation
    return own[-1] if own else None


def build_fallback_answer(
    *,
    session_id: str,
    run_id: str,
    observations: Sequence[Observation],
    language: str,
    now: datetime,
    has_other_subject: bool = False,
) -> GroundedAnswer:
    prediction = next(
        (o for o in observations if o.kind is ObservationKind.PREDICTION), None
    )
    facts = prediction_facts(prediction, language=language) if prediction is not None else []
    if not facts:
        messages = _NOT_VALIDATED_MESSAGE if has_other_subject else _NO_DATA_MESSAGE
        return GroundedAnswer.create(
            session_id=session_id, run_id=run_id,
            answer_markdown=messages.get(language, messages["en"]),
            claims=(), now=now, is_fallback=True,
        )

    # This run's own check, not an earlier run's: a verdict read for another question's
    # evidence would be a statement about work this run did not do.
    standing = latest_standing(observations, run_id)
    segments: list[str | PublicFact] = [_MESSAGE.get(language, _MESSAGE["en"]), "\n\n"]
    segments += _prediction_segments(facts, language)
    standing_claims_present = False
    if standing is not None:
        by_field = {f.field_path: f for f in standing_facts(standing, language=language)}
        if "verdict" in by_field and "mode" in by_field:
            standing_claims_present = True
            segments += ["\n\n", *fill(
                _STANDING_MESSAGE.get(language, _STANDING_MESSAGE["en"]),
                verdict=by_field["verdict"], mode=by_field["mode"])]
        if "why_undetermined" in by_field:
            segments += ["\n\n- ", by_field["why_undetermined"].label, ": ", by_field["why_undetermined"]]
        asked = lookup_state_segments(standing, language)
        if asked:
            segments += ["\n\n", *asked]
    markdown, claims = compose(segments)
    limits = {prediction.id: prediction.required_limitations}
    if standing is not None and standing_claims_present:
        limits[standing.id] = standing.required_limitations
    # The observation declares evidence_scope_limited itself; the rule that reads a claim's
    # citations does not see an observation's own declaration, so it is asked for here.
    required = required_for_answer(claims, observation_limitations=limits,
                                   cited_evidence=standing_claims_present)
    limitations = tuple(
        Limitation(LimitationCode(code), text_for(LimitationCode(code), language))
        for code in sorted(required)
    )
    return GroundedAnswer.create(
        session_id=session_id, run_id=run_id, answer_markdown=markdown,
        claims=claims, limitations=limitations, now=now, is_fallback=True,
    )


_COLUMNS = {
    "en": ("Assay", "Score", "Threshold", "Result"),
    "vi": ("Assay", "Điểm", "Ngưỡng", "Kết quả"),
}


def _prediction_segments(facts: Sequence[PublicFact], language: str) -> list[str | PublicFact]:
    """The stored prediction as a short list per endpoint and one table for Tox21.

    Tox21's assays are separate measurements: each row is its own assay with
    its own threshold, and nothing is counted, summed or ranked.
    """
    lang = language if language in _COLUMNS else "en"
    segments: list[str | PublicFact] = []
    single = [f for f in facts if ".tox21.assays." not in f.field_path]
    for fact in single:
        segments += ["- ", fact.label, ": ", fact, "\n"]
    rows: dict[str, dict[str, PublicFact]] = {}
    for fact in facts:
        if ".tox21.assays." not in fact.field_path:
            continue
        task, field = fact.field_path.split(".tox21.assays.")[1].split(".", 1)
        rows.setdefault(task, {})[field] = fact
    if rows:
        if segments:
            segments.append("\n")
        head = _COLUMNS[lang]
        segments += [f"| {' | '.join(head)} |\n", f"|{'---|' * len(head)}\n"]
        for task, row in rows.items():
            segments.append(f"| {task} | ")
            for index, field in enumerate(("probability_activity", "threshold", "active")):
                if field in row:
                    segments.append(row[field])
                else:
                    segments.append("-")
                segments.append(" | " if index < 2 else " |\n")
    return segments
