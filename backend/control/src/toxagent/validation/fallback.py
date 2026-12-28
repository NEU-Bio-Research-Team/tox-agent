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

from ..domain.answer import Claim, ClaimKind, GroundedAnswer, Limitation, LimitationCode
from ..domain.ids import CLAIM, new_id
from ..domain.observation import Observation, ObservationKind
from ..domain.standing import SCHEMA_VERSION as STANDING_SCHEMA
from .limitations import required_for_answer, text_for

#: (endpoint key in the predictor payload, probability field, label field)
_PRIMARY_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("herg", "probability_blocker", "label"),
    ("clintox", "probability_clinical_toxicity", "label"),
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
    if prediction is None:
        messages = _NOT_VALIDATED_MESSAGE if has_other_subject else _NO_DATA_MESSAGE
        return GroundedAnswer.create(
            session_id=session_id, run_id=run_id,
            answer_markdown=messages.get(language, messages["en"]),
            claims=(), now=now, is_fallback=True,
        )

    claims = _primary_claims(prediction)
    # This run's own check, not an earlier run's: a verdict read for another question's
    # evidence would be a statement about work this run did not do.
    standing = next(
        (o for o in observations if o.schema_version == STANDING_SCHEMA and o.run_id == run_id),
        None,
    )
    standing_claims = _standing_claims(standing) if standing is not None else ()
    claims = (*claims, *standing_claims)
    limits = {prediction.id: prediction.required_limitations}
    if standing is not None and standing_claims:
        limits[standing.id] = standing.required_limitations
    # The observation declares evidence_scope_limited itself; the rule that reads a claim's
    # citations does not see an observation's own declaration, so it is asked for here.
    required = required_for_answer(claims, observation_limitations=limits,
                                   cited_evidence=bool(standing_claims))
    limitations = tuple(
        Limitation(LimitationCode(code), text_for(LimitationCode(code), language))
        for code in sorted(required)
    )
    markdown = _MESSAGE.get(language, _MESSAGE["en"])
    if standing_claims and standing is not None:
        payload = standing.canonical_payload
        markdown += "\n\n" + _STANDING_MESSAGE.get(language, _STANDING_MESSAGE["en"]).format(
            verdict=payload.get("verdict"), mode=payload.get("mode"))
    return GroundedAnswer.create(
        session_id=session_id, run_id=run_id, answer_markdown=markdown,
        claims=claims, limitations=limitations, now=now, is_fallback=True,
    )


def _primary_claims(observation: Observation) -> tuple[Claim, ...]:
    predictions = observation.canonical_payload.get("predictions", {})
    claims: list[Claim] = []
    for endpoint, probability_field, label_field in _PRIMARY_FIELDS:
        section = predictions.get(endpoint)
        if not section:
            continue
        probability_path = f"predictions.{endpoint}.{probability_field}"
        probability = float(section[probability_field])
        claims.append(
            Claim(
                claim_id=new_id(CLAIM), kind=ClaimKind.NUMERIC,
                text=f"Predicted {endpoint} {probability_field.replace('_', ' ')} is "
                     f"{probability:.3f}.",
                observation_id=observation.id, field_path=probability_path,
                source_value=probability, rendered_value=f"{probability:.3f}", transform="round:3",
            )
        )
        label_path = f"predictions.{endpoint}.{label_field}"
        label = section[label_field]
        claims.append(
            Claim(
                claim_id=new_id(CLAIM), kind=ClaimKind.CLASSIFICATION,
                text=f"The {endpoint} label is {label!r}.",
                observation_id=observation.id, field_path=label_path,
                source_value=label, rendered_value=str(label), transform="identity",
            )
        )
    return tuple(claims)


def _standing_claims(observation: Observation) -> tuple[Claim, ...]:
    """The independent-evidence check's own words, each a field of its observation.

    Only what the server wrote: the verdict, the mode, and why a verdict is undetermined.
    Never a reading of them (``may_say`` is the model's licence, and there is no model here).
    """
    payload = observation.canonical_payload
    claims: list[Claim] = []
    for field, what in (
        ("verdict", "independent-evidence verdict"),
        ("mode", "independent-evidence mode"),
        ("why_undetermined", "reason the verdict is undetermined"),
    ):
        value = payload.get(field)
        if isinstance(value, str) and value:
            claims.append(Claim(
                claim_id=new_id(CLAIM), kind=ClaimKind.CLASSIFICATION,
                text=f"The {what} is {value!r}.",
                observation_id=observation.id, field_path=field,
                source_value=value, rendered_value=value, transform="identity",
            ))
    return tuple(claims)
