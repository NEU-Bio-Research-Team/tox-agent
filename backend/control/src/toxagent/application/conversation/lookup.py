"""A question that only asks for a stored field is answered by the server.

"Điểm hERG của X-17?" needs one number the predictor already wrote. Sending it
through the investigator costs a model turn, a review and tens of seconds, and
-- the audit's point -- gives the model a chance to restate a number. This
module answers it at admission, from the stored prediction, with no model.

The rule is precision first. A question is a lookup only when *all* of these
hold, and anything else goes to the investigator unchanged:

* the serving router already calls it a read of a bound artifact (so no
  judgement, source, update or comparison wording);
* it is short and a single request -- no second clause to quietly ignore;
* it names a field (score, label, threshold) and the endpoint, or the
  snapshot holds exactly one endpoint to mean;
* the stored prediction actually holds that field;
* a compound named in the question is a name the *user* has already used in this session
  (the server holds no label for a compound, so it cannot tell "aspirin" from the analysed
  X-17 -- and a number for the wrong compound is worse than a slower answer).

A missing field is an answer too: the endpoint was not served, or the field is
absent. It is said as such, never substituted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from ...domain.answer import GroundedAnswer, Limitation, LimitationCode
from ...domain.observation import Observation, ObservationKind
from ...predictor.contract import TOX21_TASKS
from ...validation.limitations import required_for_answer, text_for
from ...validation.public_facts import PublicFact, compose, field_label, prediction_facts
from ..investigation import investigation_router as serving_router
from .intent_matching import normalize

#: A lookup is one short request. Past this many words there is a second thing
#: being asked, and the question belongs to the investigator.
MAX_WORDS = 14

_WORDS = re.compile(r"[\w'-]+", re.UNICODE)
_SCORE = ("score", "scores", "probability", "probabilities", "điểm", "xác", "suất")
_LABEL = ("label", "labels", "class", "nhãn")
_THRESHOLD = ("threshold", "thresholds", "cut-off", "cutoff", "ngưỡng")
_DRAW = ("draw", "plot", "chart", "visualise", "visualize", "vẽ", "biểu", "đồ")
_ENDPOINTS = {"herg": "herg", "clintox": "clintox", "tox21": "tox21"}
#: The words of a plain request for a field, and nothing else. A word outside
#: this list (and outside a compound's name after a preposition) means the
#: question says something the code does not understand -- "is the score high"
#: asks for a judgement -- so it is left to the investigator.
_FRAME = frozenset((
    "what", "is", "are", "was", "the", "a", "an", "of", "for", "about", "give", "me", "show",
    "tell", "please", "only", "just", "number", "value", "values", "stored", "recorded",
    "its", "this", "it", "does", "say", "predictor", "model", "analysis", "result", "results",
    "prediction", "predicted", "how", "much", "to", "against", "vs", "relative", "where", "sits",
    "do", "i", "see", "get", "read", "display", "and", "with", "plus",
    "cho", "tôi", "mình", "biết", "xem", "là", "gì", "bao", "nhiêu", "của", "chỉ", "đọc", "số",
    "giá", "trị", "đã", "lưu", "vui", "lòng", "dự", "đoán", "mô", "hình", "kết", "quả", "nằm",
    "đâu", "so", "với", "cho", "hãy", "nêu", "như", "thế", "nào", "thì", "ở", "và", "cùng",
))
#: A compound's name follows one of these. It is quoted back, never interpreted.
_PREPOSITIONS = ("of", "for", "about", "của", "cho")
_NAME = re.compile(r"^[\w][\w.-]{0,30}$", re.UNICODE)
_TASK_BY_KEY = {task.casefold().replace("_", "-"): task for task in TOX21_TASKS}
#: What the serving router says when it saw a reason not to read: wording that
#: asks for a judgement, a source, an update or a comparison.
_NOT_A_READ = frozenset((
    "assessment_wording", "source_wording", "update_wording", "researcher_supplied_input",
    "stale_claims_present", "compare_wording",
))


@dataclass(frozen=True, slots=True)
class LookupRequest:
    endpoint: str
    task: str | None
    #: A subset of ``score``, ``label``, ``threshold``; all three when the
    #: question names the endpoint and no field.
    fields: tuple[str, ...]
    draw: bool = False
    #: Words the question uses as a compound's name, as written. Quoted back in the answer;
    #: checked by ``names_are_known`` before the request is served.
    names: tuple[str, ...] = ()


def _has(words: Sequence[str], vocabulary: Sequence[str]) -> bool:
    return any(word in vocabulary for word in words)


def _plain_request_names(words: Sequence[str], task_words: set[str]) -> tuple[str, ...] | None:
    """The words used as a compound's name, or ``None`` when some word is neither
    known nor part of a name that follows a preposition."""
    vocabulary = (set(_FRAME) | set(_SCORE) | set(_LABEL) | set(_THRESHOLD) | set(_DRAW)
                  | set(_ENDPOINTS) | task_words)
    name_budget = 0
    names: list[str] = []
    for word in words:
        if word in vocabulary:
            name_budget = 2 if word in _PREPOSITIONS else 0
            continue
        if name_budget > 0 and _NAME.match(word):
            name_budget -= 1
            names.append(word)
            continue
        return None
    return tuple(names)


def _folded(word: str) -> str:
    return re.sub(r"[^\w]|_", "", word.casefold())


def names_are_known(request: LookupRequest, said_before: Sequence[str]) -> bool:
    """True when every name in the question is a word the user has already used in this
    session. ``said_before`` is the text of the user's earlier messages; a name is matched
    as a word, with or without its dashes (``X-17`` is ``X17``)."""
    if not request.names:
        return True
    seen: set[str] = set()
    for text in said_before:
        for word in _WORDS.findall(normalize(text or "")):
            seen.add(word.casefold().replace("_", "-"))
            seen.add(_folded(word))
    return all(name in seen or _folded(name) in seen for name in request.names)


def parse_lookup(question: str, *, endpoints_held: Sequence[str]) -> LookupRequest | None:
    """The request, or ``None`` when this is not a plain field read."""
    text = normalize(question or "")
    decision = serving_router.classify(
        question=question, has_subject=True, artifact_refs=("analysis",),
    )
    if _NOT_A_READ & set(decision.reason_codes):
        return None
    words = [w.casefold().replace("_", "-") for w in _WORDS.findall(text)]
    if not words or len(words) > MAX_WORDS or text.count("?") > 1:
        return None
    hyphenated = text.replace("_", "-")
    task = next((t for key, t in _TASK_BY_KEY.items() if key in words or key in hyphenated.split()), None)
    task_words = {key for key in _TASK_BY_KEY if key in hyphenated}
    names = _plain_request_names(words, task_words)
    if names is None:
        return None

    named = [ep for word, ep in _ENDPOINTS.items() if word in words]
    if task is not None and "tox21" not in named:
        named.append("tox21")
    named = list(dict.fromkeys(named))
    if len(named) > 1:
        return None
    if named:
        endpoint = named[0]
    elif len(endpoints_held) == 1:
        endpoint = endpoints_held[0]
    else:
        return None
    if endpoint not in endpoints_held:
        # Asked about an endpoint the snapshot does not hold: the investigator
        # (or the clarification path) says so; a code path must not guess.
        return None

    fields = tuple(name for name, vocabulary in
                   (("score", _SCORE), ("label", _LABEL), ("threshold", _THRESHOLD))
                   if _has(words, vocabulary))
    draw = _has(words, _DRAW)
    if not fields:
        # "What does the predictor say about hERG?": the endpoint's whole record.
        fields = ("score", "label", "threshold")
    elif draw and "threshold" not in fields:
        fields = (*fields, "threshold")
    return LookupRequest(endpoint=endpoint, task=task, fields=fields, draw=draw, names=names)


def endpoints_of(prediction: Observation) -> tuple[str, ...]:
    predictions = (prediction.canonical_payload or {}).get("predictions") or {}
    return tuple(ep for ep in ("herg", "clintox", "tox21") if isinstance(predictions.get(ep), dict))


def _wanted(fact: PublicFact, fields: Sequence[str]) -> bool:
    tail = fact.field_path.rsplit(".", 1)[-1]
    if "score" in fields and tail.startswith("probability_"):
        return True
    if "label" in fields and tail in ("label", "active"):
        return True
    return "threshold" in fields and tail == "threshold"


_INTRO = {
    "en": "Stored result of this analysis ({model}); no model was used to write this line.",
    "vi": "Kết quả đã lưu của phân tích này ({model}); không dùng mô hình ngôn ngữ để viết dòng này.",
}
_ABOUT = {
    "en": " You asked about \u201c{name}\u201d; this is the analysis the session holds.",
    "vi": " Bạn hỏi về \u201c{name}\u201d; đây là phân tích mà phiên đang giữ.",
}
_BOUNDARY = {
    "en": ("The displayed score and threshold round to the same figure; the stored values are "
           "{score} and {threshold}."),
    "vi": ("Điểm và ngưỡng làm tròn ra cùng một số; giá trị đã lưu là {score} và {threshold}."),
}
_NOT_HELD = {
    "en": "This analysis holds no stored {what}; nothing was substituted for it.",
    "vi": "Phân tích này không có {what} đã lưu; không có giá trị nào được dùng thay thế.",
}


def answer_for(
    request: LookupRequest, prediction: Observation, *, session_id: str, run_id: str,
    language: str, now,
) -> GroundedAnswer:
    """The answer, composed from the stored prediction and nothing else."""
    lang = language if language in _INTRO else "en"
    facts = prediction_facts(
        prediction, language=language, endpoints=[request.endpoint],
        tasks=[request.task] if request.task else None,
    )
    chosen = [f for f in facts if _wanted(f, request.fields)]
    section = ((prediction.canonical_payload or {}).get("predictions") or {}).get(request.endpoint) or {}
    model = str(section.get("model_id") or "")
    intro = _INTRO[lang].format(model=model or prediction.id)
    if request.names:
        intro += _ABOUT[lang].format(name=" ".join(request.names))
    segments: list[Any] = [intro, "\n\n"]
    if not chosen:
        what = field_label(f"predictions.{request.endpoint}.{request.fields[0]}", language)
        segments.append(_NOT_HELD[lang].format(what=what))
        claims: tuple = ()
        markdown = "".join(str(s) for s in segments)
    else:
        for fact in chosen:
            segments += ["- ", fact.label, ": ", fact, "\n"]
        scores = [f for f in chosen if f.field_path.rsplit(".", 1)[-1].startswith("probability_")]
        thresholds = [f for f in chosen if f.field_path.rsplit(".", 1)[-1] == "threshold"]
        if scores and thresholds and len(chosen) >= 2:
            s, t = scores[0], thresholds[0]
            if (isinstance(s.source_value, (int, float)) and isinstance(t.source_value, (int, float))
                    and s.source_value != t.source_value
                    and f"{s.source_value:.2f}" == f"{t.source_value:.2f}"):
                segments += ["\n", _BOUNDARY[lang].format(score=s.rendered, threshold=t.rendered)]
        markdown, claims = compose(segments)
    required = required_for_answer(claims, observation_limitations={prediction.id: prediction.required_limitations},
                                   cited_evidence=False) if claims else set()
    limitations = tuple(
        Limitation(LimitationCode(code), text_for(LimitationCode(code), language))
        for code in sorted(required)
    )
    return GroundedAnswer.create(
        session_id=session_id, run_id=run_id, answer_markdown=markdown, claims=claims,
        limitations=limitations, now=now, is_fallback=False,
    )


def prediction_of(observations: Sequence[Observation]) -> Observation | None:
    return next((o for o in observations if o.kind is ObservationKind.PREDICTION), None)
