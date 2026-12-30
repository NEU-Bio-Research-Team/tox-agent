"""Facts a reader may be told without a model, in words the server owns.

Three places need to say "here is what the stored result contains" with no
model prose: the deterministic fallback (a draft failed validation), the
message shown when a run's answer was withheld, and a question that only asks
for a stored field. Before this module each built its own sentence out of
whatever text was nearest -- and one of them copied ``claim.text``, a model's
sentence, into the list of "confirmed" facts (audit 2026-12-29, case h4-038:
a field that said ``unavailable`` carried an interpretation the reviewer had
refused).

A ``PublicFact`` has a label the server composes from the field path, a value
the server read, and the reference that proves it. Nothing a model wrote goes
into it. ``compose`` turns facts into answer markdown *and* the claims behind
them, recording where each value stands, so the page can link a number to its
own record without searching for it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..domain.answer import Claim, ClaimKind
from ..domain.ids import CLAIM, new_id
from ..domain.observation import Observation
from .answer.claim_resolver import _utf16_length, render_number

_ENDPOINT_NAME = {"herg": "hERG", "clintox": "ClinTox", "tox21": "Tox21"}

_PART = {
    "en": {"score": "score", "label": "label", "threshold": "threshold",
           "threshold_source": "threshold source", "active": "result",
           "verdict": "independent-evidence verdict", "mode": "independent-evidence mode",
           "why_undetermined": "why the verdict is undetermined", "state": "state"},
    "vi": {"score": "điểm", "label": "nhãn", "threshold": "ngưỡng",
           "threshold_source": "nguồn ngưỡng", "active": "kết quả",
           "verdict": "kết luận đối chiếu bằng chứng độc lập",
           "mode": "chế độ đối chiếu bằng chứng độc lập",
           "why_undetermined": "lý do chưa phân định", "state": "tình trạng"},
}
_ACTIVE = {"en": {True: "active", False: "inactive"}, "vi": {True: "dương tính", False: "âm tính"}}
_RUNG = {
    "en": {"measured_here": "measurement of this molecule", "measured_nearby": "measurement of close neighbours",
           "recorded_here": "record on this molecule", "label": "drug label",
           "theory": "retrieved theory"},
    "vi": {"measured_here": "phép đo của chính phân tử này", "measured_nearby": "phép đo của chất gần giống",
           "recorded_here": "bản ghi về chính phân tử này", "label": "nhãn thuốc",
           "theory": "lý thuyết truy xuất được"},
}

_PREDICTION_PATH = re.compile(r"^predictions\.(?P<ep>[a-z0-9_]+)\.(?P<field>[a-z_]+)$")
_TOX21_PATH = re.compile(r"^predictions\.tox21\.assays\.(?P<task>[A-Za-z0-9_-]+)\.(?P<field>[a-z_]+)$")
_RUNG_PATH = re.compile(r"^rungs\.(?P<rung>[a-z_]+)\.(?P<field>[a-z_]+)$")


@dataclass(frozen=True, slots=True)
class PublicFact:
    """One stored value, worded by the server."""

    label: str
    rendered: str
    kind: ClaimKind
    observation_id: str
    field_path: str
    source_value: Any
    transform: str = "identity"

    @property
    def text(self) -> str:
        """The claim's own text: the label and the value, never a reading of it."""
        return f"{self.label}: {self.rendered}"


def _lang(language: str) -> str:
    return language if language in _PART else "en"


def field_label(field_path: str, language: str = "en") -> str:
    """A reader's name for a stored field, composed from its path.

    A path this module does not know is returned as it is: the label is then
    the path itself, which is the server's own and says exactly where the
    value lives, instead of a sentence somebody else wrote about it.
    """
    lang = _lang(language)
    part = _PART[lang]
    if (m := _TOX21_PATH.match(field_path)):
        what = {"probability_activity": part["score"], "active": part["active"],
                "threshold": part["threshold"], "threshold_source": part["threshold_source"]
                }.get(m["field"], m["field"].replace("_", " "))
        return f"Tox21 {m['task']} {what}"
    if (m := _PREDICTION_PATH.match(field_path)):
        what = part["score"] if m["field"].startswith("probability_") else part.get(
            m["field"], m["field"].replace("_", " "))
        return f"{_ENDPOINT_NAME.get(m['ep'], m['ep'])} {what}"
    if (m := _RUNG_PATH.match(field_path)):
        return f"{_RUNG[lang].get(m['rung'], m['rung'].replace('_', ' '))} - {part.get(m['field'], m['field'])}"
    if field_path in part:
        return part[field_path]
    return field_path


def distinguishing_digits(score: float, threshold: float, *, start: int = 3, limit: int = 6) -> int:
    """How many decimals show that a score is not the threshold it sits beside.

    A score of 0.4996 beside a threshold of 0.5 reads as a tie at three
    digits and is not one; the reader asked "why does 0.50 get that label?".
    Returns ``start`` when the two already differ, the first number of
    decimals at which they do, or ``limit`` when they are equal to the end.
    """
    for digits in range(start, limit + 1):
        if f"{score:.{digits}f}" != f"{threshold:.{digits}f}":
            return digits
    return limit


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _number_fact(label: str, value: float, *, observation_id: str, path: str, digits: int,
                 language: str) -> PublicFact:
    transform = f"round:{digits}"
    return PublicFact(
        label=label, rendered=render_number(value, transform, language=language),
        kind=ClaimKind.NUMERIC, observation_id=observation_id, field_path=path,
        source_value=value, transform=transform,
    )


def prediction_facts(
    observation: Observation, *, language: str = "en",
    endpoints: Iterable[str] | None = None, tasks: Iterable[str] | None = None,
    with_threshold: bool = True,
) -> list[PublicFact]:
    """The stored prediction, by endpoint and by Tox21 assay, as it stands.

    Whatever the snapshot holds and nothing else: an endpoint the deployment
    did not serve is absent, not substituted, and an assay is listed by the
    name the predictor gave it. Tox21 is never summed into a count or a rank.
    """
    lang = _lang(language)
    predictions = (observation.canonical_payload or {}).get("predictions") or {}
    wanted = set(endpoints) if endpoints is not None else None
    facts: list[PublicFact] = []
    for endpoint in ("herg", "clintox", "tox21"):
        section = predictions.get(endpoint)
        if not isinstance(section, Mapping) or (wanted is not None and endpoint not in wanted):
            continue
        name = _ENDPOINT_NAME[endpoint]
        if endpoint == "tox21":
            assays = section.get("assays") or {}
            wanted_tasks = set(tasks) if tasks is not None else None
            for task, body in assays.items():
                if wanted_tasks is not None and task not in wanted_tasks:
                    continue
                if not isinstance(body, Mapping):
                    continue
                base = f"predictions.tox21.assays.{task}"
                score = _numeric(body.get("probability_activity"))
                threshold = _numeric(body.get("threshold"))
                digits = distinguishing_digits(score, threshold) if score is not None and threshold is not None else 3
                if score is not None:
                    facts.append(_number_fact(f"Tox21 {task} {_PART[lang]['score']}", score,
                                              observation_id=observation.id,
                                              path=f"{base}.probability_activity",
                                              digits=digits, language=language))
                if with_threshold and threshold is not None:
                    facts.append(_number_fact(f"Tox21 {task} {_PART[lang]['threshold']}", threshold,
                                              observation_id=observation.id, path=f"{base}.threshold",
                                              digits=digits, language=language))
                if isinstance(body.get("active"), bool):
                    facts.append(PublicFact(
                        label=f"Tox21 {task} {_PART[lang]['active']}",
                        rendered=_ACTIVE[lang][body["active"]], kind=ClaimKind.CLASSIFICATION,
                        observation_id=observation.id, field_path=f"{base}.active",
                        source_value=body["active"]))
            continue
        probability_field = next((k for k in section if str(k).startswith("probability_")), None)
        base = f"predictions.{endpoint}"
        score = _numeric(section.get(probability_field)) if probability_field else None
        threshold = _numeric(section.get("threshold"))
        digits = distinguishing_digits(score, threshold) if score is not None and threshold is not None else 3
        if score is not None:
            facts.append(_number_fact(f"{name} {_PART[lang]['score']}", score,
                                      observation_id=observation.id,
                                      path=f"{base}.{probability_field}", digits=digits,
                                      language=language))
        if isinstance(section.get("label"), str):
            facts.append(PublicFact(
                label=f"{name} {_PART[lang]['label']}", rendered=section["label"],
                kind=ClaimKind.CLASSIFICATION, observation_id=observation.id,
                field_path=f"{base}.label", source_value=section["label"]))
        if with_threshold and threshold is not None:
            facts.append(_number_fact(f"{name} {_PART[lang]['threshold']}", threshold,
                                      observation_id=observation.id, path=f"{base}.threshold",
                                      digits=digits, language=language))
    return facts


def standing_facts(observation: Observation, *, language: str = "en") -> list[PublicFact]:
    """The independent-evidence check's own fields: verdict, mode, and why a
    verdict is undetermined. Never a reading of them."""
    payload = observation.canonical_payload or {}
    facts = []
    for field in ("verdict", "mode", "why_undetermined"):
        value = payload.get(field)
        if isinstance(value, str) and value:
            facts.append(PublicFact(
                label=field_label(field, language), rendered=value, kind=ClaimKind.CLASSIFICATION,
                observation_id=observation.id, field_path=field, source_value=value))
    return facts


#: What each state of a source lookup means, in the server's words. Four states
#: that must not be told as two: "asked and found nothing" says something about
#: the world; "could not be asked" and "not asked" say nothing about it.
_STATE_MEANING = {
    "en": {
        "found": "records were found",
        "empty": "asked and answered; nothing usable was found",
        "unavailable": "could not be asked (outage, refusal or data scope); this says nothing "
                       "about whether data exists",
        "not_run": "not asked in this run",
    },
    "vi": {
        "found": "đã tìm thấy bản ghi",
        "empty": "đã hỏi và nguồn trả lời; không có bản ghi dùng được",
        "unavailable": "chưa hỏi được (dịch vụ lỗi, bị từ chối hoặc ngoài phạm vi dữ liệu); "
                       "điều này không cho biết có hay không có dữ liệu",
        "not_run": "lượt này chưa hỏi nguồn này",
    },
}
_SOURCE_NAME = {
    "en": {"chembl_this_molecule": "ChEMBL, this molecule", "chembl_neighbours": "ChEMBL, close neighbours",
           "openfda": "openFDA labels"},
    "vi": {"chembl_this_molecule": "ChEMBL, chính phân tử này",
           "chembl_neighbours": "ChEMBL, chất gần giống", "openfda": "nhãn thuốc openFDA"},
}


def lookup_state_segments(observation: Observation, language: str = "en") -> list[str | PublicFact]:
    """One line per source the independent-evidence check asked, saying in the
    server's words what became of the question. Empty when the observation has
    no recorded lookups."""
    lang = _lang(language)
    lookups = (observation.canonical_payload or {}).get("lookups") or {}
    segments: list[str | PublicFact] = []
    for source, view in lookups.items():
        state = (view or {}).get("state") if isinstance(view, Mapping) else None
        if state not in _STATE_MEANING[lang]:
            continue
        name = _SOURCE_NAME[lang].get(source, source)
        fact = PublicFact(
            label=name, rendered=state, kind=ClaimKind.CLASSIFICATION,
            observation_id=observation.id, field_path=f"lookups.{source}.state", source_value=state)
        segments += ["- ", name, ": ", fact, " - ", _STATE_MEANING[lang][state], "\n"]
    return segments


def fact_from_claim(claim: Claim, language: str = "en") -> PublicFact | None:
    """A claim the server resolved from an observation, as a fact -- with the
    server's label for its field, not the claim's own text.

    ``None`` for anything that is not a field-backed value.
    """
    if claim.kind not in (ClaimKind.NUMERIC, ClaimKind.CLASSIFICATION, ClaimKind.COMPARISON):
        return None
    if not (claim.observation_id and claim.field_path and claim.rendered_value):
        return None
    return PublicFact(
        label=field_label(claim.field_path, language), rendered=claim.rendered_value,
        kind=claim.kind, observation_id=claim.observation_id, field_path=claim.field_path,
        source_value=claim.source_value, transform=claim.transform,
    )


def fill(template: str, **facts: PublicFact) -> list[str | PublicFact]:
    """A sentence with named slots, as segments: ``fill("is {v}.", v=fact)``."""
    out: list[str | PublicFact] = []
    for piece in re.split(r"(\{[a-z_]+\})", template):
        name = piece[1:-1] if piece.startswith("{") and piece.endswith("}") else None
        if name is not None and name in facts:
            out.append(facts[name])
        elif piece:
            out.append(piece)
    return out


def compose(segments: Sequence[str | PublicFact]) -> tuple[str, tuple[Claim, ...]]:
    """Answer markdown and the claims behind it, with each value's place.

    A fact stands for one claim however often it is mentioned; every mention
    gets its own span. Spans are in UTF-16 code units of the returned markdown.
    """
    parts: list[str] = []
    length = 0
    order: list[tuple[str, str]] = []
    facts: dict[tuple[str, str], PublicFact] = {}
    ids: dict[tuple[str, str], str] = {}
    marks: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for segment in segments:
        if isinstance(segment, str):
            parts.append(segment)
            length += _utf16_length(segment)
            continue
        key = (segment.observation_id, segment.field_path)
        if key not in facts:
            facts[key] = segment
            ids[key] = new_id(CLAIM)
            marks[key] = []
            order.append(key)
        width = _utf16_length(segment.rendered)
        marks[key].append((length, length + width))
        parts.append(segment.rendered)
        length += width
    claims = tuple(
        Claim(
            claim_id=ids[key], kind=facts[key].kind, text=facts[key].text,
            observation_id=facts[key].observation_id, field_path=facts[key].field_path,
            source_value=facts[key].source_value, rendered_value=facts[key].rendered,
            transform=facts[key].transform, marks=tuple(marks[key]),
        )
        for key in order
    )
    return "".join(parts), claims
