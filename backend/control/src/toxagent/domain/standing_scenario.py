"""What the independent-evidence check would say without a source (M1, U31).

"If I drop D1, does the conclusion change?" is answered on a *copy*: the stored
check is read, the named sources are set aside, and the same rule
(``standing.conclude``) is applied to what remains. Nothing is written. The
stored check, the prediction and the case are exactly what they were, which is
why a scenario can be asked for, read and discarded as often as wanted, and why
"restore the original" is not an operation at all: the original never moved.

Three rules the scenario keeps:

* **A source is a document, not a row.** Setting aside a reading also sets
  aside every other reading from the same document (``origin``), and says so.
  A second paper that restates the first is not a second source (U21).
* **Setting aside is not finding nothing.** A rung left with no reading
  because the reader removed it is reported as such; it is never worded as
  "searched, found nothing".
* **The model's score does not move.** A scenario concerns the evidence; the
  stored prediction is listed as unchanged in every scenario.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from . import standing_words
from .deferral import Deferral
from .standing import (
    LADDER,
    Predicted,
    Reading,
    Rung,
    RungReport,
    SearchState,
    conclude,
)

SCHEMA_VERSION: Final = "standing-scenario-v1"

#: What a reader is told about the scenario's standing, in every scenario.
LABEL: Final = "hypothetical"


def _predicted(payload: Mapping[str, Any]) -> Predicted:
    prediction = payload.get("prediction") or {}
    cutoff = prediction.get("active_below")
    text = (str(int(cutoff)) if isinstance(cutoff, (int, float)) and float(cutoff).is_integer()
            else str(cutoff))
    return Predicted(endpoint=str(prediction.get("endpoint") or ""),
                     active=bool(prediction.get("active")), active_below=text,
                     unit=str(prediction.get("unit") or ""))


def _reading(raw: Mapping[str, Any]) -> Reading:
    verdict = raw.get("verdict")
    return Reading(
        ref=str(raw["ref"]), side=str(raw.get("side") or "unsettled"),
        relation=str(raw.get("relation") or "="), value=raw.get("value"),
        written=raw.get("written"), unit=raw.get("unit"), value_nM=raw.get("value_nM"),
        verdict=Deferral(verdict) if verdict else None, origin=raw.get("origin"),
        molecule=raw.get("molecule"), similarity=raw.get("similarity"), smiles=raw.get("smiles"),
    )


def _state(raw: Mapping[str, Any]) -> SearchState:
    try:
        return SearchState(raw.get("state"))
    except ValueError:
        return SearchState.NOT_RUN


@dataclass(frozen=True, slots=True)
class SourceRow:
    """One source of the stored check, as a reader can pick it."""

    ref: str
    rung: str
    #: ``measurement`` (a value set against the cut-off), ``statement`` (about
    #: this molecule, not a measurement) or ``theory``.
    kind: str
    side: str | None = None
    written: str | None = None
    unit: str | None = None
    relation: str | None = None
    molecule: str | None = None
    origin: str | None = None
    similarity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in {
            "ref": self.ref, "rung": self.rung, "kind": self.kind, "side": self.side,
            "written": self.written, "unit": self.unit, "relation": self.relation,
            "molecule": self.molecule, "origin": self.origin, "similarity": self.similarity,
        }.items() if value is not None}


def sources_of(payload: Mapping[str, Any]) -> list[SourceRow]:
    """Every source the stored check stands on, rung by rung."""
    rows: list[SourceRow] = []
    for rung in (r.value for r in LADDER):
        body = (payload.get("rungs") or {}).get(rung) or {}
        for finding in body.get("findings") or ():
            rows.append(SourceRow(
                ref=str(finding["ref"]), rung=rung, kind="measurement", side=finding.get("side"),
                written=finding.get("written"), unit=finding.get("unit"),
                relation=finding.get("relation"), molecule=finding.get("molecule"),
                origin=finding.get("origin"), similarity=finding.get("similarity")))
        for ref in body.get("statements") or ():
            rows.append(SourceRow(ref=str(ref), rung=rung, kind="statement"))
        for ref in body.get("refs") or ():
            rows.append(SourceRow(ref=str(ref), rung=rung, kind="theory"))
    return rows


@dataclass(frozen=True, slots=True)
class Outcome:
    """The parts of a check a reader acts on."""

    verdict: str
    mode: str
    why_undetermined: str | None
    independent_origins: int
    proposal_direction: str | None
    #: The words of the verdict, in the session's language.
    verdict_label: str

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "verdict_label": self.verdict_label, "mode": self.mode,
                "why_undetermined": self.why_undetermined,
                "independent_origins": self.independent_origins,
                "proposal_direction": self.proposal_direction}


def _outcome(verdict: str, mode: str, why: str | None, origins: int, direction: str | None,
             language: str) -> Outcome:
    return Outcome(verdict, mode, why, origins, direction,
                   standing_words.label("verdict", verdict, language))


def outcome_of(payload: Mapping[str, Any], language: str = "en") -> Outcome:
    """The stored check as it stands."""
    proposal = payload.get("proposal") or {}
    return _outcome(str(payload.get("verdict")), str(payload.get("mode")),
                    payload.get("why_undetermined"), int(payload.get("independent_origins") or 0),
                    proposal.get("direction"), language)


@dataclass(frozen=True, slots=True)
class Scenario:
    """The check with some sources set aside. Never stored."""

    observation_id: str | None
    base: Outcome
    what_if: Outcome
    #: The refs the reader named and the refs set aside with them because they
    #: come from the same document.
    asked: tuple[str, ...]
    set_aside: tuple[tuple[str, str], ...]   # (ref, reason: "named" | "same_document")
    unknown: tuple[str, ...]
    changed: tuple[str, ...]
    sources: tuple[tuple[SourceRow, bool], ...]
    sentence: str
    missing: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return not self.set_aside

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "label": LABEL,
            # A scenario is read, never written: the record, the prediction and the
            # case are what they were. Said in the payload so no client has to infer it.
            "record_changed": False,
            "observation_id": self.observation_id,
            "base": self.base.to_dict(),
            "scenario": self.what_if.to_dict(),
            "changed": list(self.changed),
            "unchanged": [name for name in
                          ("model_prediction", "verdict", "mode", "why_undetermined",
                           "independent_origins", "proposal_direction")
                          if name == "model_prediction" or name not in self.changed],
            "asked": list(self.asked),
            "set_aside": [{"ref": ref, "reason": reason} for ref, reason in self.set_aside],
            "unknown_refs": list(self.unknown),
            "missing": list(self.missing),
            "sources": [{**row.to_dict(), "set_aside": aside} for row, aside in self.sources],
            "sentence": self.sentence,
        }


_WORDS = {
    "en": {
        "none": "Nothing is set aside; this is the stored check.",
        "same": "Setting aside {n} source(s) leaves the verdict “{verdict}” unchanged; {origins} "
                "independent source(s) remain.",
        "changed": "Setting aside {n} source(s) moves the verdict from “{before}” to “{after}”.",
        "detail_mode": " The mode goes from {before} to {after}.",
        "detail_origins": " The independent sources go from {before} to {after}.",
        "tail": " This is a what-if on a copy: the stored check, the model's score and the case "
                "are unchanged.",
        "same_document": " ({n} more from the same document were set aside with them.)",
    },
    "vi": {
        "none": "Chưa bỏ nguồn nào; đây là kết quả kiểm tra đã lưu.",
        "same": "Bỏ {n} nguồn không làm đổi kết luận “{verdict}”; còn {origins} nguồn độc lập.",
        "changed": "Bỏ {n} nguồn làm kết luận đổi từ “{before}” sang “{after}”.",
        "detail_mode": " Chế độ đổi từ {before} sang {after}.",
        "detail_origins": " Số nguồn độc lập đổi từ {before} sang {after}.",
        "tail": " Đây là phép thử giả định trên bản sao: kết quả kiểm tra đã lưu, điểm của mô hình "
                "và hồ sơ không đổi.",
        "same_document": " (Có thêm {n} bản ghi cùng tài liệu bị bỏ theo.)",
    },
}


def without(
    payload: Mapping[str, Any], exclude: Sequence[str], *, language: str = "en",
    observation_id: str | None = None,
) -> Scenario:
    """The stored check with ``exclude`` set aside, and what that changes.

    ``exclude`` names sources by ref. A ref the check does not hold is reported
    in ``unknown`` and changes nothing; asking about it is not an error, it is
    an answer ("no such source in this check").
    """
    lang = language if language in _WORDS else "en"
    words = _WORDS[lang]
    rows = sources_of(payload)
    by_ref = {row.ref: row for row in rows}
    asked = tuple(dict.fromkeys(exclude))
    unknown = tuple(ref for ref in asked if ref not in by_ref)
    named = [ref for ref in asked if ref in by_ref]
    documents = {by_ref[ref].origin for ref in named if by_ref[ref].origin}
    aside: dict[str, str] = {ref: "named" for ref in named}
    for row in rows:
        if row.ref not in aside and row.origin and row.origin in documents:
            aside[row.ref] = "same_document"

    predicted = _predicted(payload)
    reports: list[RungReport] = []
    direct: tuple[Reading, ...] = ()
    nearby: tuple[Reading, ...] = ()
    for rung in LADDER:
        raw = (payload.get("rungs") or {}).get(rung.value) or {}
        state = _state(raw)
        findings = tuple(_reading(f) for f in raw.get("findings") or () if f["ref"] not in aside)
        statements = tuple(r for r in raw.get("statements") or () if r not in aside)
        refs = tuple(r for r in raw.get("refs") or () if r not in aside)
        had_any = bool(raw.get("findings") or raw.get("statements") or raw.get("refs"))
        has_any = bool(findings or statements or refs)
        if had_any and not has_any and state is SearchState.FOUND:
            # Set aside by the reader, not found empty: the rung simply has
            # nothing left to stand on in this scenario.
            state = SearchState.EMPTY
        reports.append(RungReport(rung, state, findings=findings, statements=statements, refs=refs))
        if rung is Rung.MEASURED_HERE:
            direct = findings
        elif rung is Rung.MEASURED_NEARBY:
            nearby = findings

    original_state_here = _state((payload.get("rungs") or {}).get(Rung.MEASURED_HERE.value) or {})
    standing = conclude(
        predicted, reports, direct, nearby,
        unplaced_here=1 if payload.get("why_undetermined") == "unit_not_placed" else 0,
        measured_here_search=original_state_here
        if original_state_here is SearchState.UNAVAILABLE else None,
        similarity_floor=(payload.get("proposal") or {}).get("similarity_floor"),
    )
    base = outcome_of(payload, lang)
    after = _outcome(
        standing.verdict.value, standing.mode.value,
        standing.why_undetermined.value if standing.why_undetermined else None,
        standing.independent_origins,
        standing.proposal.direction.value if standing.proposal else None, lang)

    changed = tuple(name for name, was, now in (
        ("verdict", base.verdict, after.verdict), ("mode", base.mode, after.mode),
        ("why_undetermined", base.why_undetermined, after.why_undetermined),
        ("independent_origins", base.independent_origins, after.independent_origins),
        ("proposal_direction", base.proposal_direction, after.proposal_direction),
    ) if was != now)

    n_named = len(named)
    n_same_document = sum(1 for reason in aside.values() if reason == "same_document")
    if not aside:
        sentence = words["none"]
    elif "verdict" in changed:
        sentence = words["changed"].format(n=len(aside), before=base.verdict_label,
                                           after=after.verdict_label)
        if "mode" in changed:
            sentence += words["detail_mode"].format(before=base.mode, after=after.mode)
        if "independent_origins" in changed:
            sentence += words["detail_origins"].format(before=base.independent_origins,
                                                       after=after.independent_origins)
    else:
        sentence = words["same"].format(n=len(aside), verdict=after.verdict_label,
                                        origins=after.independent_origins)
        if "mode" in changed:
            sentence += words["detail_mode"].format(before=base.mode, after=after.mode)
        if "independent_origins" in changed:
            sentence += words["detail_origins"].format(before=base.independent_origins,
                                                       after=after.independent_origins)
    if n_same_document and n_named:
        sentence += words["same_document"].format(n=n_same_document)
    if aside:
        sentence += words["tail"]

    return Scenario(
        observation_id=observation_id, base=base, what_if=after, asked=asked,
        set_aside=tuple(aside.items()), unknown=unknown, changed=changed,
        sources=tuple((row, row.ref in aside) for row in rows), sentence=sentence,
        missing=tuple(standing.missing),
    )
