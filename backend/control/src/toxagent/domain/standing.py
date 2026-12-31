"""Standing: how far independent evidence is allowed to speak about one prediction.

``deferral.py`` turns *one measured value of this molecule* into a three-valued
verdict. That is the whole story only for a molecule somebody has measured. A
compound just announced by a regulator usually has no hERG IC50 in any database,
and a verdict derived from a different molecule's number, or from a clinical QT
statement, is a different kind of claim. This module is the rule that keeps the
two apart, so the difference is code rather than something a model remembers.

One path, not two modes. The ladder is climbed for every subject and every rung
is reported, searched-and-empty included. "Known compound" and "new compound"
are *outcomes* of the climb (``Mode``), never a classification made before it:
a classifier at the head would commit to a story and then look for support.

======================  ====================================================
Rung                    What it is
======================  ====================================================
``measured_here``       A comparable measurement of **this molecule**: same
                        structure, same target, same readout, a number. The
                        only rung that can produce a verdict.
``recorded_here``       Something recorded about this molecule that is not a
                        comparable measurement: a label's clinical QTc
                        statement, a regulator's remark that the in vitro
                        hERG study was inadequate. Context, never a verdict:
                        clinical QT at therapeutic exposure is not channel
                        potency (sotalol blocks hERG weakly and is a
                        torsadogen).
``measured_nearby``     A comparable measurement of **another molecule**.
                        A proposal, with the neighbour's own value and its
                        similarity beside it.
``mechanism``           Theory applied to the structure. Not computed here: the
                        server cannot judge a pharmacophore argument, so this
                        rung only records *that* theory was retrieved and by
                        which refs. A proposal at most.
======================  ====================================================

Four rules, each one a way an agent over-claims:

1. **Only ``measured_here`` yields a verdict.** Everything else leaves the verdict
   ``undetermined`` and says why.
2. **Direct measurements that disagree are not resolved here.** Which assay is
   right is an assay judgement (see ``measurement_value``: no default
   tolerance). The verdict is ``undetermined`` with the refs on both sides.
3. **A source that could not be asked is not an empty source.** ``unavailable``
   and ``empty`` mean opposite things afterwards, as the gap ledger already
   holds.
4. **A proposal never borrows a verdict's vocabulary.** A neighbour's reading
   carries a side (``active``/``inactive``/``unsettled``), never ``defer``; and
   ``may_say`` / ``must_not_say`` are part of the result.

Nothing here calls a model or a network. See docs/agent-layer/evidence-standing.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from .deferral import Deferral, evidence_verdict
from .evidence_relation import Comparability
from .measurement_value import ConstraintKind, NumericConstraint, Verdict
from . import standing_words

SCHEMA_VERSION = "evidence-standing-v1"

#: The rule, in the words a reviewer is shown beside the findings it applies to.
RULE = (
    "verdict: take the comparable measurements of THIS molecule (same structure, target, readout "
    "IC50 and species), one per document. Each is set against the declared cut-off: active if its "
    "value permits only values below it, inactive if only values at or above it, unsettled if it "
    "permits both. corroborated if every settled one is on the predicted side; defer if every "
    "settled one is on the other side; undetermined if there is none, none is settled, or they "
    "disagree. mode: direct if a comparable measurement of this molecule exists, indirect if only "
    "records about it in another readout, other molecules or theory exist, none if nothing was found. "
    "Another molecule's value or a clinical statement never sets the verdict."
)


class Rung(str, Enum):
    MEASURED_HERE = "measured_here"
    RECORDED_HERE = "recorded_here"
    MEASURED_NEARBY = "measured_nearby"
    MECHANISM = "mechanism"


#: Climb order. The first rung with a finding sets the mode.
LADDER: tuple[Rung, ...] = (
    Rung.MEASURED_HERE, Rung.RECORDED_HERE, Rung.MEASURED_NEARBY, Rung.MECHANISM,
)


class SearchState(str, Enum):
    """What happened when a rung's source was asked. Four states, not two."""

    FOUND = "found"
    #: Asked, answered, and nothing usable. A correct outcome.
    EMPTY = "empty"
    #: Could not be asked (outage, refusal, data scope). Says nothing about the
    #: world; a later call asks again.
    UNAVAILABLE = "unavailable"
    NOT_RUN = "not_run"


class Mode(str, Enum):
    #: A comparable measurement of this molecule exists. A verdict is possible.
    DIRECT = "direct"
    #: Only records about it, other molecules, or theory. Proposals only.
    INDIRECT = "indirect"
    #: Nothing found on any rung.
    NONE = "none"


class Why(str, Enum):
    """Why a verdict is ``undetermined``. Absent when it is not."""

    NO_DIRECT_MEASUREMENT = "no_direct_measurement"
    BOUND_DOES_NOT_SETTLE = "bound_does_not_settle"
    DIRECT_MEASUREMENTS_DISAGREE = "direct_measurements_disagree"
    UNIT_NOT_PLACED = "unit_not_placed"
    SOURCE_UNAVAILABLE = "source_unavailable"


class Direction(str, Enum):
    """A neighbour vote's direction relative to the prediction. Never ``defer``."""

    SUPPORTS = "supports"
    OPPOSES = "opposes"
    MIXED = "mixed"
    SILENT = "silent"


@dataclass(frozen=True, slots=True)
class Predicted:
    """The prediction being checked, read from the server's own artifact."""

    endpoint: str
    active: bool
    #: The potency cut-off that defines "active" for this endpoint. Declared by
    #: the caller: it is a property of the label, not of this module.
    active_below: str
    unit: str


@dataclass(frozen=True, slots=True)
class Record:
    """One retrieved record, already reduced to what the rule needs.

    ``same_molecule`` and ``comparability`` are decided by the server (structure
    identity and ``EvidenceScope.compare``), never taken from a model.
    """

    ref: str
    same_molecule: bool
    comparability: Comparability
    constraint: NumericConstraint
    #: The document the value came from: two rows of one experiment are one
    #: origin, however many databases carry them.
    origin: str | None = None
    #: Similarity in 0..1, for another molecule.
    similarity: float | None = None
    molecule: str | None = None
    #: A neighbour's structure, for drawing only (it is not shown to a model).
    smiles: str | None = None


def rung_of(record: Record) -> Rung | None:
    """The rung a record stands on, or ``None`` when it stands on none.

    A record about another molecule that is not a comparable measurement is not
    a rung-3 finding: a different endpoint of a different molecule is neither
    this molecule's nor a usable neighbour.
    """
    comparable_number = (
        record.comparability is Comparability.COMPARABLE and record.constraint.placed
    )
    if record.same_molecule:
        return Rung.MEASURED_HERE if comparable_number else Rung.RECORDED_HERE
    return Rung.MEASURED_NEARBY if comparable_number else None


@dataclass(frozen=True, slots=True)
class Reading:
    """One measurement set against the prediction's cut-off.

    ``verdict`` is set for a reading of *this molecule* only. A neighbour's
    reading has a ``side`` and nothing that sounds like a verdict (rule 4).
    """

    ref: str
    side: str  # "active", "inactive" or "unsettled"
    relation: str
    #: The number as a number, so a numeric claim can equal it exactly; the
    #: source's own spelling is ``written``.
    value: float | None
    written: str | None
    unit: str | None
    #: The same value in the canonical unit (nM), so a claim can quote it without
    #: a conversion the validator does not do. Only for a point value.
    value_nM: float | None = None
    verdict: Deferral | None = None
    origin: str | None = None
    molecule: str | None = None
    similarity: float | None = None
    smiles: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"ref": self.ref, "side": self.side, "relation": self.relation,
                                "value": self.value, "written": self.written, "unit": self.unit}
        if self.value_nM is not None:
            data["value_nM"] = self.value_nM
        if self.verdict is not None:
            data["verdict"] = self.verdict.value
        if self.origin:
            data["origin"] = self.origin
        if self.molecule:
            data["molecule"] = self.molecule
        if self.similarity is not None:
            data["similarity"] = round(self.similarity, 3)
        if self.smiles:
            data["smiles"] = self.smiles
        return data


@dataclass(frozen=True, slots=True)
class RungReport:
    rung: Rung
    state: SearchState
    findings: tuple[Reading, ...] = ()
    #: Refs of records that stand on this rung without being a measurement.
    statements: tuple[str, ...] = ()
    #: Retrieved theory, for the mechanism rung. The server cannot judge it.
    refs: tuple[str, ...] = ()

    def summary(self) -> dict[str, Any] | None:
        """Counts and extremes over every finding, so a claim about "the lowest" or
        "how many" cites a field instead of a model's reading of a truncated list."""
        if not self.findings:
            return None
        sides = [f.side for f in self.findings]
        nanomolar = [f.value_nM for f in self.findings if f.value_nM is not None]
        data: dict[str, Any] = {"count": len(self.findings), "active": sides.count("active"),
                                "inactive": sides.count("inactive"),
                                "unsettled": sides.count("unsettled")}
        if nanomolar:
            data["min_nM"], data["max_nM"] = min(nanomolar), max(nanomolar)
        return data

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"state": self.state.value}
        if self.findings:
            data["summary"] = self.summary()
            data["findings"] = [f.to_dict() for f in self.findings]
        if self.statements:
            data["statements"] = list(self.statements)
        if self.refs:
            data["refs"] = list(self.refs)
        return data


@dataclass(frozen=True, slots=True)
class Proposal:
    """What neighbours suggest. A suggestion, never a verdict."""

    direction: Direction
    active: int
    inactive: int
    unsettled: int
    similarity_floor: float | None

    def to_dict(self) -> dict[str, Any]:
        return {"direction": self.direction.value, "neighbours_active": self.active,
                "neighbours_inactive": self.inactive, "neighbours_unsettled": self.unsettled,
                "similarity_floor": self.similarity_floor,
                "reading": "a proposal from other molecules' measurements; it is not a "
                           "measurement of this molecule and cannot defer or corroborate"}


#: What each outcome means, in sentences a claim can cite, lives in `standing_words`
#: in every language a session can have. The reviewer judges a claim against the field
#: it cites, so a gloss the model adds to "mode is direct" is unsupported unless the
#: gloss is itself a field (live 2026-12-24: three of fourteen claims were held back
#: for exactly that); and the sentence has to be in the answer's own language, or a
#: Vietnamese answer carries an English sentence in the middle of it (live 2026-12-28).

_MAY_SAY_VERDICT = (
    "a measured value of this molecule, with its relation and unit, corroborates or "
    "contradicts the prediction at the declared cut-off",
)
_MAY_SAY_PROPOSAL = (
    "no comparable measurement of this molecule settles the prediction, and why",
    "other molecules' measurements, or the mechanism, suggest or are consistent with a side",
    "what would settle it: a measurement of this molecule at the declared cut-off",
)
_MUST_NOT_SAY_PROPOSAL = (
    "contradicts / corroborates / confirms / refutes / the prediction is wrong or right",
    "a neighbour's or a class's number as if it were this molecule's",
    "a clinical QT statement as if it were channel potency",
)


@dataclass(frozen=True, slots=True)
class Standing:
    verdict: Deferral
    mode: Mode
    why_undetermined: Why | None
    rungs: tuple[RungReport, ...]
    independent_origins: int
    proposal: Proposal | None
    missing: tuple[str, ...]
    predicted: Predicted
    may_say: tuple[str, ...] = field(default=())
    must_not_say: tuple[str, ...] = field(default=())

    def rung(self, rung: Rung) -> RungReport:
        return next(r for r in self.rungs if r.rung is rung)

    def to_dict(self, language: str = "en") -> dict[str, Any]:
        """The canonical payload. ``language`` picks the words of ``readings`` and
        ``labels``; every key, value and number is the same in any language."""
        words = standing_words
        data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "language": language if language in words.LABELS else "en",
            "verdict": self.verdict.value,
            "mode": self.mode.value,
            "prediction": {"endpoint": self.predicted.endpoint,
                           "active": self.predicted.active,
                           # A number, so a claim stating the cut-off can cite it; the
                           # unit-bearing key lets that claim carry its unit.
                           "active_below": float(self.predicted.active_below),
                           f"active_below_{_unit_key(self.predicted.unit)}":
                               float(self.predicted.active_below),
                           "unit": self.predicted.unit},
            "readings": {
                "verdict": words.reading("verdict", self.verdict.value, language),
                "mode": words.reading("mode", self.mode.value, language),
                "states": {state.value: words.reading("state", state.value, language)
                           for state in dict.fromkeys(r.state for r in self.rungs)},
            },
            # What a person calls each machine key. Prose uses these, never the key.
            "labels": {
                "verdict": words.label("verdict", self.verdict.value, language),
                "mode": words.label("mode", self.mode.value, language),
                "rungs": {r.rung.value: words.label("rung", r.rung.value, language) for r in self.rungs},
                "states": {state.value: words.label("state", state.value, language)
                           for state in dict.fromkeys(r.state for r in self.rungs)},
            },
            # Keyed by rung so a claim can cite a stable path such as
            # rungs.measured_here.findings.0.value.
            "rungs": {r.rung.value: r.to_dict() for r in self.rungs},
            "independent_origins": self.independent_origins,
            "missing": list(self.missing),
            "may_say": list(self.may_say),
            "must_not_say": list(self.must_not_say),
        }
        if self.why_undetermined is not None:
            data["why_undetermined"] = self.why_undetermined.value
            data["labels"]["why_undetermined"] = words.label("why", self.why_undetermined.value, language)
        if self.proposal is not None:
            data["proposal"] = self.proposal.to_dict()
        return data


def _unit_key(unit: str) -> str:
    return unit.replace("µ", "u")


def _parts(constraint: NumericConstraint) -> tuple[str, float | None, str | None, str | None]:
    try:
        number = float(constraint.raw_value) if constraint.raw_value is not None else None
    except ValueError:
        number = None
    return constraint.comparator or "=", number, constraint.raw_value, constraint.raw_unit


def _nanomolar(constraint: NumericConstraint) -> float | None:
    if (constraint.kind is ConstraintKind.EXACT and constraint.canonical_unit == "nM"
            and constraint.low is not None):
        return float(constraint.low)
    return None


def _side(constraint: NumericConstraint, predicted: Predicted) -> str:
    answer = constraint.permits_threshold(predicted.active_below, predicted.unit, direction="below")
    return {Verdict.YES: "active", Verdict.NO: "inactive"}.get(answer, "unsettled")


def _own_reading(record: Record, predicted: Predicted) -> Reading:
    relation, value, written, unit = _parts(record.constraint)
    return Reading(
        ref=record.ref, side=_side(record.constraint, predicted), relation=relation,
        value=value, written=written, unit=unit, value_nM=_nanomolar(record.constraint),
        origin=record.origin, molecule=record.molecule,
        verdict=evidence_verdict(
            predicted_active=predicted.active, evidence=record.constraint,
            active_below=predicted.active_below, unit=predicted.unit),
    )


def _neighbour_reading(record: Record, predicted: Predicted) -> Reading:
    relation, value, written, unit = _parts(record.constraint)
    return Reading(
        ref=record.ref, side=_side(record.constraint, predicted), relation=relation,
        value=value, written=written, unit=unit, value_nM=_nanomolar(record.constraint),
        origin=record.origin, molecule=record.molecule, similarity=record.similarity,
        smiles=record.smiles,
    )


def _dedupe(readings: Sequence[Reading]) -> tuple[Reading, ...]:
    """One reading per (origin, molecule) -- and never by arrival order.

    A document's repeated rows are one experiment reported more than once, so they stand as one
    reading: the same one whichever row arrived first (``_representative``). But rows of one
    document that *disagree* about which side of the cut-off the molecule is on are not a
    repetition. Keeping only the first would let the order the rows arrived in decide between
    ``corroborated`` and ``defer`` (PR D of the K1-K5 plan); the conflict is kept, every such
    row, so the verdict rule sees it and answers ``undetermined``. A reading with no origin is
    kept as it is, since nothing says it duplicates another."""
    groups: dict[tuple[str, str], list[Reading]] = {}
    arrival: list[tuple[str, str] | Reading] = []
    for reading in readings:
        if reading.origin is None:
            arrival.append(reading)
            continue
        key = (reading.origin, reading.molecule or "")
        if key not in groups:
            groups[key] = []
            arrival.append(key)
        groups[key].append(reading)
    kept: list[Reading] = []
    for item in arrival:
        if isinstance(item, Reading):
            kept.append(item)
            continue
        rows = groups[item]
        sides = {r.side for r in rows} - {"unsettled"}
        if len(sides) > 1:
            kept.extend(sorted(rows, key=_reading_order))
        else:
            kept.append(min(rows, key=_representative))
    return tuple(kept)


def _reading_order(reading: Reading) -> tuple[str, str, str]:
    return (reading.ref, reading.written or "", reading.unit or "")


def _representative(reading: Reading) -> tuple[bool, str, str, str]:
    """The row that stands for a group of agreeing rows: a row that settles the side beats one
    that does not, then the lowest ref, so the choice is a property of the rows and not of their
    order."""
    return (reading.side == "unsettled", *_reading_order(reading))


def _direct_verdict(readings: Sequence[Reading]) -> tuple[Deferral, Why | None]:
    if not readings:
        return Deferral.UNDETERMINED, Why.NO_DIRECT_MEASUREMENT
    determinate = {r.verdict for r in readings if r.verdict is not Deferral.UNDETERMINED}
    if not determinate:
        return Deferral.UNDETERMINED, Why.BOUND_DOES_NOT_SETTLE
    if len(determinate) > 1:
        # One reading says active and another inactive. Choosing between assays
        # is a judgement about the assays, not about arithmetic.
        return Deferral.UNDETERMINED, Why.DIRECT_MEASUREMENTS_DISAGREE
    return determinate.pop(), None


def _proposal(readings: Sequence[Reading], predicted: Predicted,
              floor: float | None) -> Proposal | None:
    """One vote per neighbouring *molecule*, not per row: a molecule measured in
    five papers is one neighbour, and one whose papers disagree is ``unsettled``."""
    if not readings:
        return None
    by_molecule: dict[str, set[str]] = {}
    for reading in readings:
        by_molecule.setdefault(reading.molecule or reading.ref, set()).add(reading.side)
    sides = []
    for found in by_molecule.values():
        determinate = found - {"unsettled"}
        sides.append(determinate.pop() if len(determinate) == 1 else "unsettled")
    active, inactive = sides.count("active"), sides.count("inactive")
    unsettled = len(sides) - active - inactive
    if active and inactive:
        direction = Direction.MIXED
    elif not (active or inactive):
        direction = Direction.SILENT
    else:
        direction = Direction.SUPPORTS if (active > 0) == predicted.active else Direction.OPPOSES
    return Proposal(direction, active, inactive, unsettled, floor)


def _rung_state(found: Sequence[Any], asked: SearchState) -> SearchState:
    """A rung is ``found`` when something usable stands on it. A source that answered
    with rows none of which belong here -- ChEMBL's four sotalol rows are a Potency
    and an AC50, not an IC50 -- has answered, and the rung is ``empty``. Live
    2026-12-24: reporting the source's state made sotalol ``mode: direct`` beside
    ``why_undetermined: no_direct_measurement``."""
    if found:
        return SearchState.FOUND
    return SearchState.EMPTY if asked is SearchState.FOUND else asked


def assess(
    predicted: Predicted,
    records: Iterable[Record],
    *,
    searched: Mapping[Rung, SearchState] | None = None,
    theory_refs: Sequence[str] = (),
    similarity_floor: float | None = None,
) -> Standing:
    """Climb the ladder over what was retrieved and say what it licenses.

    ``searched`` carries what happened when each rung's source was asked; a rung
    with records is ``found`` whatever they say, and a rung absent from it is
    ``not_run``.
    """
    searched = dict(searched or {})
    by_rung: dict[Rung, list[Record]] = {rung: [] for rung in LADDER}
    unplaced_here = 0
    for record in records:
        rung = rung_of(record)
        if rung is not None:
            by_rung[rung].append(record)
        if (record.same_molecule and record.comparability is Comparability.COMPARABLE
                and record.constraint.kind is ConstraintKind.UNKNOWN_UNIT):
            unplaced_here += 1

    reports: list[RungReport] = []
    direct: tuple[Reading, ...] = ()
    nearby: tuple[Reading, ...] = ()
    for rung in LADDER:
        found = by_rung[rung]
        if rung is Rung.MECHANISM:
            state = SearchState.FOUND if theory_refs else searched.get(rung, SearchState.NOT_RUN)
            reports.append(RungReport(rung, state, refs=tuple(theory_refs)))
            continue
        state = _rung_state(found, searched.get(rung, SearchState.NOT_RUN))
        if rung is Rung.MEASURED_HERE:
            direct = _dedupe([_own_reading(r, predicted) for r in found])
            reports.append(RungReport(rung, state, findings=direct))
        elif rung is Rung.MEASURED_NEARBY:
            nearby = _dedupe([_neighbour_reading(r, predicted) for r in found])
            reports.append(RungReport(rung, state, findings=nearby))
        else:
            reports.append(RungReport(rung, state, statements=tuple(r.ref for r in found)))

    return conclude(
        predicted, tuple(reports), direct, nearby, unplaced_here=unplaced_here,
        measured_here_search=searched.get(Rung.MEASURED_HERE), similarity_floor=similarity_floor,
    )


def conclude(
    predicted: Predicted,
    reports: Sequence[RungReport],
    direct: Sequence[Reading],
    nearby: Sequence[Reading],
    *,
    unplaced_here: int = 0,
    measured_here_search: SearchState | None = None,
    similarity_floor: float | None = None,
) -> Standing:
    """What the rungs license, given the readings that stand on them.

    Split out of ``assess`` so the same rule can be applied to a *different*
    set of readings -- the scenario "what if this source were set aside"
    (``standing_scenario``) -- without a second copy of the rule that could
    drift from this one.
    """
    reports = list(reports)
    verdict, why = _direct_verdict(direct)
    if why is Why.NO_DIRECT_MEASUREMENT:
        if unplaced_here:
            why = Why.UNIT_NOT_PLACED
        elif measured_here_search is SearchState.UNAVAILABLE:
            why = Why.SOURCE_UNAVAILABLE

    found_rungs = {r.rung for r in reports if r.state is SearchState.FOUND}
    if Rung.MEASURED_HERE in found_rungs:
        mode = Mode.DIRECT
    elif found_rungs:
        mode = Mode.INDIRECT
    else:
        mode = Mode.NONE

    missing: list[str] = []
    cut = f"{predicted.active_below} {predicted.unit}"
    if why is Why.NO_DIRECT_MEASUREMENT or why is Why.SOURCE_UNAVAILABLE:
        missing.append(f"a comparable measurement of this molecule against the {cut} cut-off")
    elif why is Why.UNIT_NOT_PLACED:
        missing.append("this molecule's value in a unit the product can place")
    elif why is Why.BOUND_DOES_NOT_SETTLE:
        missing.append(f"a value of this molecule that does not straddle the {cut} cut-off")
    elif why is Why.DIRECT_MEASUREMENTS_DISAGREE:
        missing.append("a judgement of which direct measurement's assay is the reference")
    for rung in (Rung.MEASURED_HERE, Rung.RECORDED_HERE, Rung.MEASURED_NEARBY):
        if next(r for r in reports if r.rung is rung).state is SearchState.UNAVAILABLE:
            missing.append(f"{rung.value}: the source could not be asked; this says nothing "
                           "about whether the evidence exists")

    # A proposal exists only where the verdict does not: neighbours add nothing
    # to a determinate verdict, and stay listed on their own rung.
    proposal = (_proposal(nearby, predicted, similarity_floor)
                if verdict is Deferral.UNDETERMINED else None)

    return Standing(
        verdict=verdict, mode=mode, why_undetermined=why, rungs=tuple(reports),
        independent_origins=len({r.origin or r.ref for r in direct}),
        proposal=proposal, missing=tuple(missing), predicted=predicted,
        may_say=_MAY_SAY_VERDICT if verdict is not Deferral.UNDETERMINED else _MAY_SAY_PROPOSAL,
        must_not_say=() if verdict is not Deferral.UNDETERMINED else _MUST_NOT_SAY_PROPOSAL,
    )
