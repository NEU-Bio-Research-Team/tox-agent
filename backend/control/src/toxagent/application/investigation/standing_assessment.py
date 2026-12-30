"""What independent evidence licenses about one prediction (the evidence ladder).

The server does the climb (``domain/standing.py``): it reads the bound analysis's own
prediction, resolves the molecule's identity, asks ChEMBL and openFDA, and turns what
came back into one observation a claim can cite. The model supplies only what a server
cannot: values it **read** in literature (each verified to appear in the cited record as
written), and the theory records it retrieved for the mechanism rung. It never names the
prediction, the cut-off, the molecule or a rung -- a model that could would be able to
steer the verdict.

What this will not do: say ``defer`` or ``corroborated`` from anything but a comparable
measurement of this molecule; send a structure anywhere (only the InChIKey and SMILES go
to ChEMBL, the product *names* go to openFDA); treat a source that could not be asked as
one that had nothing.

The tool in ``tools/definitions/standing.py`` is an adapter over this. It owns the input
schema, and it supplies ``project``, the function that turns the canonical result into
what the model is shown, because that view puts regulator text in a trust envelope and
the envelope belongs to the tool plane; an application service that imported it would
make ``application`` depend on ``tools``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, Sequence

from ...domain import explainer_validation, standing as st
from ...domain import exposure_margin as em
from ...domain.errors import AnalysisNotFound, EvidenceUnavailable, InvalidRequest, ToolDenied
from ...domain.events import EventType
from ...domain.evidence import EvidenceRecord, EvidenceStatus
from ...domain.evidence_text import EvidenceFullText, EvidencePassage
from ...domain.evidence_relation import Comparability, EvidenceScope
from ...domain.measurement_value import NumericConstraint
from ...domain.observation import Observation, ObservationKind, Producer
from ...platform.config import IndependentEvidenceSettings
from ...research.interfaces import SearchHit
from ...research.measurement import is_measured_value, measurement_constraint, measurement_scope
from ...research.normalization import hit_to_evidence
from ...research.policy import decide_acceptance
from ...research.relevance import RELEVANCE_POLICY_VERSION
from ..conversation.subject_resolution import binding_of
from ..tool_context import ToolContext
from . import scientific_case_service
from .assay_subject import assay_subject

RECEIPT_SCHEMA = "independent-lookup-v1"

#: The three questions the server asks, by the source that answers each. A
#: lookup is per source; a rung is per kind of evidence, and ``recorded_here``
#: also holds ChEMBL rows of this molecule that are not an IC50, so the two are
#: not the same list and are not keyed alike.
SOURCE_HERE, SOURCE_NEAR, SOURCE_FDA = "chembl_this_molecule", "chembl_neighbours", "openfda"
RUNG_OF_SOURCE = {SOURCE_HERE: st.Rung.MEASURED_HERE, SOURCE_NEAR: st.Rung.MEASURED_NEARBY,
                  SOURCE_FDA: st.Rung.RECORDED_HERE}

#: What the predictor's hERG label means, declared here because the label is a
#: property of the training data and the policy, not of the arithmetic. The
#: project's benchmark rule (docs/results/agent-benchmark-briefing-2026-10-22.md):
#: "hERG blocker if patch-clamp IC50 < 10 µM". The training set's own definition
#: has not been re-checked against its primary source for this module.
HERG_ACTIVE_BELOW = ("10", "µM")
#: The label is defined on IC50 of human hERG. A Ki, an AC50 or a percent
#: inhibition is another measurement and stands on the ``recorded_here`` rung.
HERG_SCOPE = EvidenceScope(endpoint="herg", target_id="CHEMBL240", readout="IC50",
                           species="Homo sapiens")

_KNOWN_UNITS = ("pM", "nM", "µM", "uM", "mM", "M")


class TranscribedReading(Protocol):
    """A value the model read in a record, as the tool schema delivers it."""

    evidence_id: str
    value: str
    unit: str
    relation: str
    readout: str
    subject: str
    molecule_name: str | None


@dataclass(frozen=True)
class StandingRequest:
    """What a call asks for, as the tool schema validated it."""

    analysis_id: str | None = None
    target: str = "herg"
    transcribed: Sequence[TranscribedReading] = ()
    theory_evidence_ids: Sequence[str] = ()
    refresh: bool = False


@dataclass(frozen=True)
class StandingOutcome:
    observation: Observation
    #: The full result, as stored on the observation.
    canonical: dict[str, Any]
    #: The observation, then the records whose content the model was shown, which count as read.
    observation_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Identity:
    inchikey: str | None
    names: tuple[str, ...]
    properties: dict[str, Any]
    resolved: bool
    #: Names of records with the same connectivity (stereoisomers, salts): the
    #: drug's own name often sits there when the submitted structure has no stereo.
    same_connectivity_names: tuple[str, ...] = ()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _scope_without_ligand(facts: dict[str, Any]) -> EvidenceScope:
    # Whether the molecule is the same is decided by the server from the parent
    # id; comparing ChEMBL ids of a salt and its parent would call them two.
    scope = measurement_scope({**facts, "species": facts.get("species")
                               or facts.get("target_organism")}, endpoint="herg")
    return replace(scope, ligand_id=None)


def _record(evidence: EvidenceRecord) -> st.Record | None:
    facts = dict(evidence.normalized_facts or {})
    same = facts.get("molecule_match") == "same" or facts.get("record_kind") in (
        "label_passage", "response_letter_passage")
    if is_measured_value(facts):
        comparability = HERG_SCOPE.compare(_scope_without_ligand(facts), measurement=True).state
        constraint = measurement_constraint(facts)
    else:
        comparability = Comparability.NOT_ASSESSED
        constraint = NumericConstraint.not_assessed()
    return st.Record(
        ref=evidence.id, same_molecule=same, comparability=comparability, constraint=constraint,
        origin=str(facts.get("document_chembl_id") or facts.get("label_set_id")
                   or facts.get("file_name") or evidence.id),
        similarity=facts.get("similarity"),
        molecule=str(facts.get("parent_molecule_chembl_id") or "") or None,
        smiles=str(facts.get("neighbour_smiles") or "") or None,
    )


async def _identity(compound_provider, smiles: str) -> _Identity:
    if compound_provider is None:
        return _Identity(None, (), {}, False)
    try:
        record = await compound_provider.resolve(canonical_smiles=smiles)
    except EvidenceUnavailable:
        return _Identity(None, (), {}, False)
    if not record.resolved:
        return _Identity(None, (), {}, False)
    names = tuple(n for n in (record.preferred_name, *record.synonyms) if n)
    same_connectivity = getattr(compound_provider, "same_connectivity_names", None)
    others: tuple[str, ...] = ()
    if same_connectivity is not None:
        others = tuple(await same_connectivity(canonical_smiles=smiles))
    props = {p.name: p.value for p in record.properties
             if p.name in ("molecular_weight", "xlogp", "topological_polar_surface_area",
                           "hydrogen_bond_donors", "hydrogen_bond_acceptors")}
    return _Identity(record.identifiers.get("inchikey"), names, props, True, others)


def _relevance(hit: SearchHit) -> dict[str, Any]:
    facts = hit.normalized_facts
    same = facts.get("molecule_match") == "same"
    kind = facts.get("record_kind")
    if kind in ("label_passage", "response_letter_passage"):
        # About this compound; a different endpoint (a clinical statement, a
        # regulator's remark) -- so contextual, never direct.
        level, reasons = "contextual", ["compound_matched_by_name", "different_endpoint"]
    elif same:
        level, reasons = "direct", ["structure_identity_by_inchikey", "target_match"]
    else:
        level, reasons = "contextual", ["close_analogue", "target_match"]
    return {"relevance": level, "reason_codes": reasons, "policy_version": RELEVANCE_POLICY_VERSION}


#: ``evidence_full_texts.full_text_id`` is VARCHAR(64) (persistence/schema.py). A label
#: passage's own id is ``fda-label-<uuid>-<section>-<n>``, which is longer for a long section
#: name: live on Postgres (2026-12-28, sotalol's boxed warning) it failed the insert with
#: "value too long" and took the whole tool call with it. SQLite does not enforce a length, so
#: no test saw it.
PASSAGE_TEXT_ID_LIMIT = 64


def _passage_text_id(provider_record_id: str) -> str:
    """The text's id: the provider's own, or a stable digest of it when that would not fit."""
    plain = f"openfda:{provider_record_id}"
    if len(plain) <= PASSAGE_TEXT_ID_LIMIT:
        return plain
    return "openfda:" + hashlib.sha256(provider_record_id.encode("utf-8")).hexdigest()[:40]


async def _store_passage(uow, context: ToolContext, record: EvidenceRecord, hit: SearchHit) -> None:
    """A regulator's passage is the whole of what the record holds, so it is stored as
    a text that has been retrieved: ``read_evidence_text`` returns it, a claim can quote
    it by locator, and the validator checks the quote is verbatim. Without this a claim
    quoting it fails ``evidence_span_not_read`` for ever, because the research provider
    cannot fetch an openFDA text (live 2026-12-24, tirabrutinib)."""
    facts = hit.normalized_facts
    if facts.get("record_kind") not in ("label_passage", "response_letter_passage"):
        return
    section = str(facts.get("label_section") or "complete response letter")
    await uow.evidence_text.add_if_absent(EvidenceFullText.retrieved(
        evidence_id=record.id, session_id=context.session_id, run_id=context.run_id,
        passages=(EvidencePassage(locator="sec:1/p:1", section=section, kind="paragraph",
                                  text=hit.abstract_or_excerpt or ""),),
        section_titles=(section,), omitted={}, truncated=False,
        full_text_id=_passage_text_id(hit.provider_record_id), now=_now(),
        provenance={"served_by": "openfda", "captured_from": hit.canonical_url,
                    "parser_version": "openfda-passages-v1"}))


async def _store(database, context: ToolContext, provider_name: str, allowed_hosts,
                 hits: list[SearchHit]) -> list[EvidenceRecord]:
    stored: list[EvidenceRecord] = []
    async with database.unit_of_work() as uow:
        for hit in hits:
            candidate = hit_to_evidence(hit, provider=provider_name, session_id=context.session_id,
                                        retrieved_at=_now())
            final = await uow.evidence.find_by_dedupe_key(context.session_id, candidate.dedupe_key)
            if final is None:
                final = decide_acceptance(candidate, allowed_hosts=allowed_hosts)
                final = replace(final, relevance_assessment=_relevance(hit))
                kept = await uow.evidence.add_if_absent(final)
                if kept is final and final.status is EvidenceStatus.ACCEPTED:
                    await _store_passage(uow, context, final, hit)
                if kept is final:
                    uow.emit(session_id=context.session_id, type=EventType.EVIDENCE_CREATED,
                             entity_type="evidence", entity_id=final.id, run_id=context.run_id,
                             payload={"provider": provider_name, "status": final.status.value})
                final = kept
            if final.status is EvidenceStatus.ACCEPTED:
                stored.append(final)
        await uow.commit()
    return stored


@dataclass
class _Lookup:
    state: st.SearchState
    detail: str = ""
    records: list[EvidenceRecord] | None = None
    excluded: list[dict[str, str]] | None = None


async def _chembl(database, context, chembl, identity: _Identity, smiles: str,
                  settings: IndependentEvidenceSettings) -> tuple[_Lookup, _Lookup]:
    """Rungs one and three. Returns (this molecule, neighbours).

    The two are asked independently: a similarity search that fails does not say the exact
    molecule is unknown, and a structure PubChem could not name (so there is no InChIKey)
    can still have neighbours. Study 1 (2026-12-24) lost 12 of 120 molecules to the first
    shape of this function, which treated any failure as both rungs unavailable."""
    mine = _Lookup(st.SearchState.EMPTY, "", [], [])
    near = _Lookup(st.SearchState.EMPTY, "", [], [])
    molecule = None
    if not identity.inchikey:
        mine = _Lookup(st.SearchState.UNAVAILABLE,
                       "the molecule's InChIKey could not be established (the compound database has "
                       "no record of this structure), so ChEMBL was not asked whether it holds this "
                       "exact molecule")
    else:
        try:
            molecule = await chembl.molecule_by_inchikey(identity.inchikey)
            if molecule is None:
                mine.detail = "ChEMBL has no molecule with this InChIKey"
        except (EvidenceUnavailable, asyncio.TimeoutError) as exc:
            mine = _Lookup(st.SearchState.UNAVAILABLE, f"ChEMBL could not be asked: {exc}")
    parent = molecule.parent_id if molecule else None
    neighbours = None
    try:
        neighbours = await chembl.neighbours(
            smiles=smiles, cutoff_percent=settings.similarity_floor_percent)
    except (EvidenceUnavailable, asyncio.TimeoutError) as exc:
        near = _Lookup(st.SearchState.UNAVAILABLE, f"ChEMBL could not be asked: {exc}")
    if parent and mine.state is not st.SearchState.UNAVAILABLE:
        try:
            found = await chembl.herg_activities(parent_ids=[parent], same_parent=parent,
                                                 names={parent: molecule.pref_name})
            mine.records = await _store(database, context, "chembl", chembl.allowed_hosts,
                                        list(found.hits))
            mine.excluded = [{"activity": e.activity_id, "reason": e.reason} for e in found.excluded]
            mine.detail = found.note
        except (EvidenceUnavailable, asyncio.TimeoutError) as exc:
            mine = _Lookup(st.SearchState.UNAVAILABLE, f"ChEMBL could not be asked: {exc}")
    others = [n for n in (neighbours or ()) if n.molecule.parent_id != parent][:40]
    if others:
        similarity = {n.molecule.parent_id: n.similarity for n in others}
        names = {n.molecule.parent_id: n.molecule.pref_name for n in others}
        try:
            found = await chembl.herg_activities(
                parent_ids=[n.molecule.parent_id for n in others], same_parent=parent,
                similarity=similarity, names=names)
            hits = [h for h in found.hits if is_measured_value(h.normalized_facts)]
            # The structure ChEMBL sent for each neighbour, kept on its records so a
            # figure can draw it; it takes no part in any rule.
            structures = {n.molecule.parent_id: n.molecule.smiles for n in others
                          if n.molecule.smiles}
            for hit in hits:
                parent_id = hit.normalized_facts.get("parent_molecule_chembl_id")
                if parent_id in structures and hit.normalized_facts.get("molecule_match") != "same":
                    hit.normalized_facts["neighbour_smiles"] = structures[parent_id]
            # Closest first, one neighbour at a time, until the cap: a neighbour
            # is a molecule, not a row.
            order = {pid: i for i, pid in enumerate(similarity)}
            hits.sort(key=lambda h: order.get(h.normalized_facts.get("parent_molecule_chembl_id"), 999))
            keep, molecules = [], []
            for hit in hits:
                pid = hit.normalized_facts.get("parent_molecule_chembl_id")
                if pid not in molecules:
                    if len(molecules) >= settings.max_neighbours:
                        continue
                    molecules.append(pid)
                keep.append(hit)
            near.records = await _store(database, context, "chembl", chembl.allowed_hosts, keep)
            near.excluded = [{"activity": e.activity_id, "reason": e.reason} for e in found.excluded]
        except (EvidenceUnavailable, asyncio.TimeoutError) as exc:
            near = _Lookup(st.SearchState.UNAVAILABLE, f"ChEMBL could not be asked: {exc}")
    if near.state is st.SearchState.EMPTY and not identity.inchikey and neighbours:
        # Without an InChIKey the submitted molecule cannot be told from a neighbour at 1.0; it is
        # never counted as this molecule, and the reader is told why a 1.0 may be it.
        near.detail = ("the structure's InChIKey is not known, so a neighbour at similarity 1.0 may be "
                       "this molecule itself; it is not counted as this molecule")
    for lookup in (mine, near):
        if lookup.state is st.SearchState.EMPTY and lookup.records:
            lookup.state = st.SearchState.FOUND
    return mine, near


async def _openfda(database, context, fda, identity: _Identity,
                   known_names: list[str]) -> _Lookup:
    from ...research.providers.openfda import product_names

    names = product_names([*known_names, *identity.names, *identity.same_connectivity_names])
    if not names:
        return _Lookup(st.SearchState.UNAVAILABLE,
                       "no product name could be established for this structure (a label is found "
                       "by the name of its product, not by structure), so openFDA was not asked")
    try:
        labels = await fda.labels(names=names)
        letters = await fda.response_letters(names=names)
    except (EvidenceUnavailable, asyncio.TimeoutError) as exc:
        return _Lookup(st.SearchState.UNAVAILABLE, f"openFDA could not be asked: {exc}")
    records = await _store(database, context, "openfda", fda.allowed_hosts, [*labels, *letters])
    return _Lookup(st.SearchState.FOUND if records else st.SearchState.EMPTY,
                   f"searched by name: {', '.join(names)}", records, [])


_READOUT = {"IC50": re.compile(r"\bIC[ _-]?50\b", re.IGNORECASE),
            "Ki": re.compile(r"\bK[ _]?i\b")}
#: How far from the number the readout's name may sit. A record states "IC50 = 0.2 uM"
#: or a table row; a name elsewhere in the abstract does not label this number.
_READOUT_WINDOW = 160


def _verified(evidence: EvidenceRecord, text: str, item: TranscribedReading) -> str | None:
    try:
        number = float(item.value.replace(",", "."))
    except ValueError:
        return f"{item.value!r} is not a number"
    if not em.transcription_check(number, text) and item.value not in text:
        return (f"{item.value} is not written in {evidence.id}. Give the number exactly as the "
                "record states it; a value from memory is not accepted")
    pattern = _READOUT.get(item.readout)
    if pattern is not None:
        # The readout decides whether the number sets against the label, so it is
        # checked like the number: written beside it, not declared by the model. Live
        # 2026-12-24 (sotalol): a qHTS "Potency" of 4.47 uM was declared an IC50 and
        # turned a non-blocker prediction into "defer".
        at = [m.start() for m in re.finditer(re.escape(item.value), text)] or [0]
        named = [m.start() for m in pattern.finditer(text)]
        if not any(abs(a - b) <= _READOUT_WINDOW for a in at for b in named):
            return (f"{item.value} is not written as an {item.readout} in {evidence.id}: the "
                    f"record does not name {item.readout} beside that number. Declare the readout "
                    "the record states (or 'other'); only an IC50 sets against the label")
    return None


async def _transcribed(database, context, items: Sequence[TranscribedReading]) -> tuple[
        list[st.Record], list[dict[str, str]]]:
    records: list[st.Record] = []
    refused: list[dict[str, str]] = []
    async with database.unit_of_work() as uow:
        for item in items:
            evidence = await uow.evidence.get(item.evidence_id, session_id=context.session_id)
            if evidence is None or evidence.status is not EvidenceStatus.ACCEPTED:
                refused.append({"evidence_id": item.evidence_id,
                                "reason": "not an accepted record of this session"})
                continue
            if evidence.provider in ("chembl", "openfda"):
                refused.append({"evidence_id": item.evidence_id, "reason": (
                    f"this record came from {evidence.provider}, which the tool has already read "
                    "into the ladder; transcribe only values you read in other records, such as "
                    "literature, or the same value would count twice")})
                continue
            full = await uow.evidence_text.get(item.evidence_id, session_id=context.session_id)
            passages = " ".join(" ".join((p.text, *p.cells))
                                for p in (full.passages if full is not None else ()))
            text = " ".join((evidence.title, evidence.abstract_or_excerpt or "",
                             json.dumps(evidence.normalized_facts, ensure_ascii=False, default=str),
                             passages))
            problem = _verified(evidence, text, item)
            if problem is None and item.subject == "this_molecule":
                relevance = (evidence.relevance_assessment or {}).get("relevance")
                if relevance != "direct":
                    problem = (f"{item.evidence_id} was assessed as {relevance or 'not assessed'}, "
                               "not as about this compound and this endpoint, so a value read from "
                               "it cannot be this molecule's; declare other_molecule or search with "
                               "this compound's names")
            if problem is not None:
                refused.append({"evidence_id": item.evidence_id, "reason": problem})
                continue
            facts = {"standard_value": item.value.replace(",", "."), "standard_units": item.unit,
                     "standard_relation": item.relation, "standard_type": item.readout,
                     "target_chembl_id": "CHEMBL240", "species": "Homo sapiens"}
            comparability = HERG_SCOPE.compare(_scope_without_ligand(facts), measurement=True).state
            records.append(st.Record(
                ref=item.evidence_id, same_molecule=item.subject == "this_molecule",
                comparability=comparability, constraint=measurement_constraint(facts),
                origin=item.evidence_id, molecule=item.molecule_name or None,
                similarity=None))
    return records, refused


def _predicted(observations, analysis_id: str) -> tuple[st.Predicted, str | None, float | None]:
    for observation in observations:
        if observation.kind is not ObservationKind.PREDICTION:
            continue
        section = (observation.canonical_payload.get("predictions") or {}).get("herg")
        if section:
            label = section.get("label")
            return (st.Predicted(endpoint="herg", active=label == "blocker",
                                 active_below=HERG_ACTIVE_BELOW[0], unit=HERG_ACTIVE_BELOW[1]),
                    section.get("model_id"), section.get("probability_blocker"))
    raise InvalidRequest(f"analysis {analysis_id} has no hERG prediction to check")


def _statement_detail(result: st.Standing,
                      evidence: dict[str, EvidenceRecord]) -> list[dict[str, Any]]:
    """What each ``recorded_here`` ref is, so a reader can tell a regulator's
    sentence from a ChEMBL row about the same molecule in another readout."""
    detail = []
    for ref in result.rung(st.Rung.RECORDED_HERE).statements:
        record = evidence.get(ref)
        facts = (record.normalized_facts or {}) if record else {}
        kind = facts.get("record_kind") or f"chembl_{(facts.get('standard_type') or 'row').lower()}"
        entry = {"ref": ref, "source": "openfda" if facts.get("record_kind") else "chembl",
                 "kind": kind}
        for key in ("label_section", "application_number", "standard_type", "standard_value",
                    "standard_units", "standard_relation", "approval_status"):
            if facts.get(key) not in (None, ""):
                entry[key] = facts[key]
        detail.append(entry)
    # Regulators' words first: they are the reason this rung is read.
    detail.sort(key=lambda d: (d["source"] != "openfda", d["ref"]))
    return detail


def _receipt_view(name: str, lookup: _Lookup) -> dict[str, Any]:
    view: dict[str, Any] = {"source": name, "state": lookup.state.value}
    if lookup.detail:
        view["detail"] = lookup.detail
    if lookup.records is not None:
        view["records"] = len(lookup.records)
    if lookup.excluded:
        view["excluded"] = lookup.excluded[:5]
    return view


def _searched_names(known_names: list[str], identity: _Identity) -> list[str]:
    from ...research.providers.openfda import product_names

    return product_names([*known_names, *identity.names, *identity.same_connectivity_names])


def _held_names(observations) -> list[str]:
    names: list[str] = []
    for observation in observations:
        payload = observation.canonical_payload
        if observation.schema_version == "activity-summary-1":
            found = [payload.get("molecule_name")]
        elif observation.schema_version == "compound-record-v1" and payload.get("resolved"):
            found = [payload.get("preferred_name"), *(payload.get("synonyms") or ())[:5]]
        else:
            continue
        names.extend(n.strip() for n in found if isinstance(n, str) and n.strip())
    return list(dict.fromkeys(names))


async def _theory(database, context, ids: list[str], refused: list[dict[str, str]]) -> list[str]:
    kept: list[str] = []
    async with database.unit_of_work() as uow:
        for evidence_id in dict.fromkeys(ids):
            record = await uow.evidence.get(evidence_id, session_id=context.session_id)
            if record is None or record.status is not EvidenceStatus.ACCEPTED:
                refused.append({"evidence_id": evidence_id,
                                "reason": "not an accepted record of this session"})
            else:
                kept.append(evidence_id)
    return kept


async def _reuse(database, context, analysis_id: str) -> dict[str, _Lookup] | None:
    """This run's earlier lookups for this analysis, so a second call that only
    adds a transcribed value does not ask a slow service again. A source that
    was unavailable is asked again; one that answered is not."""
    async with database.unit_of_work() as uow:
        earlier = [o for o in await uow.observations.list_for_run(context.run_id)
                   if o.schema_version == RECEIPT_SCHEMA
                   and o.canonical_payload.get("analysis_id") == analysis_id]
        if not earlier:
            return None
        receipt = earlier[-1].canonical_payload
        lookups: dict[str, _Lookup] = {}
        for source in (SOURCE_HERE, SOURCE_FDA, SOURCE_NEAR):
            view = (receipt.get("lookups") or {}).get(source) or {}
            state = st.SearchState(view.get("state", "not_run"))
            if state in (st.SearchState.UNAVAILABLE, st.SearchState.NOT_RUN):
                return None
            records = []
            for evidence_id in (receipt.get("evidence_ids") or {}).get(source, ()):
                found = await uow.evidence.get(evidence_id, session_id=context.session_id)
                if found is not None:
                    records.append(found)
            lookups[source] = _Lookup(state, view.get("detail", ""), records,
                                    view.get("excluded") or [])
        return lookups


def claim_recipes(observation_id: str, canonical: dict[str, Any]) -> dict[str, Any]:
    """Claim skeletons whose kind, observation and field path are already right.

    Nine live runs (2026-12-24) lost 26 first and second drafts to the answer
    contract, mostly to a claim with no basis or a number written into prose without a
    claim. A model that copies a recipe cannot pick the wrong kind for a field, and
    the numbers it may state are exactly the ones listed, so the prose cannot carry
    one that is not a claim. Only fields that exist in this result are listed."""
    claims: list[dict[str, str]] = []

    def add(ref: str, kind: str, path: str) -> None:
        claims.append({"local_ref": ref, "kind": kind, "field_path": path})

    add("verdict", "classification", "verdict")
    add("mode", "classification", "mode")
    if canonical.get("why_undetermined"):
        add("why_undetermined", "classification", "why_undetermined")
    for rung, body in canonical["rungs"].items():
        add(f"{rung}_state", "classification", f"rungs.{rung}.state")
        summary = body.get("summary")
        if summary:
            add(f"{rung}_count", "numeric", f"rungs.{rung}.summary.count")
            for key in ("min_nM", "max_nM"):
                if key in summary:
                    add(f"{rung}_{key.lower()}", "numeric", f"rungs.{rung}.summary.{key}")
    for source in canonical["lookups"]:
        add(f"{source}_state", "classification", f"lookups.{source}.state")
    add("cutoff_um", "numeric", "prediction.active_below_uM")
    add("verdict_means", "scientific", "readings.verdict")
    add("mode_means", "scientific", "readings.mode")
    for state in canonical["readings"]["states"]:
        add(f"state_{state}_means", "scientific", f"readings.states.{state}")
    add("explainer", "classification", "explainer_standing.faithfulness_vs_random_control")
    return {"observation_id": observation_id, "claims": claims}


class AssessStanding:
    """One call of the ladder: resolve the subject, look it up (or reuse), assess, record."""

    def __init__(self, database, chembl, openfda, compound_provider,
                 settings: IndependentEvidenceSettings, *,
                 project: Callable[[dict[str, Any], dict[str, EvidenceRecord]], dict[str, Any]]) -> None:
        self._db = database
        self._chembl_client = chembl
        self._openfda_client = openfda
        self._compound_provider = compound_provider
        self._settings = settings
        self._project = project

    async def execute(self, context: ToolContext, request: StandingRequest) -> StandingOutcome:
        database, settings = self._db, self._settings
        binding = binding_of(context)
        analysis_id, _ = await assay_subject(database, context, request, binding)
        async with database.unit_of_work() as uow:
            snapshot = await uow.analyses.get(analysis_id, session_id=context.session_id)
            refusal = await scientific_case_service.external_search_refusal(
                uow, session_id=context.session_id,
                analysis_id=binding.analysis_id if binding is not None else analysis_id,
                binding=binding)
            observations = await uow.observations.list_for_analysis(analysis_id) if snapshot else []
        if snapshot is None:
            raise AnalysisNotFound("no such analysis in this session", analysis_id=analysis_id)
        if refusal is not None:
            raise ToolDenied(
                "the researcher's data scope does not allow external lookups; neither ChEMBL nor "
                "openFDA was asked. Answer from the predictor and say the evidence was not looked for.",
                reason="case_data_scope")
        predicted, model_id, probability = _predicted(observations, analysis_id)
        smiles = snapshot.canonical_smiles
        identity = await _identity(self._compound_provider, smiles)
        known_names = _held_names(observations)

        reused = None if request.refresh else await _reuse(database, context, analysis_id)
        if reused is None:
            fda_task = _openfda(database, context, self._openfda_client, identity, known_names)
            chembl_task = _chembl(database, context, self._chembl_client, identity, smiles, settings)
            budget = settings.hard_timeout_s * 3
            (mine, near), fda = await asyncio.gather(
                asyncio.wait_for(chembl_task, budget), asyncio.wait_for(fda_task, budget))
            lookups = {SOURCE_HERE: mine, SOURCE_NEAR: near, SOURCE_FDA: fda}
        else:
            lookups = reused

        records: list[st.Record] = []
        evidence_by_ref: dict[str, EvidenceRecord] = {}
        for lookup in lookups.values():
            for evidence in lookup.records or ():
                evidence_by_ref[evidence.id] = evidence
                converted = _record(evidence)
                if converted is not None:
                    records.append(converted)
        said, refused = await _transcribed(database, context, request.transcribed)
        records.extend(said)
        theory = await _theory(database, context, list(request.theory_evidence_ids), refused)

        searched = {RUNG_OF_SOURCE[source]: lookup.state for source, lookup in lookups.items()}
        if theory:
            searched[st.Rung.MECHANISM] = st.SearchState.FOUND
        result = st.assess(predicted, records, searched=searched, theory_refs=theory,
                           similarity_floor=settings.similarity_floor_percent / 100)

        explainer = explainer_validation.model_view(model_id, "herg", None,
                                                    explainer_validation.SERVED_METHOD)
        canonical = {
            **result.to_dict(context.language),
            "analysis_id": analysis_id,
            "identity": {"resolved": identity.resolved, "inchikey": identity.inchikey,
                         "names_searched": _searched_names(known_names, identity),
                         "properties": identity.properties},
            "lookups": {source: _receipt_view(source, lookup)
                        for source, lookup in lookups.items()},
            "recorded_here_detail": _statement_detail(result, evidence_by_ref),
            "policy": {"label_definition": f"hERG blocker if IC50 < {HERG_ACTIVE_BELOW[0]} "
                                           f"{HERG_ACTIVE_BELOW[1]} (the project's declared rule)",
                       "similarity_floor_percent": settings.similarity_floor_percent,
                       "max_neighbours": settings.max_neighbours,
                       "comparable_readout": "IC50", "species": "Homo sapiens"},
            "predictor": {"label": "blocker" if predicted.active else "non_blocker",
                          "probability_blocker": probability, "model_id": model_id},
            "explainer_standing": explainer,
            "refused_transcriptions": refused,
            "evidence_ids": sorted(evidence_by_ref),
        }
        observation = Observation.create(
            session_id=context.session_id, run_id=context.run_id, producer=Producer.POLICY,
            kind=ObservationKind.CALCULATION, schema_version=st.SCHEMA_VERSION,
            canonical_payload=canonical,
            model_projection=self._project(canonical, evidence_by_ref),
            provenance={"analysis_id": analysis_id, "schema_version": st.SCHEMA_VERSION,
                        "sources": ["chembl", "openfda"]},
            now=_now(), required_limitations=("evidence_scope_limited",))
        observation = replace(observation, model_projection={
            **observation.model_projection,
            "claim_recipes": claim_recipes(observation.id, canonical)})
        receipt = Observation.create(
            session_id=context.session_id, run_id=context.run_id, producer=Producer.RESEARCH,
            kind=ObservationKind.EVIDENCE_SEARCH, schema_version=RECEIPT_SCHEMA,
            canonical_payload={"analysis_id": analysis_id,
                               "lookups": {src: _receipt_view(src, lk)
                                           for src, lk in lookups.items()},
                               "evidence_ids": {src: [e.id for e in (lk.records or ())]
                                                for src, lk in lookups.items()}},
            model_projection={"lookups": {src: lk.state.value for src, lk in lookups.items()}},
            provenance={"analysis_id": analysis_id}, now=_now())
        async with database.unit_of_work() as uow:
            await uow.observations.add(observation, analysis_id=analysis_id)
            await uow.observations.add(receipt, analysis_id=analysis_id)
            await uow.commit()
        view = observation.model_projection
        # What the model was shown the content of counts as read, like the
        # PubChem tool's records: the records whose value is in a finding and the
        # passages quoted in the excerpts. The rest it can open with
        # get_evidence_record.
        shown = [f["ref"] for rung in view["rungs"].values() for f in rung.get("findings", ())]
        shown += [e["evidence_id"] for e in view["regulator_excerpts"]]
        return StandingOutcome(
            observation=observation, canonical=canonical,
            observation_ids=(observation.id, *dict.fromkeys(shown)),
        )
