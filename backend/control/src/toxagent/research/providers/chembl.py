"""ChEMBL as the source of measured hERG values, for this molecule and its neighbours.

Rungs one and three of the evidence ladder (``domain/standing.py``). The records
carry ChEMBL's own field names (``standard_value``, ``standard_units``,
``standard_relation``, ``standard_type``, ``molecule_chembl_id``...) because
``research/measurement.py`` was written to read exactly those.

Three things this module will not do, each a way a database lookup misleads:

* **It does not decide that two molecules are the same.** Identity is by the
  standard InChIKey of the *structure the run analysed* (given by the caller,
  from the compound resolver), matched to ChEMBL's ``parent`` molecule. A salt
  of the parent is the same molecule; an enantiomer is not -- ChEMBL's own
  similarity search scores a stereoisomer at 100 because the fingerprint ignores
  stereo, and a lookup that took 100 for "same" would read d-sotalol's data as
  sotalol's.
* **It does not keep a number the database itself distrusts.** A row flagged
  ``potential_duplicate`` or carrying a ``data_validity_comment`` is returned as
  an exclusion with the reason, never as a value.
* **It does not turn an empty answer into a failure, or the reverse.** ChEMBL's
  web service is slow and sometimes answers 500; that raises
  ``EvidenceUnavailable``, which the caller records as ``unavailable``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence
from urllib.parse import quote

from ...domain.errors import EvidenceUnavailable
from ...domain.evidence import SourceIdentifier, SourceType
from ...platform.config import CompoundSettings, IndependentEvidenceSettings
from ..interfaces import SearchHit
from .pubchem import PubChemCompoundProvider

HERG_TARGET_CHEMBL_ID = "CHEMBL240"
#: The readout the predictor's label is defined on. A Ki, an AC50 or a
#: percent-inhibition row about the same molecule is a different measurement and
#: stays on the ``recorded_here`` rung.
LABEL_READOUT = "IC50"
MAX_ACTIVITIES = 200


@dataclass(frozen=True, slots=True)
class ChemblMolecule:
    chembl_id: str
    parent_id: str
    pref_name: str | None
    inchikey: str | None
    #: ChEMBL's canonical SMILES, when the response carried one. Used only to draw a
    #: neighbour beside the molecule; never to decide anything about it.
    smiles: str | None = None


@dataclass(frozen=True, slots=True)
class Neighbour:
    molecule: ChemblMolecule
    #: 0..1
    similarity: float


@dataclass(frozen=True, slots=True)
class Excluded:
    activity_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ActivityLookup:
    hits: tuple[SearchHit, ...] = ()
    excluded: tuple[Excluded, ...] = ()
    total: int = 0
    note: str = ""


def _as_settings(settings: IndependentEvidenceSettings) -> CompoundSettings:
    return CompoundSettings(
        provider="chembl", base_url=settings.chembl_url, allowed_hosts=settings.allowed_hosts,
        timeout_s=settings.timeout_s, hard_timeout_s=settings.hard_timeout_s,
        circuit_failure_threshold=settings.circuit_failure_threshold,
        circuit_reset_after_s=settings.circuit_reset_after_s,
        max_response_bytes=settings.max_response_bytes,
        allowed_content_types=settings.allowed_content_types,
        retry_attempts=settings.retry_attempts, retry_backoff_s=settings.retry_backoff_s,
    )


def _year(row: dict[str, Any]) -> date | None:
    year = row.get("document_year")
    return date(int(year), 1, 1) if isinstance(year, int) and 1900 < year < 2200 else None


class ChemblProvider(PubChemCompoundProvider):
    """Transport discipline inherited from the PubChem provider (host allowlist,
    no redirects, bounded body, content-type check, circuit breaker)."""

    name = "chembl"

    def __init__(self, settings: IndependentEvidenceSettings, *, transport=None) -> None:
        super().__init__(_as_settings(settings), transport=transport)
        self.allowed_hosts = tuple(settings.allowed_hosts)

    async def _json(self, path: str, **kwargs: Any) -> dict[str, Any] | None:
        response = await self._request("GET", path, **kwargs)
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise EvidenceUnavailable(f"ChEMBL answered {response.status_code}")
        return self._parse_json(response)

    # ── identity ──────────────────────────────────────────────────────────

    async def molecule_by_inchikey(self, inchikey: str) -> ChemblMolecule | None:
        """The ChEMBL molecule with exactly this standard InChIKey, or ``None``.

        Exact: the first block alone (connectivity) would also match every
        stereoisomer and the second block (stereo) would not match the
        racemate, so the whole key is the identity."""
        body = await self._json(f"/molecule/{quote(inchikey.strip(), safe='')}.json")
        if body is None:
            return None
        return self._molecule(body)

    @staticmethod
    def _molecule(row: dict[str, Any]) -> ChemblMolecule | None:
        chembl_id = row.get("molecule_chembl_id")
        if not isinstance(chembl_id, str):
            return None
        hierarchy = row.get("molecule_hierarchy") or {}
        structures = row.get("molecule_structures") or {}
        return ChemblMolecule(
            chembl_id=chembl_id,
            parent_id=str(hierarchy.get("parent_chembl_id") or chembl_id),
            pref_name=row.get("pref_name"),
            inchikey=structures.get("standard_inchi_key"),
            smiles=structures.get("canonical_smiles"),
        )

    # ── rung three: neighbours ────────────────────────────────────────────

    async def neighbours(
        self, *, smiles: str, cutoff_percent: int, limit: int = 100,
    ) -> list[Neighbour]:
        """Molecules whose fingerprint similarity to ``smiles`` is at least the
        cut-off, one per parent, most similar first. The structure itself and
        its salts are *not* neighbours; stereoisomers are, and say so by their
        similarity of 1.0 and their own parent id."""
        path = f"/similarity/{quote(smiles, safe='')}/{int(cutoff_percent)}.json"
        body = await self._json(path, params={"limit": limit})
        if body is None:
            return []
        found: dict[str, Neighbour] = {}
        for row in body.get("molecules") or ():
            molecule = self._molecule(row)
            score = row.get("similarity")
            try:
                similarity = float(score) / 100.0
            except (TypeError, ValueError):
                continue
            if molecule is None:
                continue
            kept = found.get(molecule.parent_id)
            if kept is None or similarity > kept.similarity:
                found[molecule.parent_id] = Neighbour(molecule, similarity)
        return sorted(found.values(), key=lambda n: (-n.similarity, n.molecule.parent_id))

    # ── rungs one and three: measured values ──────────────────────────────

    async def herg_activities(
        self, *, parent_ids: Sequence[str], same_parent: str | None = None,
        similarity: dict[str, float] | None = None, names: dict[str, str | None] | None = None,
    ) -> ActivityLookup:
        """Activity rows on hERG for these parent molecules, as hits.

        ``same_parent`` names the parent that *is* the analysed molecule; every
        other parent is a neighbour and is stamped with its similarity."""
        if not parent_ids:
            return ActivityLookup()
        similarity = similarity or {}
        names = names or {}
        params = {
            "target_chembl_id": HERG_TARGET_CHEMBL_ID, "limit": MAX_ACTIVITIES,
            "parent_molecule_chembl_id__in": ",".join(parent_ids),
        }
        body = await self._json("/activity.json", params=params)
        if body is None:
            return ActivityLookup()
        rows = body.get("activities") or []
        total = int((body.get("page_meta") or {}).get("total_count") or len(rows))
        hits: list[SearchHit] = []
        excluded: list[Excluded] = []
        for row in rows:
            activity_id = str(row.get("activity_id") or "")
            parent = str(row.get("parent_molecule_chembl_id") or row.get("molecule_chembl_id") or "")
            if row.get("potential_duplicate") in (1, True, "1"):
                excluded.append(Excluded(activity_id, "ChEMBL flags it as a potential duplicate"))
                continue
            if row.get("data_validity_comment"):
                excluded.append(Excluded(
                    activity_id, f"ChEMBL data validity: {row['data_validity_comment']}"))
                continue
            hits.append(self._hit(
                row, same=(parent == same_parent), similarity=similarity.get(parent),
                name=names.get(parent)))
        note = ("" if total <= len(rows) else
                f"{total} rows exist; the first {len(rows)} were read")
        return ActivityLookup(tuple(hits), tuple(excluded), total, note)

    @staticmethod
    def _hit(row: dict[str, Any], *, same: bool, similarity: float | None,
             name: str | None) -> SearchHit:
        activity_id = str(row.get("activity_id"))
        readout = str(row.get("standard_type") or "")
        value, unit = row.get("standard_value"), row.get("standard_units")
        relation = row.get("standard_relation")
        molecule = str(row.get("molecule_chembl_id") or "")
        parent = str(row.get("parent_molecule_chembl_id") or molecule)
        assay = str(row.get("assay_description") or "")[:300]
        if value is not None and unit:
            stated = f"{readout} {relation or '='} {value} {unit}"
        else:
            comment = str(row.get("activity_comment") or "no value stated")
            stated = f"{readout}: {comment[:200]}"
        who = ("the analysed molecule" if same else
               f"a neighbouring molecule ({name or parent}, similarity {similarity:.2f})"
               if similarity is not None else f"another molecule ({name or parent})")
        facts: dict[str, Any] = {
            "database": "ChEMBL", "molecule_chembl_id": molecule,
            "parent_molecule_chembl_id": parent, "target_chembl_id": row.get("target_chembl_id"),
            "target_organism": row.get("target_organism"), "standard_type": readout or None,
            "standard_value": value, "standard_units": unit, "standard_relation": relation,
            "pchembl_value": row.get("pchembl_value"), "assay_type": row.get("assay_type"),
            "assay_chembl_id": row.get("assay_chembl_id"), "assay_description": assay or None,
            "document_chembl_id": row.get("document_chembl_id"),
            "activity_comment": row.get("activity_comment"),
            "molecule_match": "same" if same else "neighbour", "similarity": similarity,
        }
        return SearchHit(
            provider_record_id=f"chembl-activity-{activity_id}", source_type=SourceType.DATABASE,
            title=f"ChEMBL activity {activity_id}: hERG {readout} of {name or molecule}",
            published_at=_year(row),
            canonical_url=f"https://www.ebi.ac.uk/chembl/api/data/activity/{activity_id}.json",
            identifier=SourceIdentifier(other=f"chembl_activity:{activity_id}"),
            abstract_or_excerpt=(f"ChEMBL activity {activity_id} for {who} on human hERG "
                                 f"(CHEMBL240): {stated}. Assay: {assay or 'not described'}. "
                                 f"Document {row.get('document_chembl_id') or 'not stated'}."),
            normalized_facts={k: v for k, v in facts.items() if v is not None}, raw=row,
        )
