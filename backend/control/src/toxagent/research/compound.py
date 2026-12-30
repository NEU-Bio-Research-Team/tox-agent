"""The compound-information contract (spec sections 5.4, 9).

Names, synonyms, registry identifiers and bulk physicochemical properties are
*external facts*. They are not predictor output and they are not agent
knowledge, so they enter the same way literature does: through a named
provider, with a retrieval timestamp, a canonical URL and a content hash, and
they carry a field-level source reference into the report.

What this contract deliberately does not do is guess. A compound the provider
cannot resolve comes back as ``CompoundRecord.unresolved(...)`` — every
identity field ``None`` — because the failure mode that matters here is a
report confidently naming a *similar* molecule (spec section 5.4: "the agent
must not infer them from a similar compound").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, Sequence, runtime_checkable

from ..domain.provenance import content_sha256


@dataclass(frozen=True, slots=True)
class CompoundProperty:
    """One external property, with the field name a report can cite."""

    name: str
    value: Any
    unit: str | None = None
    source_field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "source_field": self.source_field,
        }


@dataclass(frozen=True, slots=True)
class CompoundRecord:
    """A normalized compound-information record.

    ``resolved`` is explicit rather than inferred from empty fields: "the
    provider answered and knows nothing about this structure" and "the provider
    could not be reached" are different report gaps
    (``compound_identity_unresolved`` versus ``provider_unavailable``).
    """

    provider: str
    query_smiles: str
    resolved: bool
    retrieved_at: datetime
    preferred_name: str | None = None
    synonyms: tuple[str, ...] = ()
    identifiers: dict[str, Any] = field(default_factory=dict)
    properties: tuple[CompoundProperty, ...] = ()
    canonical_url: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    unresolved_reason: str | None = None

    @classmethod
    def unresolved(
        cls, *, provider: str, query_smiles: str, retrieved_at: datetime, reason: str
    ) -> "CompoundRecord":
        return cls(
            provider=provider,
            query_smiles=query_smiles,
            resolved=False,
            retrieved_at=retrieved_at,
            unresolved_reason=reason,
        )

    @property
    def content_sha256(self) -> str:
        return content_sha256(self.raw or self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "query_smiles": self.query_smiles,
            "resolved": self.resolved,
            "retrieved_at": self.retrieved_at.isoformat(),
            "preferred_name": self.preferred_name,
            "synonyms": list(self.synonyms),
            "identifiers": dict(self.identifiers),
            "properties": [p.to_dict() for p in self.properties],
            "canonical_url": self.canonical_url,
            "unresolved_reason": self.unresolved_reason,
        }

    def model_view(self) -> dict[str, Any]:
        """What a model is shown. No raw payload: the provider's own schema is
        for the audit trail, not for a prompt (same rule as ``SearchHit.raw``)."""
        view = self.to_dict()
        view["source_ref"] = f"{self.provider}:{self.identifiers.get('pubchem_cid') or 'unresolved'}"
        return view


@runtime_checkable
class CompoundProvider(Protocol):
    """Resolves a canonical SMILES to identity and selected properties.

    One method, by structure only. It deliberately takes no free-text name: a
    name lookup would let a model steer identity resolution towards the
    compound it expected rather than the one that was analysed. Looking a name
    up for a *person*, who then reads the structure and chooses, is a different
    contract, ``CompoundNameResolver`` below, and it is never a model tool.
    """

    name: str

    async def resolve(self, *, canonical_smiles: str) -> CompoundRecord: ...


#: A name PubChem files under many records is cut to this many candidates.
MAX_NAME_CANDIDATES = 6
#: Atoms heavier than hydrogen at or below which a structure is "very small".
VERY_SMALL_HEAVY_ATOMS = 3


@dataclass(frozen=True, slots=True)
class CompoundCandidate:
    """One structure a name might mean.

    A *suggestion*, not an identification: nothing is analysed on it until a
    person has read the name, formula and structure and chosen it. ``name`` is
    the provider's own title and is ``None`` when it has none; it is never
    filled in from the search term, which says what was asked, not what was found.
    """

    cid: int
    name: str | None
    matched_term: str
    smiles: str
    canonical_url: str
    formula: str | None = None
    molecular_weight: float | None = None
    inchikey: str | None = None
    charge: int | None = None
    heavy_atoms: int | None = None

    @property
    def caution_codes(self) -> tuple[str, ...]:
        """Why a prediction on this structure may not mean much, as codes a
        client words in its own language. Never a verdict: the models decide
        what they can say about a structure, this only says what it looks like."""
        codes: list[str] = []
        if self.charge:
            codes.append("charged")
        if "." in self.smiles:
            codes.append("multi_component")
        if self.heavy_atoms is not None and self.heavy_atoms <= VERY_SMALL_HEAVY_ATOMS:
            codes.append("very_small")
        return tuple(codes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cid": self.cid,
            "name": self.name,
            "matched_term": self.matched_term,
            "smiles": self.smiles,
            "formula": self.formula,
            "molecular_weight": self.molecular_weight,
            "inchikey": self.inchikey,
            "charge": self.charge,
            "heavy_atoms": self.heavy_atoms,
            "caution_codes": list(self.caution_codes),
            "canonical_url": self.canonical_url,
        }


@dataclass(frozen=True, slots=True)
class NameLookup:
    """What a provider holds under a set of names.

    ``not_found`` lists the terms it had no record for, so "no candidates" and
    "some of the names matched" are told apart; ``truncated`` says candidates
    were cut at the limit.
    """

    provider: str
    terms: tuple[str, ...]
    candidates: tuple[CompoundCandidate, ...]
    not_found: tuple[str, ...]
    retrieved_at: datetime
    truncated: bool = False


@runtime_checkable
class CompoundNameResolver(Protocol):
    """Finds the records a provider holds under some names.

    Called for a person who is looking for their compound, never for a model:
    the product's rule is that a model does not choose which structure a name
    means (see ``CompoundProvider``). A test keeps this module out of ``tools``.
    """

    name: str

    async def find_by_name(
        self, terms: Sequence[str], *, limit: int = MAX_NAME_CANDIDATES
    ) -> NameLookup: ...
