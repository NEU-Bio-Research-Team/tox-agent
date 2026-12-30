"""Candidate structures for a substance name."""
from __future__ import annotations

from typing import Literal

from .common import _Response

CautionCode = Literal["charged", "multi_component", "very_small"]


class CompoundCandidateView(_Response):
    """One record a name may mean. A suggestion: nothing is analysed until a person has
    read it and chosen it. ``name`` is the provider's own title, ``None`` when it has none."""

    cid: int
    name: str | None
    matched_term: str
    smiles: str
    formula: str | None
    molecular_weight: float | None
    inchikey: str | None
    charge: int | None
    heavy_atoms: int | None
    caution_codes: list[CautionCode]
    canonical_url: str


class CompoundNameSource(_Response):
    provider: str
    retrieved_at: str


class CompoundNameResult(_Response):
    """What a name led to. ``unavailable`` is "could not ask", never "no such substance"."""

    query: str
    terms: list[str]
    status: Literal["found", "not_found", "unavailable"]
    candidates: list[CompoundCandidateView]
    not_found: list[str]
    truncated: bool
    source: CompoundNameSource | None
