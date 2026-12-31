"""Finding the figure a person names (PR I of the K1-K5 plan).

"Figure 2 of PMID 26811972" is a lookup, not a similarity question: a BM25 over caption text returns
nothing for it, and "make it closer" would return the wrong figure of the wrong paper. The reference is
read out of the question -- which kind of thing, which number, which work -- and matched against the
assets' own labels inside that work. Two works that both have a Figure 2 are *ambiguous* until the
question says which; nothing is chosen by how alike two captions look.

A panel (``2b``) is only honoured when the asset records panels. A pack that holds the whole figure holds
no panel, and the lookup says so rather than pretend.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

from .glossary import fold
from .model import Asset, Pack, Source

_KIND_WORDS = {"hinh": "figure", "figure": "figure", "fig": "figure", "bang": "table",
               "table": "table", "tab": "table"}
# "mo hinh 2" is "model 2", not "figure 2": the Vietnamese word for a model contains the word for a figure.
_REFERENCE = re.compile(
    r"(?<![a-z])(?<!mo )(hinh|figure|fig|bang|table|tab)\.?\s*(?:no\.?\s*)?(\d{1,3})\s*([a-z])?(?![a-z0-9])")
_PMID = re.compile(r"(?<![a-z0-9])pmid[\s:#]*(\d{5,9})(?!\d)")
_PMCID = re.compile(r"(?<![a-z0-9])(pmc\d{5,9})(?!\d)")
_DOI = re.compile(r"(?<![a-z0-9])(10\.\d{4,9}/[^\s,;)]+)")
_LABEL = re.compile(r"^\s*(figure|fig|table)\.?\s*(\d{1,3})\s*([a-z])?\s*$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class FigureRef:
    kind: Literal["figure", "table"]
    number: str
    panel: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None

    @property
    def names_a_work(self) -> bool:
        return bool(self.pmid or self.pmcid or self.doi)


def parse(query: str) -> FigureRef | None:
    """The figure or table a question names, or ``None`` when it names none."""
    folded = fold(query)
    found = _REFERENCE.search(folded)
    if found is None:
        return None
    pmid, pmcid, doi = _PMID.search(folded), _PMCID.search(folded), _DOI.search(folded)
    return FigureRef(
        kind=_KIND_WORDS[found.group(1)], number=found.group(2), panel=found.group(3) or None,
        pmid=pmid.group(1) if pmid else None, pmcid=pmcid.group(1).upper() if pmcid else None,
        doi=doi.group(1).rstrip(".").lower() if doi else None)


def label_key(label: str) -> tuple[str, str] | None:
    """``Fig. 2`` / ``Figure 2`` / ``Fig 2`` -> ``("figure", "2")``; ``Table 1`` -> ``("table", "1")``.
    A label that is not a numbered figure or table (a structure drawing) has no key."""
    found = _LABEL.match(label)
    if found is None:
        return None
    return ("table" if found.group(1).lower() == "table" else "figure"), found.group(2)


def _of_work(ref: FigureRef, source: Source | None) -> bool:
    if source is None:
        return False
    return bool((ref.pmid and source.pmid == ref.pmid)
                or (ref.pmcid and (source.pmcid or "").upper() == ref.pmcid)
                or (ref.doi and (source.doi or "").lower() == ref.doi))


@dataclass(frozen=True, slots=True)
class FigureLookup:
    #: ``found`` -- exactly one asset; ``ambiguous`` -- the label exists in several works and the
    #: question names none; ``not_found`` -- the work or the label is not held.
    status: Literal["found", "ambiguous", "not_found"]
    matches: tuple[tuple[Pack, Asset], ...] = ()
    reason: str = ""
    #: The question asked for a panel and the pack records none for this asset.
    panel_not_held: bool = False


def lookup(packs: Sequence[Pack], ref: FigureRef) -> FigureLookup:
    wanted = (ref.kind, ref.number)
    inside: list[tuple[Pack, Asset]] = []
    for pack in packs:
        for asset in pack.assets:
            if label_key(asset.label) != wanted:
                continue
            source = pack.source(asset.source_ref)
            if ref.names_a_work and not _of_work(ref, source):
                continue
            inside.append((pack, asset))
    named = f" of {ref.pmid and 'PMID ' + ref.pmid or ref.pmcid or ref.doi}" if ref.names_a_work else ""
    what = f"{ref.kind} {ref.number}{named}"
    if not inside:
        return FigureLookup("not_found", reason=f"no pack holds {what}")
    works = {(a.source_ref) for _, a in inside}
    if len(works) > 1:
        titles = sorted({(p.source(a.source_ref).title if p.source(a.source_ref) else a.source_ref)
                         for p, a in inside})
        return FigureLookup(
            "ambiguous", matches=tuple(inside),
            reason=f"{len(works)} works have a {ref.kind} {ref.number} ({'; '.join(titles)}): "
                   "name the paper by PMID, PMCID or DOI")
    pack, asset = inside[0]
    return FigureLookup("found", matches=((pack, asset),),
                        panel_not_held=bool(ref.panel and ref.panel != (asset.panel or "").lower()))


def caption_passage_id(asset: Asset) -> str:
    """The pack's own naming: the caption of ``K4:PMID26811972:f2`` is ``K4:PMID26811972:f2:caption``."""
    return f"{asset.asset_ref}:caption"
