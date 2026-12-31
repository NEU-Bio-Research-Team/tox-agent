"""What a Tox21 task is, as a card a person can check (PR E of the K1-K5 plan).

The assay behind a task name is a *fact about a PubChem record*, not about the name. A card says
which Challenge AID is the task's label source, what the assay measures and in what system, which
other AIDs are related but are *not* label sources (the antagonist-mode records of the same receptor),
and where each statement was read: every ``ref`` is a passage of a pack, so the reader opens the
source's own words.

``mapping_status`` is the part nobody may fill in by resemblance of names:

* ``reference_only`` -- the card describes the Challenge's record. It does not say the project's
  dataset, loader, labels or served model use it. Every card starts here.
* ``verified_for_dataset`` -- a named person matched all of those to the Challenge record, on a date,
  with a written basis. The loader refuses the status without the three fields.
* ``disputed`` -- someone found a mismatch; the basis says what.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

from .model import Pack
from .tasks import task_of

CARD_DIR: Final = Path(__file__).parent / "task_cards"
SCHEMA_VERSION: Final = "task-card-v1"
STATUSES: Final = ("reference_only", "verified_for_dataset", "disputed")
ASSAY_ROLES: Final = ("agonist", "antagonist")


class TaskCardError(ValueError):
    """A card that cannot be trusted; nothing is loaded from a file that has one."""


@dataclass(frozen=True, slots=True)
class RelatedAid:
    aid: str
    assay_role: str
    same_system: str
    #: Always ``False`` for what the loader accepts: a related record is context, never a label.
    is_label_source: bool = False


@dataclass(frozen=True, slots=True)
class TaskCard:
    task_id: str
    challenge_aid: str
    assay_role: str
    target_form: str
    readout: str
    direction: str
    related_aids: tuple[RelatedAid, ...]
    aliases: tuple[str, ...]
    label_transform: str
    mapping_status: str
    quality_notes: str
    refs: tuple[str, ...]
    task_order_version: str
    dataset_release: str
    verified_by: str = ""
    verified_on: str = ""
    verification_basis: str = ""

    @property
    def label_sources(self) -> tuple[str, ...]:
        """The AIDs whose results may be read as this task's label. Never a related record."""
        return (self.challenge_aid,)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "challenge_aid": self.challenge_aid,
            "assay_role": self.assay_role, "target_form": self.target_form,
            "readout": self.readout, "direction": self.direction,
            "related_aids": [{"aid": r.aid, "assay_role": r.assay_role,
                              "same_system": r.same_system, "is_label_source": False}
                             for r in self.related_aids],
            "aliases": list(self.aliases), "label_transform": self.label_transform,
            "mapping_status": self.mapping_status, "quality_notes": self.quality_notes,
            "refs": list(self.refs), "task_order_version": self.task_order_version,
            "dataset_release": self.dataset_release}


def _card(raw: dict[str, Any], *, order: str, release: str) -> TaskCard:
    related = tuple(RelatedAid(aid=str(r["aid"]), assay_role=str(r["assay_role"]),
                               same_system=str(r.get("same_system", "")),
                               is_label_source=bool(r.get("is_label_source", False)))
                    for r in raw.get("related_aids", ()))
    return TaskCard(
        task_id=raw["task_id"], challenge_aid=str(raw["challenge_aid"]), assay_role=raw["assay_role"],
        target_form=raw["target_form"], readout=raw["readout"], direction=raw["direction"],
        related_aids=related, aliases=tuple(raw.get("aliases", ())),
        label_transform=raw.get("label_transform", "not_established"),
        mapping_status=raw["mapping_status"], quality_notes=raw.get("quality_notes", ""),
        refs=tuple(raw.get("refs", ())), task_order_version=order, dataset_release=release,
        verified_by=raw.get("verified_by", ""), verified_on=raw.get("verified_on", ""),
        verification_basis=raw.get("verification_basis", ""))


def aid_of(url: str) -> str:
    """``https://pubchem.ncbi.nlm.nih.gov/bioassay/743040`` -> ``743040``."""
    tail = url.rstrip("/").rsplit("/", 1)[-1]
    return tail if tail.isdigit() else ""


def problems(cards: Sequence[TaskCard], packs: Sequence[Pack]) -> list[str]:
    """Everything wrong with a set of cards, against the packs they cite; empty when sound."""
    found: list[str] = []
    passages = {p.passage_id: (pack, p) for pack in packs for p in pack.passages}
    seen: set[str] = set()
    for card in cards:
        where = f"card {card.task_id}"
        if task_of(card.task_id) != card.task_id:
            found.append(f"{where} is not one of the twelve tasks of {card.task_order_version}")
        if card.task_id in seen:
            found.append(f"{where} appears twice")
        seen.add(card.task_id)
        if card.mapping_status not in STATUSES:
            found.append(f"{where} has status {card.mapping_status!r}")
        if card.assay_role not in ASSAY_ROLES:
            found.append(f"{where} has assay_role {card.assay_role!r}")
        if card.mapping_status == "verified_for_dataset" and not (
                card.verified_by and card.verified_on and card.verification_basis):
            found.append(f"{where} claims verified_for_dataset without who, when and on what basis")
        if card.challenge_aid in {r.aid for r in card.related_aids}:
            found.append(f"{where} lists its own label AID as a related record")
        for related in card.related_aids:
            if related.is_label_source:
                found.append(f"{where}: related AID {related.aid} is marked as a label source; "
                             "a related record is context, never a label")
        if not card.refs:
            found.append(f"{where} cites nothing")
        cited_aids: set[str] = set()
        for ref in card.refs:
            if ref not in passages:
                found.append(f"{where} cites {ref}, which no pack holds")
                continue
            source = next((s for s in passages[ref][0].sources
                           if s.source_ref == passages[ref][1].source_ref), None)
            if source is not None:
                cited_aids.add(aid_of(source.url) or source.source_ref.removeprefix("PubChemAID"))
        if card.challenge_aid not in cited_aids:
            found.append(f"{where} cites no passage of its own AID {card.challenge_aid}")
        for related in card.related_aids:
            if related.aid not in cited_aids:
                found.append(f"{where} names related AID {related.aid} without citing its record")
    return found


def load_cards(packs: Sequence[Pack], directory: Path = CARD_DIR) -> tuple[TaskCard, ...]:
    """Every card shipped with the product, checked against the packs it cites."""
    cards: list[TaskCard] = []
    for path in sorted(directory.glob("*.json")) if directory.exists() else ():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise TaskCardError(f"{path.name}: schema_version {raw.get('schema_version')!r}")
        order, release = raw["task_order_version"], raw["dataset_release"]
        cards.extend(_card(c, order=order, release=release) for c in raw["cards"])
    bad = problems(cards, packs)
    if bad:
        raise TaskCardError("; ".join(bad))
    return tuple(cards)


def cards_citing(cards: Sequence[TaskCard], passage_id: str) -> tuple[TaskCard, ...]:
    return tuple(c for c in cards if passage_id in c.refs)
