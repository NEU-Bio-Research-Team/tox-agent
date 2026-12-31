"""The knowledge packs, as the session sees them (M2).

Retrieval is local and returns *passages*; a claim cites *evidence records*.
This module is the bridge: a passage the agent asks for becomes an accepted
evidence record of the session -- provider ``knowledge_pack``, the pack's
version and approval and the passage's allowed and forbidden uses recorded in
its facts, its text stored as a located passage -- so everything that already
guards a citation (it exists, it was read, a quotation names its locator, the
reviewer judges the claim against the text) applies to it unchanged.

It is *contextual* evidence by construction: a principle passage never counts
as a measurement of the subject, and ``standing`` refuses a value read from a
record that is not assessed ``direct``.
"""
from __future__ import annotations

import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ...domain.evidence import (
    EvidenceRecord,
    EvidenceStatus,
    SourceIdentifier,
    SourceQualityTier,
    SourceType,
)
from ...domain.evidence_text import EvidenceFullText, EvidencePassage
from ...domain.events import EventType
from ...knowledge import Hit, Pack, load_served
from ...knowledge.identity import source_access, unit_dedupe_key, unit_kind, unit_locator
from ...knowledge.packs import effective_forbidden

_LOG = logging.getLogger(__name__)
PROVIDER = "knowledge_pack"
POLICY_VERSION = "knowledge-pack-v1"
_K0_TTL_SECONDS = 60.0


@dataclass
class KnowledgeBase:
    """The packs a deployment retrieves from: the shipped ones, and K0 computed
    from whatever the predictor currently serves."""

    packs: tuple[Pack, ...] = ()
    #: Builds K0 from the live catalogue; ``None`` leaves it out.
    model_foundation: Callable[[], Awaitable[Pack | None]] | None = None
    _k0: tuple[float, Pack | None] | None = None

    @classmethod
    def packaged(cls, model_foundation: Callable[[], Awaitable[Pack | None]] | None = None,
                 *, mode: str | None = None) -> "KnowledgeBase":
        """The shipped packs as ``mode`` serves them (``knowledge.packs.served``): ``pilot`` unless
        ``TOXAGENT_KNOWLEDGE_MODE`` or ``mode`` says otherwise. Fixtures are in ``test`` mode only."""
        chosen = mode or os.environ.get("TOXAGENT_KNOWLEDGE_MODE") or "pilot"
        if chosen != "pilot":
            _LOG.warning("knowledge packs are served in %r mode%s", chosen,
                         ": fixtures written for tests are being served" if chosen == "test" else "")
        return cls(packs=load_served(chosen), model_foundation=model_foundation)

    async def all_packs(self) -> tuple[Pack, ...]:
        if self.model_foundation is None:
            return self.packs
        now = time.monotonic()
        if self._k0 is None or now - self._k0[0] > _K0_TTL_SECONDS:
            try:
                built = await self.model_foundation()
            except Exception:  # noqa: BLE001 - the predictor being down must not hide the other packs
                built = self._k0[1] if self._k0 else None
            self._k0 = (now, built)
        k0 = self._k0[1]
        return (*self.packs, k0) if k0 is not None else self.packs


_SOURCE_TYPE = {"article": SourceType.ARTICLE, "database": SourceType.DATABASE,
                "regulatory": SourceType.REGULATORY}


def _record_for(hit: Hit, *, session_id: str, now: datetime, purpose: str) -> EvidenceRecord:
    source, passage = hit.source, hit.passage
    unit = unit_locator(hit.pack_id, hit.pack_version, passage, approved=hit.approved)
    facts: dict[str, Any] = {
        "record_kind": "knowledge_passage",
        "knowledge": {
            "pack_id": hit.pack_id, "pack_version": hit.pack_version,
            "pack_approved": hit.approved, "passage_id": passage.passage_id,
            "kind": passage.kind.value,
            # ``locator`` is what a claim cites and the stored passage is found under; ``position`` is
            # where the pack says the unit sits in its work, for a person to read.
            "locator": unit, "position": passage.locator,
            "unit_kind": unit_kind(source, passage), "source_access": source_access(source, passage),
            # Whether a unit may be used as scientific evidence is the pack's approval, not the
            # model's reading of the text. An unapproved pack is a preview, and no knowledge
            # unit sets a verdict: that is the standing assessment's, from measurements.
            "about_subject": passage.about_subject,
            "scientific_use": "approved_background" if hit.approved else "preview_only",
            "can_set_verdict": False,
            "topics": list(passage.topics), "scope_note": passage.scope_note,
            "allowed_claims": [c.value for c in passage.allowed_claims],
            "forbidden_claims": sorted(c.value for c in effective_forbidden(passage)),
            "source_rights": source.rights.to_dict() if source else {},
            "origin": source.origin if source else "",
        },
    }
    record = EvidenceRecord.create(
        session_id=session_id, provider=PROVIDER, provider_record_id=passage.passage_id,
        source_type=_SOURCE_TYPE.get(source.kind if source else "", SourceType.OTHER),
        title=source.title if source else passage.source_ref, retrieved_at=now,
        identifier=SourceIdentifier(doi=source.doi if source else None,
                                    pmid=source.pmid if source else None,
                                    pmcid=source.pmcid if source else None,
                                    other=unit_dedupe_key(hit.pack_id, hit.pack_version, passage, approved=hit.approved)),
        canonical_url=(source.url or None) if source else None,
        abstract_or_excerpt=passage.text, normalized_facts=facts,
        source_quality_tier=SourceQualityTier.UNKNOWN,
    )
    # No retrieval step decides this: the pack's curation did. Recorded as
    # contextual (bears on the topic, not on the compound), never "direct".
    record = record.to_status(EvidenceStatus.NORMALIZED).to_status(EvidenceStatus.ACCEPTED)
    from dataclasses import replace

    return replace(record, relevance_assessment={
        "relevance": "contextual", "reason_codes": ["knowledge_pack", passage.kind.value],
        "policy_version": POLICY_VERSION, "purpose": purpose})


async def register_hits(
    uow, *, session_id: str, run_id: str, hits: Sequence[Hit], purpose: str, now: datetime,
) -> list[tuple[Hit, EvidenceRecord]]:
    """Make each hit an evidence record of the session, once. A passage already
    registered in this session returns the record it has, so asking twice does
    not make two sources."""
    registered: list[tuple[Hit, EvidenceRecord]] = []
    for hit in hits:
        candidate = _record_for(hit, session_id=session_id, now=now, purpose=purpose)
        existing = await uow.evidence.find_by_dedupe_key(session_id, candidate.dedupe_key)
        if existing is not None:
            registered.append((hit, existing))
            continue
        stored = await uow.evidence.add_if_absent(candidate)
        if stored is candidate:
            await uow.evidence_text.add_if_absent(EvidenceFullText.retrieved(
                evidence_id=candidate.id, session_id=session_id, run_id=run_id,
                passages=(EvidencePassage(
                    locator=unit_locator(hit.pack_id, hit.pack_version, hit.passage, approved=hit.approved),
                    section=hit.passage.locator,
                    kind="abstract" if hit.passage.locator == "abstract" else "paragraph",
                    text=hit.passage.text),),
                section_titles=(hit.passage.locator,), omitted={}, truncated=False,
                full_text_id=hit.passage.passage_id, now=now,
                provenance={"provider": PROVIDER, "pack_id": hit.pack_id,
                            "pack_version": hit.pack_version, "replayed": False,
                            "source_access": source_access(hit.source, hit.passage)}))
            uow.emit(session_id=session_id, type=EventType.EVIDENCE_CREATED,
                     entity_type="evidence", entity_id=candidate.id, run_id=run_id,
                     payload={"provider": PROVIDER, "status": candidate.status.value,
                              "pack_id": hit.pack_id})
        registered.append((hit, stored))
    return registered
