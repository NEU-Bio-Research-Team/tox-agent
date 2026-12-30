"""What the knowledge packs hold, and what each kind of passage may be used for.

A pack is a reviewed, versioned set of sources and passages the agent may
retrieve to *explain* a result: what an assay can and cannot tell, what a
method's limits are, what a model was validated on. It is not where a
compound's measurements come from (those are read from their own records) and
it never carries an agent's earlier answer: an answer is not a source.

The one idea that makes it safe to retrieve a good paper that never names the
compound is the separation of three decisions (design, "liên quan phải gắn với
câu hỏi"):

1. *Is it worth reading for this question?*  Retrieval, by purpose.
2. *What kind of statement may it support?*  The passage's ``kind`` and its
   ``allowed_claims``.
3. *May it change a verdict?*  Never, unless it is a direct measurement of the
   subject, and then only through the endpoint's own rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Mapping


class PassageKind(str, Enum):
    DIRECT_MEASUREMENT = "direct_measurement"
    SAME_SUBJECT_CONTEXT = "same_subject_context"
    ANALOGUE = "analogue"
    GENERAL_PRINCIPLE = "general_principle"
    MODEL_DOCUMENTATION = "model_documentation"
    UNRESOLVED = "unresolved"


class ClaimType(str, Enum):
    """What a statement made from a passage can be."""

    EXPLAIN_ASSAY_LIMIT = "explain_assay_limit"
    DISCUSS_ALTERNATIVE = "discuss_alternative"
    DEFINE_TERM = "define_term"
    DESCRIBE_METHOD = "describe_method"
    STATE_MODEL_SCOPE = "state_model_scope"
    READ_ACROSS_CONTEXT = "read_across_context"
    CONTEXT_ABOUT_SUBJECT = "context_about_subject"
    MEASURED_ON_SUBJECT = "measured_on_subject"
    OVERRIDE_PREDICTION = "override_prediction"
    SET_VERDICT = "set_verdict"


#: What each kind may support. A pack may narrow this list for a passage; it may
#: not widen it.
DEFAULT_ALLOWED: Final[dict[PassageKind, frozenset[ClaimType]]] = {
    PassageKind.GENERAL_PRINCIPLE: frozenset({
        ClaimType.EXPLAIN_ASSAY_LIMIT, ClaimType.DISCUSS_ALTERNATIVE, ClaimType.DEFINE_TERM,
        ClaimType.DESCRIBE_METHOD}),
    PassageKind.MODEL_DOCUMENTATION: frozenset({
        ClaimType.DESCRIBE_METHOD, ClaimType.STATE_MODEL_SCOPE, ClaimType.DEFINE_TERM}),
    PassageKind.ANALOGUE: frozenset({ClaimType.DISCUSS_ALTERNATIVE, ClaimType.READ_ACROSS_CONTEXT}),
    PassageKind.SAME_SUBJECT_CONTEXT: frozenset({ClaimType.CONTEXT_ABOUT_SUBJECT}),
    PassageKind.DIRECT_MEASUREMENT: frozenset({
        ClaimType.MEASURED_ON_SUBJECT, ClaimType.CONTEXT_ABOUT_SUBJECT}),
    PassageKind.UNRESOLVED: frozenset(),
}

#: Statements no passage but a direct measurement may support, and even a
#: direct measurement reaches a verdict only through the endpoint's own rule.
VERDICT_CLAIMS: Final[frozenset[ClaimType]] = frozenset({
    ClaimType.MEASURED_ON_SUBJECT, ClaimType.OVERRIDE_PREDICTION, ClaimType.SET_VERDICT})


class RightState(str, Enum):
    ALLOWED = "allowed"
    #: A link and a short quotation, nothing stored or redistributed.
    LINK_ONLY = "link_only"
    NON_COMMERCIAL = "non_commercial"
    DENIED = "denied"
    UNCHECKED = "unchecked"


@dataclass(frozen=True, slots=True)
class Rights:
    """Rights are per action, because reading a paper and keeping its figure are
    different permissions (design, "Kiểm quyền trước khi lấy")."""

    read: RightState = RightState.UNCHECKED
    store_copy: RightState = RightState.UNCHECKED
    quote: RightState = RightState.UNCHECKED
    show_figure: RightState = RightState.UNCHECKED
    reexport: RightState = RightState.UNCHECKED
    license: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"read": self.read.value, "store_copy": self.store_copy.value,
                "quote": self.quote.value, "show_figure": self.show_figure.value,
                "reexport": self.reexport.value, "license": self.license}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rights":
        def state(key: str) -> RightState:
            return RightState(raw.get(key, "unchecked"))
        return cls(read=state("read"), store_copy=state("store_copy"), quote=state("quote"),
                   show_figure=state("show_figure"), reexport=state("reexport"),
                   license=str(raw.get("license") or ""))


@dataclass(frozen=True, slots=True)
class Approval:
    """Who vouches for a pack. ``proposed`` is what an unreviewed seed carries;
    an answer that cites one says so."""

    status: str = "proposed"          # proposed | approved
    approver: str = ""
    on: str = ""

    @property
    def approved(self) -> bool:
        return self.status == "approved"

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "approver": self.approver, "on": self.on}


@dataclass(frozen=True, slots=True)
class Source:
    source_ref: str
    title: str
    kind: str                           # article | database | regulatory | documentation
    rights: Rights
    url: str = ""
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    retrieved_on: str = ""
    origin: str = "verified_api"        # verified_api | fixture | computed

    def to_dict(self) -> dict[str, Any]:
        return {"source_ref": self.source_ref, "title": self.title, "kind": self.kind,
                "rights": self.rights.to_dict(), "url": self.url, "doi": self.doi,
                "pmid": self.pmid, "pmcid": self.pmcid, "retrieved_on": self.retrieved_on,
                "origin": self.origin}


@dataclass(frozen=True, slots=True)
class Passage:
    passage_id: str
    source_ref: str
    locator: str
    text: str
    kind: PassageKind
    topics: tuple[str, ...] = ()
    #: Canonical key of the subject the passage is about; ``None`` for a
    #: principle, which is about no compound.
    about_subject: str | None = None
    allowed_claims: tuple[ClaimType, ...] = ()
    forbidden_claims: tuple[ClaimType, ...] = ()
    #: When it applies and when it does not, in the pack curator's words.
    scope_note: str = ""
    language: str = "en"

    def to_dict(self) -> dict[str, Any]:
        return {"passage_id": self.passage_id, "source_ref": self.source_ref,
                "locator": self.locator, "text": self.text, "kind": self.kind.value,
                "topics": list(self.topics), "about_subject": self.about_subject,
                "allowed_claims": [c.value for c in self.allowed_claims],
                "forbidden_claims": [c.value for c in self.forbidden_claims],
                "scope_note": self.scope_note, "language": self.language}


@dataclass(frozen=True, slots=True)
class Asset:
    """A figure or table of a source, with the rights that decide whether it may
    be shown (M3)."""

    asset_ref: str
    source_ref: str
    kind: str                           # figure | table
    label: str                          # "Figure 2"
    caption: str
    rights: Rights
    panel: str = ""
    url: str = ""
    file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"asset_ref": self.asset_ref, "source_ref": self.source_ref, "kind": self.kind,
                "label": self.label, "caption": self.caption, "panel": self.panel,
                "rights": self.rights.to_dict(), "url": self.url, "file": self.file}


@dataclass(frozen=True, slots=True)
class PackManifest:
    pack_id: str
    version: str
    title: str
    owner: str
    description: str
    approval: Approval
    content_sha256: str
    created_on: str
    #: ``curated`` (a person chose it), ``computed`` (derived from the running
    #: deployment, e.g. the model foundation) or ``fixture`` (synthetic, for tests).
    origin: str = "curated"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"pack_id": self.pack_id, "version": self.version, "title": self.title,
                "owner": self.owner, "description": self.description,
                "approval": self.approval.to_dict(), "content_sha256": self.content_sha256,
                "created_on": self.created_on, "origin": self.origin, "notes": self.notes}


@dataclass(frozen=True, slots=True)
class Pack:
    manifest: PackManifest
    sources: tuple[Source, ...]
    passages: tuple[Passage, ...]
    assets: tuple[Asset, ...] = field(default=())

    def source(self, source_ref: str) -> Source | None:
        return next((s for s in self.sources if s.source_ref == source_ref), None)
