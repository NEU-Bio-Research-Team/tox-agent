"""``search_knowledge``: retrieve reviewed passages that explain a result (M2).

Not a literature search and not a source of the compound's measurements. It
reads the knowledge packs (``toxagent.knowledge``) -- local files, no network,
nothing about the compound leaves the machine -- by one of two purposes, and
hands back passages as evidence records the agent reads and cites like any other.
"""
from __future__ import annotations

import functools
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...application.investigation.knowledge_service import KnowledgeBase, register_hits
from ...domain.errors import AnalysisNotFound
from ...knowledge import Hit, Purpose, decide_display, retrieve
from ...knowledge import figures
from ...knowledge.figures import caption_passage_id
from ...knowledge.packs import PACKAGED_DIR
from ...knowledge.identity import source_access, unit_kind, unit_locator
from ...knowledge.task_cards import aid_of, cards_citing
from ..registry import ToolContext, ToolDefinition, ToolOutput
from ...application.conversation.subject_resolution import binding_of


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKnowledgeInput(_Input):
    purpose: Literal["principle", "about_subject"] = Field(
        description=(
            "principle: passages that explain an assay, a method, a model or an expected failure; "
            "they need not mention this compound, and are background, never this compound's "
            "measurement. about_subject: only passages that name this run's own compound by "
            "identity; empty when none does, and it never substitutes a similar one."
        ))
    query: str = Field(min_length=2, max_length=300)
    topics: list[str] | None = Field(
        default=None, max_length=5,
        description="Optional: keep only passages tagged with one of these topics, e.g. 'herg', "
                    "'nr_ar', 'xai', 'cytotoxicity'.")
    limit: int = Field(default=5, ge=1, le=8)


@functools.lru_cache(maxsize=1)
def _cards():
    from ...knowledge import load_packaged
    from ...knowledge.task_cards import load_cards

    return load_cards(load_packaged())


def _task_card_of(cards, hit) -> dict:
    """What task a passage defines, for a model asked to compare two: the Challenge record, the
    assay's role, and -- the part that stops a mis-read -- whether the project's own mapping to it was
    ever verified. A passage no card cites carries nothing."""
    found = cards_citing(cards, hit.passage.passage_id)
    record_aid = aid_of(hit.source.url) if hit.source is not None else ""
    if not found:
        return {}
    return {"task_cards": [
        {"task_id": c.task_id, "challenge_aid": c.challenge_aid, "assay_role": c.assay_role,
         "mapping_status": c.mapping_status,
         "role_of_this_passage": ("label_source" if record_aid == c.challenge_aid
                                  else "related_record_not_a_label")} for c in found]}


def _edition_of(hit) -> dict:
    """Which edition of a document a regulator or guideline passage is, and whether anyone verified it.
    "Collected on a date" is not "in force on that date": a passage whose edition was never recorded says
    ``unknown`` and the answer must not call it the current text."""
    source = hit.source
    if source is None or source.kind not in ("regulatory", "documentation") and source.version is None:
        return {}
    edition: dict = {"state": source.edition_state, "collected_on": source.retrieved_on}
    if source.version is not None:
        edition.update({k: v for k, v in source.version.to_dict().items() if v and k != "verified"})
    return {"edition": edition}


def _asset_of(packs, hit) -> dict:
    """The figure or table a caption passage belongs to, and how it may be shown: a caption found by
    meaning still points at its own figure, and a figure's presentation is a decision of its rights,
    never of the model."""
    for pack in packs:
        if pack.manifest.pack_id != hit.pack_id:
            continue
        for asset in pack.assets:
            if caption_passage_id(asset) == hit.passage.passage_id:
                decision = decide_display(asset, pack.source(asset.source_ref),
                                          file_root=PACKAGED_DIR / pack.manifest.pack_id)
                return {"asset_ref": asset.asset_ref, "asset_label": asset.label,
                        "display": {"mode": decision.mode.value, "reason": decision.reason}}
    return {}


class _FigureLookup:
    """A question that names a figure or a table is answered by looking it up, with its own receipt."""

    def __init__(self, ref, outcome, packs) -> None:
        self.ref, self.outcome, self.packs = ref, outcome, packs

    @property
    def handled(self) -> bool:
        # A label alone ("Figure 2") is often part of an ordinary question, so it takes over only when it
        # finds exactly one figure; if the label is in several papers, or none, the question is searched
        # as usual and the ambiguity is reported beside the results. Naming the paper (PMID, PMCID, DOI)
        # makes the lookup final, found or not.
        return self.ref.names_a_work or self.outcome.status == "found"

    def retrieval(self, purpose, query):
        from ...knowledge.retrieval import Retrieval

        hits = []
        if self.outcome.status == "found":
            for pack, asset in self.outcome.matches:
                for passage in pack.passages:
                    if passage.passage_id == caption_passage_id(asset):
                        hits.append(Hit(passage, pack.source(passage.source_ref), pack.manifest.pack_id,
                                        pack.manifest.version, pack.manifest.approval.approved, 1.0))
        reason = None if hits else (self.outcome.reason or "no caption of that figure is held")
        return Retrieval(purpose, query, (), None, tuple(hits),
                         ({"pack_id": "lookup", "version": "figure-reference-v1", "approved": False,
                           "passages_in_scope": len(hits)},), reason, "figure-reference-v1")

    def view(self) -> dict:
        view: dict = {"lookup": {"kind": self.ref.kind, "number": self.ref.number,
                                 "work": self.ref.pmid or self.ref.pmcid or self.ref.doi,
                                 "status": self.outcome.status}}
        if self.outcome.panel_not_held:
            view["lookup"]["panel_requested"] = self.ref.panel
            view["lookup"]["panel_note"] = ("the pack holds the whole figure, not its panels; "
                                            "do not describe one panel on its own")
        if self.outcome.status == "ambiguous":
            view["lookup"]["candidates"] = sorted({a.source_ref for _, a in self.outcome.matches})
        return view


def _figure_lookup(packs, purpose, query):
    if purpose is not Purpose.PRINCIPLE:
        return None
    ref = figures.parse(query)
    return None if ref is None else _FigureLookup(ref, figures.lookup(packs, ref), packs)


def _excerpt(text: str, size: int = 260) -> str:
    return text if len(text) <= size else text[: size - 1].rsplit(" ", 1)[0] + "…"


def build(database, knowledge: KnowledgeBase) -> list[ToolDefinition]:
    async def search_knowledge(context: ToolContext, payload: SearchKnowledgeInput) -> ToolOutput:
        packs = await knowledge.all_packs()
        purpose = Purpose(payload.purpose)
        subjects: list[str] = []
        if purpose is Purpose.ABOUT_SUBJECT:
            subjects = await _subject_keys(database, context)
        figure = _figure_lookup(packs, purpose, payload.query)
        if figure is not None and figure.handled:
            found = figure.retrieval(purpose, payload.query)
        else:
            found = retrieve(packs, purpose, payload.query, subject=subjects,
                             limit=payload.limit, topics=payload.topics or ())
        now = datetime.now(timezone.utc)
        async with database.unit_of_work() as uow:
            registered = await register_hits(
                uow, session_id=context.session_id, run_id=context.run_id, hits=found.hits,
                purpose=purpose.value, now=now)
            await uow.commit()
        cards = _cards()
        results = [{
            "evidence_id": record.id, "passage_id": hit.passage.passage_id, "pack_id": hit.pack_id,
            "pack_version": hit.pack_version, "pack_approved": hit.approved,
            "title": hit.source.title if hit.source else "",
            "locator": unit_locator(hit.pack_id, hit.pack_version, hit.passage, approved=hit.approved),
            "position": hit.passage.locator,
            "kind": hit.passage.kind.value,
            "unit_kind": unit_kind(hit.source, hit.passage),
            "source_access": source_access(hit.source, hit.passage),
            "scope_note": hit.passage.scope_note,
            "allowed_claims": [c.value for c in hit.passage.allowed_claims],
            "excerpt": _excerpt(hit.passage.text),
            **_edition_of(hit),
            **_task_card_of(cards, hit),
            **_asset_of(packs, hit),
        } for hit, record in registered]
        extra = figure.view() if figure is not None and (figure.handled or figure.outcome.status == "ambiguous") else {}
        if figure is not None and not figure.handled and figure.outcome.status == "ambiguous":
            extra["lookup"]["note"] = figure.outcome.reason
        view = {
            **extra,
            "purpose": purpose.value, "query": payload.query,
            "searched": list(found.to_dict()["searched"]), "ranking": found.ranking_version,
            "results": results, "empty_reason": found.empty_reason,
            "reminder": (
                "These are background passages from reviewed packs. Read one with "
                "get_evidence_record before citing it. A passage of kind general_principle or "
                "model_documentation explains what an assay or method can and cannot show; it is "
                "not this compound's measurement and it never changes the model's score or the "
                "verdict. A pack marked pack_approved=false is a pilot seed: say so. A result whose "
                "source_access is abstract_only or caption_only gives that part of a work, not the "
                "work: say \"the abstract reports\" or \"the caption shows\", never \"the paper "
                "shows\", and do not state what its body or tables contain."),
        }
        return ToolOutput(canonical=view, model_view=view, ui_view=view,
                          provenance={"purpose": purpose.value, "packs": [p.manifest.pack_id for p in packs],
                                      "ranking": found.ranking_version})

    return [ToolDefinition(
        name="search_knowledge", title="Search the reviewed knowledge packs",
        description=(
            "Retrieve reviewed background passages: what an assay can and cannot distinguish, a "
            "method's limits, what a model or its explainer was validated on. Two purposes: "
            "'principle' (need not name the compound) and 'about_subject' (only records that name "
            "this run's compound). Local and read-only; nothing leaves the machine. Results are "
            "evidence records to read with get_evidence_record before citing. Use it when a "
            "compound has no measurement of its own and the question is what to make of that."),
        input_model=SearchKnowledgeInput, handler=search_knowledge,
        profiles=frozenset({"decision_support"}), soft_timeout_s=10.0, hard_timeout_s=30.0,
        cost_class="cheap")]


async def _subject_keys(database, context: ToolContext) -> list[str]:
    """Every identity key the run's subject is known by: its canonical structure
    and the names the server holds for it -- never a name the question used."""
    binding = binding_of(context)
    async with database.unit_of_work() as uow:
        analysis_id = binding.analysis_id if binding is not None else None
        if analysis_id is None and binding is None:
            session = await uow.sessions.get_unscoped(context.session_id)
            analysis_id = session.active_analysis_id if session is not None else None
        if not analysis_id:
            return []
        snapshot = await uow.analyses.get(analysis_id, session_id=context.session_id)
    if snapshot is None:
        raise AnalysisNotFound("no such analysis in this session", analysis_id=analysis_id)
    return [f"smiles:{snapshot.canonical_smiles}"]
