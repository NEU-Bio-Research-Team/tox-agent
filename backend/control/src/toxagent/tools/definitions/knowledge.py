"""``search_knowledge``: retrieve reviewed passages that explain a result (M2).

Not a literature search and not a source of the compound's measurements. It
reads the knowledge packs (``toxagent.knowledge``) -- local files, no network,
nothing about the compound leaves the machine -- by one of two purposes, and
hands back passages as evidence records the agent reads and cites like any other.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ...application.investigation.knowledge_service import KnowledgeBase, register_hits
from ...domain.errors import AnalysisNotFound
from ...knowledge import Purpose, retrieve
from ...knowledge.identity import unit_locator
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


def _excerpt(text: str, size: int = 260) -> str:
    return text if len(text) <= size else text[: size - 1].rsplit(" ", 1)[0] + "…"


def build(database, knowledge: KnowledgeBase) -> list[ToolDefinition]:
    async def search_knowledge(context: ToolContext, payload: SearchKnowledgeInput) -> ToolOutput:
        packs = await knowledge.all_packs()
        purpose = Purpose(payload.purpose)
        subjects: list[str] = []
        if purpose is Purpose.ABOUT_SUBJECT:
            subjects = await _subject_keys(database, context)
        found = retrieve(packs, purpose, payload.query, subject=subjects,
                         limit=payload.limit, topics=payload.topics or ())
        now = datetime.now(timezone.utc)
        async with database.unit_of_work() as uow:
            registered = await register_hits(
                uow, session_id=context.session_id, run_id=context.run_id, hits=found.hits,
                purpose=purpose.value, now=now)
            await uow.commit()
        results = [{
            "evidence_id": record.id, "passage_id": hit.passage.passage_id, "pack_id": hit.pack_id,
            "pack_version": hit.pack_version, "pack_approved": hit.approved,
            "title": hit.source.title if hit.source else "",
            "locator": unit_locator(hit.pack_id, hit.pack_version, hit.passage),
            "position": hit.passage.locator,
            "kind": hit.passage.kind.value, "scope_note": hit.passage.scope_note,
            "allowed_claims": [c.value for c in hit.passage.allowed_claims],
            "excerpt": _excerpt(hit.passage.text),
        } for hit, record in registered]
        view = {
            "purpose": purpose.value, "query": payload.query,
            "searched": list(found.to_dict()["searched"]), "ranking": found.ranking_version,
            "results": results, "empty_reason": found.empty_reason,
            "reminder": (
                "These are background passages from reviewed packs. Read one with "
                "get_evidence_record before citing it. A passage of kind general_principle or "
                "model_documentation explains what an assay or method can and cannot show; it is "
                "not this compound's measurement and it never changes the model's score or the "
                "verdict. A pack marked pack_approved=false is a pilot seed: say so."),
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
