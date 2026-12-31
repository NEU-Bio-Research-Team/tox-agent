"""Assemble the tool registry for a deployment.

Which tools exist is a deployment fact — an evidence provider that is not
configured means those two tools are simply not registered, and the model is
never shown a capability the server cannot honour.
"""
from __future__ import annotations

from ..application.prediction.create_analysis import CreateAnalysis
from ..platform.config import PolicySettings, ResearchSettings
from ..platform.flags import is_enabled
from ..predictor.client import PredictorClient
from ..research.compound import CompoundProvider
from ..research.interfaces import ResearchProvider
from .definitions import activity as activity_tools
from .definitions import analysis as analysis_tools
from .definitions import answer as answer_tools
from .definitions import claim_review as claim_review_tools
from .definitions import compound as compound_tools
from .definitions import decision_loop as decision_loop_tools
from .definitions import decision_plan as decision_plan_tools
from .definitions import evidence as evidence_tools
from .definitions import explanation as explanation_tools
from .definitions import inventory as inventory_tools
from .definitions import knowledge as knowledge_tools
from .definitions import primitives as primitive_tools
from .definitions import procedures as procedure_tools
from .definitions import pubchem_assays as pubchem_assay_tools
from .definitions import report_synthesis as report_synthesis_tools
from .definitions import scientific_case as scientific_case_tools
from .definitions import scientific_skills as scientific_skill_tools
from .definitions import skill_drafts as skill_draft_tools
from .definitions import standing as standing_tools
from .definitions import theory as theory_tools
from .registry import FLAG_GATED_TOOLS, ToolDefinition, ToolRegistry


def _gated_off(definition: ToolDefinition) -> bool:
    flag_name = FLAG_GATED_TOOLS.get(definition.name)
    return flag_name is not None and not is_enabled(flag_name)


def _default_knowledge(predictor):
    from ..application.investigation.knowledge_service import KnowledgeBase
    from ..knowledge import model_foundation
    from ..predictor.contract import TOX21_TASKS

    async def computed():
        models = await predictor.models()
        return model_foundation.build([
            {"model_id": m.model_id, "capabilities": list(m.capabilities), "loaded": m.loaded,
             "blocked_reason": m.blocked_reason} for m in models.models], TOX21_TASKS)

    return KnowledgeBase.packaged(model_foundation=computed if predictor is not None else None)


def build_registry(
    database,
    predictor: PredictorClient,
    create_analysis: CreateAnalysis,
    settings: PolicySettings | None = None,
    *,
    research_provider: ResearchProvider | None = None,
    research_settings: ResearchSettings | None = None,
    compound_provider: CompoundProvider | None = None,
    object_store=None,
    skill_catalog=None,
    pubchem_assay_provider=None,
    independent_evidence=None,
    knowledge_base=None,
    extra: list | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()

    def add(definition: ToolDefinition) -> None:
        # A flag-gated tool with its flag off is not registered at all, so it
        # is absent from tools/list and from the profile's schema hash.
        if not _gated_off(definition):
            registry.register(definition)

    for definition in analysis_tools.build(database, predictor, create_analysis):
        add(definition)
    for definition in answer_tools.build(database, settings or PolicySettings()):
        add(definition)
    # Registered regardless of research_provider — get_artifact_inventory's
    # available_tools.evidence_search flag is how a run learns search is
    # absent, rather than the tool itself vanishing (ADS plan W2-03; unlike
    # evidence_tools below, whose absence *is* the signal for report_qa/
    # evidence_research/report_build).
    for definition in inventory_tools.build(
        database, research_provider_configured=research_provider is not None
    ):
        add(definition)
    # With a provider: search, read a record, and read its text if the provider can serve text.
    # Without one the two readers are still registered, because a unit of a local knowledge pack is
    # stored evidence and reading it needs no outside call; search stays absent, so the model is
    # never shown a search it cannot run.
    for definition in evidence_tools.build(
        database, research_provider, research_settings or ResearchSettings()
    ):
        add(definition)
    # The report-builder surface. The explanation and report tools need no
    # provider, so they exist wherever a predictor does; ``resolve_compound_record``
    # follows the same rule as the evidence tools — an unconfigured substance
    # provider means the tool is simply absent, and a report records an
    # identity gap rather than calling something that could only fail.
    for definition in explanation_tools.build(database, predictor, object_store):
        add(definition)
    # Visible only under ``report_synthesis``, the profile an orchestrated
    # build dispatches; registering it unconditionally changes no other
    # profile's tool list or schema hash.
    for definition in report_synthesis_tools.build(database):
        add(definition)
    # Always registered. The flags that used to gate these (decision_state_plan_tool,
    # scientific_case_v1) were retired on 2026-12-21 and ``flag_gated_tools`` in
    # tool_profiles.json is empty; which profile offers a tool is the profile's decision.
    for definition in decision_plan_tools.build(database):
        add(definition)
    for definition in scientific_case_tools.build(database):
        add(definition)
    if skill_catalog is None:
        from ..application.investigation.skill_catalog import load_catalog
        from ..platform.config import PACKAGE_ROOT

        skill_catalog = load_catalog(PACKAGE_ROOT / "agent_profiles")
    # Always registered (scientific_skills_v1 retired 2026-12-21). Visibility is read
    # at call time, from the finished registry: a skill is readable only if its
    # required tools are.
    for definition in scientific_skill_tools.build(
        database, skill_catalog,
        lambda profile: [tool.name for tool in registry.visible_for(profile)],
    ):
        add(definition)
    # Always registered (scientific_primitives_v1, W9-13, retired 2026-12-21).
    for definition in primitive_tools.build(database):
        add(definition)
    if pubchem_assay_provider is not None:
        for definition in pubchem_assay_tools.build(database, pubchem_assay_provider):
            add(definition)
    # The evidence ladder (docs/agent-layer/evidence-standing.md): one tool that asks
    # ChEMBL and openFDA about the run's own molecule. ``independent_evidence`` is
    # ``(chembl, openfda, compound_provider, settings)``; absent, the tool is
    # simply not registered, like any other unconfigured provider.
    if independent_evidence is not None:
        for definition in standing_tools.build(database, *independent_evidence):
            add(definition)
    # Reviewed background passages (M2): local files, no provider, so the tool is
    # registered wherever the profile lists it. K0 is computed from what the
    # predictor serves; with the predictor down the other packs still answer.
    for definition in knowledge_tools.build(
        database, knowledge_base if knowledge_base is not None else _default_knowledge(predictor)
    ):
        add(definition)
    for definition in theory_tools.build(database):
        add(definition)
    # Gated by scientific_procedures_v1 (#66): determinate work over records
    # the run already read, so it reaches no provider and a repeat is free.
    for definition in procedure_tools.build(database):
        add(definition)
    # Gated by decision_loop_v1 (#70/#71): records the gap ledger, fetches nothing.
    for definition in decision_loop_tools.build(database):
        add(definition)
    # Always registered (claim_reviewer_v1, W9-12, retired 2026-12-21); visible only
    # under claim_review.
    for definition in claim_review_tools.build(database):
        add(definition)
    # Always registered (skill_drafts_v1, W9-11, retired 2026-12-21): a proposal for
    # expert review, never a change to the catalog this or any run is offered.
    for definition in skill_draft_tools.build(database, skill_catalog):
        add(definition)
    if compound_provider is not None:
        for definition in compound_tools.build(database, compound_provider):
            add(definition)
    # Gated by activity_replay_v1 (#44). They read attached screenings, so
    # with no replay file a session simply has none to read.
    for definition in activity_tools.build(database):
        add(definition)
    for definition in extra or []:
        registry.register(definition)
    return registry
