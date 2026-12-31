"""Searching external literature on behalf of a run (plan section 8.4, Phase 5).

``search_toxicology_evidence`` is the only path by which external literature enters a
session, and every hit goes through deterministic acceptance policy before it is
stored: a search result is not evidence until then (plan section 5.6). That whole
workflow lives here -- who the search is about, whether it is allowed, what is asked of
the provider, what is stored and what the model is shown of it.

The tool in ``tools/definitions/evidence.py`` is an adapter over this: it owns the
input schema, puts provider text in a trust envelope, and shapes the ``ToolOutput``.
It lives there because ``ToolOutput`` and the envelope are the tool plane's types; an
application service that returned them would make ``application`` depend on ``tools``.

Transactions are kept as they were when this was a closure inside the tool: the
provider is called outside any write transaction, and a read for one decision is its
own short unit of work.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import Any, Mapping, Sequence

from ...domain.errors import AnalysisNotFound, EvidenceUnavailable, ToolDenied
from ...domain.events import EventType
from ...domain.evidence import EvidenceStatus
from ...research import target_catalog
from ...research.interfaces import ResearchProvider
from ...research.measurement import is_measured_value
from ...research.normalization import hit_to_evidence
from ...research.policy import decide_acceptance, filter_source_types
from ...research.query_plan import fielded_query, principle_query, ranked_first, topic_query
from ...research.relevance import (
    RELEVANCE_POLICY_VERSION,
    TARGET_RELEVANCE_POLICY_VERSION,
    CompoundIdentity,
    RelevanceTarget,
    RetrievalBudget,
    assess,
)
from ...research.text_access import access_of
from ...research.web_guard import names_the_subject
from ..conversation.subject_resolution import binding_of
from ..runs.budget import decision_support_limit
from ..tool_context import ToolContext
from . import effort, scientific_case_service
from .investigation_router import FULL_PROFILE, LITERATURE_PROFILE, LITERATURE_REPAIR_PROFILE
from .literature import has_excerpt

#: Fields a search result shows without a follow-up ``get_evidence_record``
#: call — enough to judge relevance, not enough to cite in detail (plan
#: section 8.4: "Search result chỉ trả compact metadata; không dump full
#: payload").
_SEARCH_RESULT_FIELDS = (
    "title", "authors", "published_at", "source_type", "source_quality_tier",
    "identifier", "canonical_url",
)


def budget_limit(context: ToolContext, name: str) -> int | None:
    """One budget across investigation, a read profile and its repair."""
    if context.budget and context.budget.get(name) is not None:
        return int(context.budget[name])
    if context.profile in (FULL_PROFILE, LITERATURE_PROFILE, LITERATURE_REPAIR_PROFILE):
        return decision_support_limit(name)
    return None


def access_flags(record) -> dict[str, Any]:
    return {
        "has_excerpt": has_excerpt(record),
        "has_measurement": is_measured_value(record.normalized_facts),
        "text_access": access_of(record.normalized_facts).value,
    }


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class SearchRequest:
    """What a search asks for, as the tool schema validated it."""

    query: str
    limit: int
    analysis_id: str | None = None
    screening_id: str | None = None
    source_types: Sequence[str] | None = None
    date_from: date | None = None
    endpoint: str | None = None
    compound_names: Sequence[str] | None = None


@dataclass(frozen=True)
class SearchedRecord:
    """An accepted record as the model is shown it, before its text goes in an envelope."""

    view: dict[str, Any]
    provider: str
    provider_record_id: str


@dataclass(frozen=True)
class SearchOutcome:
    #: The flat view: what was asked, how many were accepted and rejected, the results.
    summary: dict[str, Any]
    #: The accepted records in order; the tool puts each one's text in an envelope.
    records: list[SearchedRecord]
    #: Where the search came from. The tool adds the trust-signal summary to it.
    provenance: dict[str, Any]


@dataclass(frozen=True)
class _SearchSubject:
    analysis_id: str | None = None
    screening: Any = None
    target_entry: target_catalog.CatalogTarget | None = None

    @property
    def screening_id(self) -> str | None:
        return self.screening.screening_id if self.screening is not None else None

    @property
    def _subject(self) -> Mapping[str, Any]:
        return ((self.screening.record.get("screening_state") or {}).get("subject") or {}
                if self.screening is not None else {})

    @property
    def canonical_smiles(self) -> str:
        return str(self._subject.get("canonical_smiles") or "")

    @property
    def target(self) -> Mapping[str, Any]:
        return self._subject.get("target") or {}

    @property
    def ligand_names(self) -> tuple[str, ...]:
        names = (self.screening.record.get("subject_names") or ()) if self.screening else ()
        return tuple(str(n) for n in names if str(n).strip())

    def relevance_target(self) -> RelevanceTarget:
        target_id = str(self.target.get("target_id") or "")
        if self.target_entry is None:
            return RelevanceTarget(target_id=target_id, uncataloged=True)
        return RelevanceTarget(target_id=self.target_entry.target_id,
                               target_terms=self.target_entry.vocabulary)

    def view(self) -> dict[str, Any]:
        return {
            "kind": "activity_screening", "screening_id": self.screening_id,
            "target_id": self.target.get("target_id"),
            "assay_context": self._subject.get("assay_context"),
            "target_capability": (
                "in_catalog" if self.target_entry is not None else "not_in_catalog"
            ),
            "target_catalog": target_catalog.CATALOG_VERSION,
        }


async def _search_subject(database, context: ToolContext, request: SearchRequest, binding) -> _SearchSubject:
    """What a search is about. With a bound run it is the run's subject (or
    the toxicity analysis linked to it); a model naming another one is refused,
    because the query's words never change the subject."""
    from ...domain.errors import InvalidRequest, ScreeningNotFound
    from ...domain.subject import SubjectKind

    screening_id = request.screening_id
    analysis_id = request.analysis_id
    if screening_id and analysis_id:
        raise InvalidRequest("a search is about one subject: give analysis_id or screening_id")
    if binding is not None:
        allowed_analyses = {binding.analysis_id} - {None}
        toxicity = binding.artifact("toxicity_snapshot")
        if toxicity is not None and toxicity.local_id:
            allowed_analyses.add(toxicity.local_id)
        if analysis_id and analysis_id not in allowed_analyses:
            raise ToolDenied(
                "this run is about another subject; a search is about the run's own subject",
                reason="subject_mismatch", subject_ref=dict(binding.subject_ref),
            )
        if screening_id and screening_id != binding.screening_id:
            raise ToolDenied(
                "this run is about another subject; a search is about the run's own subject",
                reason="subject_mismatch", subject_ref=dict(binding.subject_ref),
            )
        if not analysis_id and not screening_id:
            if binding.kind is SubjectKind.ANALYSIS:
                analysis_id = binding.analysis_id
            else:
                screening_id = binding.screening_id
    if screening_id:
        async with database.unit_of_work() as uow:
            attachment = await uow.screenings.get(screening_id, session_id=context.session_id)
        if attachment is None:
            raise ScreeningNotFound("no such screening attached to this session",
                                    screening_id=screening_id)
        target = ((attachment.record.get("screening_state") or {}).get("subject") or {}).get(
            "target") or {}
        return _SearchSubject(
            screening=attachment,
            target_entry=target_catalog.lookup(target.get("target_id"),
                                               uniprot_id=target.get("uniprot_id")),
        )
    return _SearchSubject(analysis_id=analysis_id)


def _identity_strings(snapshot, subject) -> tuple[list[str], list[str]]:
    """What identifies the run's subject on the wire: its structures (as typed and as
    canonicalised) and the ligand names a screening holds."""
    structures: list[str] = []
    for holder, fields in ((snapshot, ("input_smiles", "canonical_smiles")),
                           (subject, ("canonical_smiles",))):
        for field in fields:
            value = getattr(holder, field, "") if holder is not None else ""
            if value and value not in structures:
                structures.append(value)
    return structures, list(getattr(subject, "ligand_names", ()) or ())


def _server_held_names(observations) -> list[str]:
    """Names the server matched to this structure itself: ChEMBL's preferred
    name (W9-13) and the compound resolver's. Live e2e, 2026-09-26: with only
    the SMILES as a name, every paper about terfenadine was "compound_mismatch"
    although ChEMBL had already named the structure in the same run."""
    names: list[str] = []
    for observation in observations:
        payload = observation.canonical_payload
        if observation.schema_version == "activity-summary-1":
            found = [payload.get("molecule_name")]
        elif observation.schema_version == "compound-record-v1" and payload.get("resolved"):
            found = [payload.get("preferred_name"), *(payload.get("synonyms") or ())[:5]]
        elif observation.schema_version == "evidence-standing-v1":
            # The evidence ladder resolves the structure to names itself (PubChem, ChEMBL) before it
            # asks anyone about them; a run that checked the prediction first has them here.
            found = list(((payload.get("identity") or {}).get("names_searched")) or ())[:6]
        else:
            continue
        for name in found:
            if isinstance(name, str) and name.strip() and name.strip() not in names:
                names.append(name.strip())
    return names


@dataclass(frozen=True)
class _Admitted:
    """A search that is allowed to go ahead, and what was read to decide that."""

    subject: _SearchSubject
    snapshot: Any
    binding: Any
    literature: bool
    state: Any
    max_searches: int | None
    used: int
    stalled: int


@dataclass(frozen=True)
class _Retrieved:
    hits: list
    budget: RetrievalBudget
    assessment_target: RelevanceTarget | None
    identity: CompoundIdentity | None
    plan_query: str | None
    principle_q: str | None


@dataclass(frozen=True)
class _Stored:
    records: list[SearchedRecord]
    result_views: list[dict]
    accepted: int
    rejected: int
    reused: int
    promoted: int


class EvidenceSearch:
    """One provider, one set of allowed hosts, and the workflow of a search."""

    def __init__(self, database, provider: ResearchProvider, *, allowed_hosts: tuple[str, ...]) -> None:
        self._db = database
        self._provider = provider
        self._allowed_hosts = allowed_hosts

    async def execute(self, context: ToolContext, request: SearchRequest) -> SearchOutcome:
        admitted = await self._admit(context, request)
        await self._refuse_a_web_query_that_names_the_subject(request, admitted)
        retrieved = await self._retrieve(request, admitted)
        stored = await self._store(context, retrieved, admitted)
        return self._describe(request, admitted, retrieved, stored)

    # --- may this search go ahead -------------------------------------------

    async def _admit(self, context: ToolContext, request: SearchRequest) -> _Admitted:
        binding = binding_of(context)
        literature = context.profile == LITERATURE_PROFILE
        if literature and (request.analysis_id or request.screening_id):
            raise ToolDenied("This literature turn has no bound analysis or screening.",
                             reason="subject_mismatch")
        subject = await _search_subject(self._db, context, request, binding)
        max_searches = budget_limit(context, "max_searches")
        used = 0
        async with self._db.unit_of_work() as uow:
            snapshot = (
                await uow.analyses.get(subject.analysis_id, session_id=context.session_id)
                if subject.analysis_id else None
            )
            if max_searches is not None:
                # Counted *including* this call: ToolRunner._reserve already
                # inserted this call's own "running" row before the handler
                # ran, so on the Nth search this count is already N — the
                # budget is "at most N searches", not "N searches before
                # this one".
                used = await uow.tool_calls.count_for_run_and_tool(
                    context.run_id, "search_toxicology_evidence"
                )
            state = await uow.decision_states.get(context.run_id) if literature else None
        if snapshot is None and subject.analysis_id:
            raise AnalysisNotFound("no such analysis in this session",
                                   analysis_id=subject.analysis_id)
        # W9-07: the researcher's data scope is a permission. A compound
        # restricted to internal data is never sent to a provider — from a
        # chat turn or from either report path. AG-EVIDENCE: keyed by the
        # run's bound subject when it has one, so every arm and provider
        # passes the same guard.
        async with self._db.unit_of_work() as uow:
            refusal = await scientific_case_service.external_search_refusal(
                uow, session_id=context.session_id,
                analysis_id=(
                    binding.analysis_id if binding is not None
                    else snapshot.id if snapshot is not None else None
                ),
                binding=binding,
            )
        if refusal is not None:
            raise ToolDenied(
                "the researcher's data scope for this compound does not allow external "
                "literature search "
                f"({refusal}). Answer from the predictor, the session's existing records "
                "and what the researcher supplied, and say that external literature was "
                "not searched at the researcher's request.",
                reason="case_data_scope",
            )
        if max_searches is not None and used > max_searches:
            raise ToolDenied(
                f"this run has reached its budget of {max_searches} "
                "evidence searches. Broadening or repeating the query further will not be "
                "admitted — synthesize an answer from what has already been read, and say "
                "what remains unsearched as a scope limitation rather than a negative finding.",
                searches_used=used - 1, max_searches=max_searches,
            )
        stalled = effort.stall_limit(context.budget or {})
        if state and state.usage.get("searches_without_gain", 0) >= stalled:
            raise ToolDenied(
                "Consecutive queries added no records. Read a new excerpt or passage from the "
                "existing leads before searching again, or stop with sources_do_not_resolve. "
                "Do not repeat the searches.", reason="no_search_progress",
            )
        return _Admitted(
            subject=subject, snapshot=snapshot, binding=binding, literature=literature,
            state=state, max_searches=max_searches, used=used, stalled=stalled,
        )

    def _routes_to_web(self, request: SearchRequest) -> bool:
        routes_to_web = getattr(self._provider, "routes_to_web", None)
        return routes_to_web is not None and bool(routes_to_web(request.source_types))

    async def _refuse_a_web_query_that_names_the_subject(
        self, request: SearchRequest, admitted: _Admitted
    ) -> None:
        if not self._routes_to_web(request):
            return
        # A web query leaves the machine. It may ask about an assay, an endpoint or a
        # method; it may not name this compound or its structure, which for an
        # unpublished compound is the one thing that must not be sent out.
        structures, names = _identity_strings(admitted.snapshot, admitted.subject)
        held: list[str] = []
        if admitted.snapshot is not None:
            async with self._db.unit_of_work() as uow:
                held = _server_held_names(
                    await uow.observations.list_for_analysis(admitted.snapshot.id)
                )
        why = names_the_subject(request.query, structures=structures, names=(*names, *held))
        if why is not None:
            raise ToolDenied(
                "a web query must not name this compound or give its structure: describe "
                "the question by endpoint, assay or method instead (the compound stays "
                "on this machine).",
                reason="web_query_names_the_subject", rule=why,
            )

    # --- what is asked of the provider --------------------------------------

    async def _retrieve(self, request: SearchRequest, admitted: _Admitted) -> _Retrieved:
        provider = self._provider
        subject, snapshot = admitted.subject, admitted.snapshot
        web_routed = self._routes_to_web(request)
        budget = RetrievalBudget.from_request(request.limit)
        assessment_target = (
            RelevanceTarget(endpoint=request.endpoint) if request.endpoint
            # A screening's search is always judged against its target: there
            # is no unassessed path for a subject-bound activity question.
            else subject.relevance_target() if subject.screening is not None else None
        )
        hits = await provider.search(
            query=request.query,
            source_types=request.source_types,
            date_from=request.date_from,
            # With relevance assessment on, the user's limit bounds what may
            # become citable, not how many results are looked at: you cannot
            # know a paper is irrelevant without reading it, and asking the
            # provider for exactly two means two chances to find the right two.
            limit=budget.max_reads if assessment_target is not None else request.limit,
        )
        hits = filter_source_types(hits, request.source_types)

        # Assembled from the snapshot the server holds, never from what the
        # model says the molecule is called: a query plan built out of
        # model-supplied names would let it search for what it expected.
        # No snapshot means no molecule (W9-08): results are then judged on
        # the endpoint alone, never on names the model supplied.
        identity = None
        server_names: list[str] = []
        if snapshot is not None:
            async with self._db.unit_of_work() as uow:
                held = _server_held_names(await uow.observations.list_for_analysis(snapshot.id))
            server_names = list(held)
            identity = CompoundIdentity(
                canonical_smiles=snapshot.canonical_smiles,
                preferred_name=held[0] if held else snapshot.canonical_smiles,
                synonyms=(*held[1:], *(request.compound_names or ())),
            )
        elif subject.screening is not None:
            # AG-EVIDENCE: the ligand as the frozen screening states it, and
            # the names the server holds for it -- never a name the query used.
            held = list(subject.ligand_names)
            server_names = list(held)
            identity = CompoundIdentity(
                canonical_smiles=subject.canonical_smiles,
                preferred_name=held[0] if held else subject.canonical_smiles,
                synonyms=(*held[1:], *(request.compound_names or ())),
            )
        # A second query, built from the names the server holds (never the model's), for the papers
        # that name the compound in their abstract and report a value. The model's own query is run
        # first and kept; this one only adds. Europe PMC only: the syntax is its own, and a frozen
        # corpus or a replay must answer exactly what it was recorded to. And never on the web lane:
        # this query holds the names the server has for the compound, and the refusal above looks at the
        # model's words only, so a request that goes to the web asks nothing but what the model wrote.
        plan_query = (
            fielded_query(server_names, request.endpoint)
            if identity is not None and provider.name == "europepmc" and not web_routed else None
        )
        if plan_query:
            try:
                planned = await provider.search(
                    query=plan_query, source_types=request.source_types, date_from=request.date_from,
                    limit=budget.max_reads if assessment_target is not None else request.limit,
                )
            except (EvidenceUnavailable, asyncio.TimeoutError):
                planned = []  # the plan is an addition: its failure must not cost the model's own search
            known = {hit.provider_record_id for hit in hits}
            hits = [*hits, *(h for h in filter_source_types(planned, request.source_types)
                             if h.provider_record_id not in known)]
        # A question about a method or an assay principle, written as plain words, is asked a second time
        # in a form Europe PMC ranks usefully (the specific words required in the title or abstract, the
        # most cited first): its default order is the newest paper that contains every word. The words are
        # the model's own, so nothing new leaves the machine; what this query finds goes first, then what the
        # model's own query found, up to the limit. If it finds nothing the model's own results stand.
        principle_q = (principle_query(request.query)
                       if provider.name == "europepmc" and not web_routed else None)
        if (admitted.literature and principle_q and not any(
                has_excerpt(h) for h in hits)):
            # Same request count. Avoid dropping the topic from a long query
            # when even the most recent results have no readable abstract.
            principle_q = topic_query(request.query) or principle_q
        if principle_q:
            search_limit = budget.max_reads if assessment_target is not None else request.limit
            try:
                ranked = filter_source_types(await provider.search(
                    query=principle_q, source_types=request.source_types, date_from=request.date_from,
                    limit=search_limit), request.source_types)
            except (EvidenceUnavailable, asyncio.TimeoutError):
                ranked = []  # an addition: its failure must not cost the model's own search
            if ranked:
                hits = ranked_first(ranked, hits, search_limit)
            else:
                principle_q = None
        return _Retrieved(
            hits=hits, budget=budget, assessment_target=assessment_target, identity=identity,
            plan_query=plan_query, principle_q=principle_q,
        )

    # --- what is stored and what the model is shown --------------------------

    async def _store(
        self, context: ToolContext, retrieved: _Retrieved, admitted: _Admitted
    ) -> _Stored:
        provider = self._provider
        budget, assessment_target = retrieved.budget, retrieved.assessment_target
        retrieved_at = _now()
        records: list[SearchedRecord] = []
        result_views: list[dict] = []
        accepted = rejected = reused = promoted = 0
        async with self._db.unit_of_work() as uow:
            for hit in retrieved.hits:
                candidate = hit_to_evidence(
                    hit, provider=provider.name, session_id=context.session_id,
                    retrieved_at=retrieved_at,
                )
                existing = await uow.evidence.find_by_dedupe_key(
                    context.session_id, candidate.dedupe_key
                )
                if existing is not None:
                    final = existing
                    reused += 1
                else:
                    final = decide_acceptance(candidate, allowed_hosts=self._allowed_hosts)
                    if assessment_target is not None and final.status is EvidenceStatus.ACCEPTED:
                        # A payload that parses is not a paper about this
                        # question. Both judgements used to share one durable
                        # state, which is how five papers about asthma,
                        # cannabinoids and remdesivir became ethanol/hERG
                        # evidence (P1-2).
                        assessment = assess(
                            hit, compound=retrieved.identity, target=assessment_target
                        )
                        final = replace(final, relevance_assessment=assessment.to_dict())
                        if not assessment.is_citable:
                            final = final.to_status(
                                EvidenceStatus.REJECTED,
                                reason=(
                                    f"assessed {assessment.relevance.value} for "
                                    f"{assessment_target.endpoint}: "
                                    f"{', '.join(assessment.reason_codes)}"
                                ),
                            )
                            final = replace(
                                final, relevance_assessment=assessment.to_dict()
                            )
                        elif promoted >= budget.max_promotions:
                            # The user's limit is a ceiling on what becomes
                            # citable, not just on the provider's page size.
                            final = final.to_status(
                                EvidenceStatus.REJECTED,
                                reason=(
                                    f"relevant, but this search's promotion budget of "
                                    f"{budget.max_promotions} was already spent"
                                ),
                            )
                            final = replace(
                                final, relevance_assessment=assessment.to_dict()
                            )
                        else:
                            promoted += 1
                    stored = await uow.evidence.add_if_absent(final)
                    if stored is final:
                        uow.emit(
                            session_id=context.session_id, type=EventType.EVIDENCE_CREATED,
                            entity_type="evidence", entity_id=final.id, run_id=context.run_id,
                            payload={"provider": final.provider, "status": final.status.value},
                        )
                    else:  # a parallel search stored it first
                        final = stored
                        reused += 1
                if final.status is EvidenceStatus.ACCEPTED:
                    result_view = final.model_view(fields=_SEARCH_RESULT_FIELDS)
                    result_views.append(result_view)
                    # Only the model gets this compact discovery view. Access
                    # flags describe the record, not the truth of any claim.
                    if admitted.literature:
                        result_view = final.model_view(fields=("title", "published_at", "source_type"))
                    result_view = {**result_view, **access_flags(final)}
                    records.append(SearchedRecord(
                        view=result_view, provider=final.provider,
                        provider_record_id=final.provider_record_id,
                    ))
                    accepted += 1
                else:
                    rejected += 1
            await uow.commit()
        return _Stored(
            records=records, result_views=result_views, accepted=accepted,
            rejected=rejected, reused=reused, promoted=promoted,
        )

    def _describe(
        self, request: SearchRequest, admitted: _Admitted, retrieved: _Retrieved, stored: _Stored
    ) -> SearchOutcome:
        provider = self._provider
        subject, state, literature = admitted.subject, admitted.state, admitted.literature
        max_searches, used, stalled = admitted.max_searches, admitted.used, admitted.stalled
        assessment_target, budget = retrieved.assessment_target, retrieved.budget
        plan_query, principle_q = retrieved.plan_query, retrieved.principle_q
        views = [record.view for record in stored.records]

        model_view: dict[str, Any] = {
            "query": request.query,
            "provider": provider.name,
            "returned": stored.accepted,
            "rejected": stored.rejected,
            "reused_from_this_session": stored.reused,
            "results": stored.result_views,
        }
        if literature and max_searches is not None:
            previous = set(state.found_refs) if state else set()
            new = {r["evidence_id"] for r in views
                   if f"evidence:{r['evidence_id']}" not in previous}
            misses = 0 if new else 1 + (state.usage.get("searches_without_gain", 0) if state else 0)
            model_view["searches_left"] = max(0, max_searches - used)
            model_view["new_records"] = len(new)
            if misses >= stalled or used >= max_searches:
                model_view["next_step"] = (
                    "Stop searching. Read an existing lead, or state the coverage gap. "
                    "No search hit proves absence."
                )
            elif not new:
                model_view["next_step"] = (
                    "No new records. Keep the topic but use a shorter, different qualifier."
                )
            elif not any(r["has_excerpt"] or r["has_measurement"] for r in views):
                model_view["next_step"] = (
                    "Metadata only. Read relevant passages if available. Do not infer findings "
                    "or absence from titles."
                )
        if plan_query:
            model_view["also_searched"] = plan_query
        if principle_q:
            model_view["also_searched_ranked"] = principle_q
        if subject.screening is not None:
            model_view["subject"] = subject.view()
        if assessment_target is not None:
            model_view["relevance_policy"] = (
                TARGET_RELEVANCE_POLICY_VERSION if assessment_target.by_target
                else RELEVANCE_POLICY_VERSION
            )
            model_view["promotion_budget"] = budget.max_promotions
            model_view["promoted"] = stored.promoted
            if stored.promoted == 0:
                model_view["note"] = (
                    "No result was about this compound and endpoint. That is a valid "
                    "outcome; do not cite a rejected record."
                    if not assessment_target.by_target else
                    "No result was about this ligand on this target. That is a valid "
                    "outcome; do not cite a rejected record."
                )
        provenance = {
            "analysis_id": subject.analysis_id, "provider": provider.name,
            "query": request.query,
            **({"query_plan": plan_query} if plan_query else {}),
            **({"principle_query": principle_q} if principle_q else {}),
            **({"screening_id": subject.screening_id} if subject.screening is not None else {}),
        }
        return SearchOutcome(summary=model_view, records=stored.records, provenance=provenance)
